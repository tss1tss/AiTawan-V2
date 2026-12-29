"""PostgreSQL boxes: Insert, Update, Delete, Query (plugin postgres_db, docs: README.md).

Every box: input = message; output 1 = OK result, output 2 = error (msg.payload[<output key>]["ok"] False).
The database connection is chosen by NAME (Tools > Database Connections…); the driver psycopg 3 is installed
by the user into this plugin's lib folder (driver.py).
"""

from __future__ import annotations

import time
from typing import Any, Optional

from AiTawan.sdk import BaseNode, NodeMessage, NodeSpec, NodeUserError, ParamSpec, connections

from . import driver, ops
from .buffer import Deduper
from .sqlgen import SqlError, apply_mapping, parse_list, parse_mapping, pick_data, prepare_row, query_params
from .writer import BackgroundWriter, PoolLease, TableCache, settings_from_params

CATEGORY = "Database"
OUTPUTS_INFO = [
    {"key": "ok", "label": "OK", "description": "Done: msg.payload[<output key>] = result"},
    {"key": "error", "label": "Error", "description": "Failed: msg.payload[<output key>] = {ok: false, error}"},
]


def _connection_param() -> ParamSpec:
    return ParamSpec(name="connection", type="select", default="", options=[""],
                     options_from="connections:postgres", label="Connection",
                     description="Database connection of this PC (menu Tools > Database Connections…)")


def _common_params(table_help: str) -> list[ParamSpec]:
    return [
        _connection_param(),
        ParamSpec(name="table", type="str", default="", label="Table", description=table_help),
        ParamSpec(name="data_key", type="str", default="", label="Data from",
                  description="Empty = the whole msg.payload; or a key holding a dict of column: value "
                              "(e.g. row, or detect.summary)"),
        ParamSpec(name="mapping", type="text", default="", label="Column mapping",
                  description="Empty = automatic: data keys with the same name as a column. Or one line per "
                              "column:  column = path   e.g.  defect_count = detect.count  /  "
                              "top_class = detect.objects[0].class  /  created = timestamp. "
                              "With a mapping ONLY these columns are written; a path missing in a message "
                              "leaves its column to the default."),
    ]


def _output_key_param() -> ParamSpec:
    return ParamSpec(name="output_key", type="str", default="postgres", label="Output key",
                     description="Result goes to msg.payload[<output key>]")


class _PostgresBox(BaseNode):
    """Shared parts: pool lease, table cache, running blocking work, result / error messages."""

    OP = ""

    def __init__(self, node_id: str, **kwargs: Any) -> None:
        self._lease = PoolLease()
        self._tables = TableCache()
        super().__init__(node_id, **kwargs)

    def _str(self, name: str, default: str = "") -> str:
        return str(self.get_param(name, default) or "").strip()

    def _int(self, name: str, default: int, low: int = 0) -> int:
        try:
            return max(low, int(self.get_param(name, default)))
        except (TypeError, ValueError):
            return default

    def _out_key(self) -> str:
        return self._str("output_key", "postgres") or "postgres"

    def _ok(self, msg: NodeMessage, result: dict[str, Any]) -> list[Optional[NodeMessage]]:
        msg.payload[self._out_key()] = {"ok": True, "op": self.OP, **result}
        return [msg, None]

    def _fail(self, msg: NodeMessage, error: str) -> list[Optional[NodeMessage]]:
        msg.payload[self._out_key()] = {"ok": False, "op": self.OP, "table": self._str("table"), "error": error}
        self.set_status("error", error=error)
        return [None, msg]

    async def _db(self, work: Any, *args: Any) -> Any:
        """Run ``work(conn, *args)`` on a pooled connection in a worker thread."""
        def job() -> Any:
            db = self._lease.get(self._str("connection"))
            with db.connection() as conn:
                return work(conn, *args)
        return await self.run_blocking(job)

    async def _guarded(self, msg: NodeMessage, work: Any, *args: Any) -> list[Optional[NodeMessage]]:
        """Errors of settings / data / database -> output 2 (red box); the flow keeps running."""
        started = time.perf_counter()
        try:
            result = await self._db(work, *args)
        except (connections.ProfileError, driver.DriverMissing, ops.ConfigError, SqlError, TimeoutError) as exc:
            return self._fail(msg, str(exc))
        except Exception as exc:
            self._tables.forget()
            text = str(exc).strip() or type(exc).__name__
            if driver.is_connection_error(exc):
                text = f"database '{self._str('connection')}' not reachable: {text}"
            return self._fail(msg, text)
        result["time_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return self._ok(msg, result)

    def _mapping(self) -> list:
        try:
            return parse_mapping(self.get_param("mapping", ""))
        except SqlError as exc:
            raise NodeUserError(str(exc)) from None

    def _data(self, msg: NodeMessage) -> dict[str, Any]:
        """The row as {column or key: value}: 'Data from', then 'Column mapping' when set."""
        try:
            data = pick_data(msg.payload, self._str("data_key"))
            mapping = parse_mapping(self.get_param("mapping", ""))
            return apply_mapping(data, mapping) if mapping else data
        except SqlError as exc:
            raise NodeUserError(str(exc)) from None

    def on_flow_halted(self) -> None:
        self._lease.release()            # pool closes when no box uses it any more (no I/O on this thread
        self._tables.forget()            # unless this was the last user: closing idle sockets is quick)


# ==================================================================================================== Insert
class PostgresInsertNode(_PostgresBox):
    OP = "insert"

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="PostgresInsertNode",
            name="PostgreSQL Insert",
            category=CATEGORY,
            description=(
                "Writes msg.payload (or one key of it) as a row: keys that are columns of the table are written, "
                "other keys are skipped - or set 'Column mapping' (column = path) for other names / nested values. "
                "Mode 'queue' (default) writes in the background in batches and never "
                "slows the flow: output 1 = one summary per batch, output 2 = rows the database refused. "
                "Mode 'wait' writes each message before passing it on. Stop Flow writes what is still waiting."
            ),
            params=[
                *_common_params("Table to write into: name or schema.name (as stored, usually lower case)"),
                ParamSpec(name="mode", type="select", options=["queue", "wait"], default="queue", label="Mode",
                          description="queue = background batches (fast, for camera / AI loops); "
                                      "wait = write now, the message continues with the result"),
                ParamSpec(name="unknown_keys", type="select", options=["ignore", "error"], default="ignore",
                          label="Other keys", description="Keys that are not columns: ignore or error"),
                ParamSpec(name="batch_size", type="int", default=100, min_value=1, max_value=10000,
                          label="Batch size", description="queue: write when this many rows wait"),
                ParamSpec(name="flush_seconds", type="float", default=1.0, min_value=0.0, max_value=3600.0,
                          step=0.5, label="Flush after (s)",
                          description="queue: write at the latest this long after the oldest waiting row"),
                ParamSpec(name="queue_limit", type="int", default=10000, min_value=0, max_value=10_000_000,
                          label="Queue limit", description="queue: most rows kept while the database is "
                                                           "slow / unreachable (0 = no limit)"),
                ParamSpec(name="when_full", type="select", options=["drop_oldest", "drop_newest"],
                          default="drop_oldest", label="When full",
                          description="drop_oldest keeps the newest data; drop_newest keeps the oldest"),
                ParamSpec(name="dedupe", type="bool", default=False, label="Ignore sequential duplicates",
                          description="Skip a row equal to the last written row (timestamp is never compared)"),
                ParamSpec(name="dedupe_seconds", type="float", default=10.0, min_value=0.0, max_value=86400.0,
                          step=1.0, label="Allow duplicate every (s)",
                          description="An identical row is written at most once per this many seconds "
                                      "(= 60 / value rows per minute)"),
                ParamSpec(name="dedupe_ignore", type="str", default="trigger_time", label="Keys not compared",
                          description="Comma-separated keys that change every message (timestamp is always ignored)"),
                ParamSpec(name="on_conflict", type="select", options=["none", "do_nothing", "update"],
                          default="none", label="On conflict",
                          description="Row with an existing key: none = error, do_nothing = skip, update = upsert"),
                ParamSpec(name="conflict_columns", type="str", default="", label="Conflict columns",
                          description="Unique / primary key columns for on conflict (e.g. serial_no)"),
                ParamSpec(name="returning", type="str", default="", label="Return columns",
                          description="e.g. id - values of these columns of the new rows are returned"),
                _output_key_param(),
            ],
            inputs=1,
            outputs=2,
            outputs_info=OUTPUTS_INFO,
        )

    def __init__(self, node_id: str, **kwargs: Any) -> None:
        self._writer: Optional[BackgroundWriter] = None
        self._dedupe = Deduper()
        super().__init__(node_id, **kwargs)

    def _settings(self):
        return settings_from_params(self.get_param)

    def _accept(self, data: dict[str, Any]) -> bool:
        if not self.get_param("dedupe", False):
            return True
        try:
            window = max(0.0, float(self.get_param("dedupe_seconds", 10.0)))
        except (TypeError, ValueError):
            window = 10.0
        return self._dedupe.accept(data, window, parse_list(self.get_param("dedupe_ignore", "")),
                                   time.monotonic())

    async def process(self, msg: NodeMessage) -> Any:
        data = self._data(msg)
        if not self._accept(data):
            self.set_status("duplicate skipped")
            return None
        s = self._settings()
        if not s.connection:
            raise NodeUserError("Choose a Connection in the box settings "
                                "(create one in menu Tools > Database Connections…)")
        if str(self.get_param("mode", "queue")) == "wait":
            return await self._guarded(msg, self._insert_now, data, s)
        writer = self._writer
        if writer is None or not writer.is_alive():
            writer = self._writer = BackgroundWriter(self, self._settings)
            writer.start()
        dropped = writer.submit(dict(data), s)
        if dropped:
            self.set_status("error", error=f"queue full ({s.queue_limit} rows): {writer.queue.dropped} dropped")
        return None

    def _insert_now(self, conn: Any, data: dict[str, Any], s: Any) -> dict[str, Any]:
        info = self._tables.get(conn, s.connection, s.table)
        row = prepare_row(data, info.columns, s.unknown, ops.json_wrapper())
        count, returned = ops.insert_rows(conn, info, [row], s.conflict, s.conflict_columns, s.returning)
        return {"table": s.table, "rows": count, "returning": returned}

    def waiting(self) -> int:
        writer = self._writer
        return len(writer.queue) if writer is not None else 0

    def on_flow_halted(self) -> None:
        writer, self._writer = self._writer, None
        if writer is not None:
            writer.stop()            # writes what is waiting in its own thread, then ends
        super().on_flow_halted()


# ==================================================================================================== Update
class PostgresUpdateNode(_PostgresBox):
    OP = "update"

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="PostgresUpdateNode",
            name="PostgreSQL Update",
            category=CATEGORY,
            description=("Updates the row(s) whose key columns equal the values in the data: "
                         "UPDATE table SET <other columns> WHERE <keys>. Output 1 has the number of rows "
                         "changed (0 = no row with that key)."),
            params=[
                *_common_params("Table to update: name or schema.name"),
                ParamSpec(name="key_columns", type="str", default="id", label="Key columns",
                          description="Comma-separated columns that find the row (values from the data)"),
                ParamSpec(name="set_columns", type="str", default="", label="Columns to set",
                          description="Empty = every other column present in the data"),
                ParamSpec(name="no_match", type="select", options=["output 1", "output 2"],
                          default="output 1", label="No row found",
                          description="Where the message goes when no row has that key"),
                ParamSpec(name="returning", type="str", default="", label="Return columns"),
                _output_key_param(),
            ],
            inputs=1,
            outputs=2,
            outputs_info=OUTPUTS_INFO,
        )

    async def process(self, msg: NodeMessage) -> Any:
        data = self._data(msg)
        out = await self._guarded(msg, self._update, data)
        result = msg.payload.get(self._out_key(), {})
        if out[0] is not None and result.get("rows") == 0 and self.get_param("no_match") == "output 2":
            result.update(ok=False, error="no row with this key")
            self.set_status("no row found")
            return [None, msg]
        return out

    def _update(self, conn: Any, data: dict[str, Any]) -> dict[str, Any]:
        info = self._tables.get(conn, self._str("connection"), self._str("table"))
        keys = parse_list(self.get_param("key_columns", "id"))
        set_cols = parse_list(self.get_param("set_columns", ""))
        unknown = "error" if self._mapping() else "ignore"          # a mapped column must exist
        row = prepare_row(data, info.columns, unknown, ops.json_wrapper())
        count, returned = ops.update_row(conn, info, row, keys, set_cols, parse_list(self.get_param("returning")))
        return {"table": self._str("table"), "rows": count, "returning": returned}


# ==================================================================================================== Delete
class PostgresDeleteNode(_PostgresBox):
    OP = "delete"

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="PostgresDeleteNode",
            name="PostgreSQL Delete",
            category=CATEGORY,
            description=("Deletes the row(s) whose key columns equal the values in the data: DELETE FROM table "
                         "WHERE <keys>. Every key needs a value, so the whole table can never be deleted."),
            params=[
                *_common_params("Table to delete from: name or schema.name"),
                ParamSpec(name="key_columns", type="str", default="id", label="Key columns",
                          description="Comma-separated columns; ALL must have a value in the data"),
                ParamSpec(name="returning", type="str", default="", label="Return columns"),
                _output_key_param(),
            ],
            inputs=1,
            outputs=2,
            outputs_info=OUTPUTS_INFO,
        )

    async def process(self, msg: NodeMessage) -> Any:
        return await self._guarded(msg, self._delete, self._data(msg))

    def _delete(self, conn: Any, data: dict[str, Any]) -> dict[str, Any]:
        info = self._tables.get(conn, self._str("connection"), self._str("table"))
        keys = parse_list(self.get_param("key_columns", "id"))
        count, returned = ops.delete_rows(conn, info, data, keys, parse_list(self.get_param("returning")))
        return {"table": self._str("table"), "rows": count, "returning": returned}


# ==================================================================================================== Query
class PostgresQueryNode(_PostgresBox):
    OP = "query"

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="PostgresQueryNode",
            name="PostgreSQL Query",
            category=CATEGORY,
            description=("Runs your SQL. Values come from the data with %(name)s, e.g. "
                         "SELECT * FROM inspection WHERE line = %(line)s ORDER BY id DESC LIMIT 10. "
                         "Write %% for a literal % when the SQL uses %(name)s. Output 1: rows as a list of dicts."),
            params=[
                _connection_param(),
                ParamSpec(name="sql", type="text", default="SELECT now() AS server_time", label="SQL"),
                ParamSpec(name="data_key", type="str", default="", label="Data from",
                          description="Where %(name)s values come from: empty = msg.payload, or a key"),
                ParamSpec(name="max_rows", type="int", default=1000, min_value=0, max_value=100000,
                          label="Max rows", description="Rows put into the message (0 = all; keep it small)"),
                _output_key_param(),
            ],
            inputs=1,
            outputs=2,
            outputs_info=OUTPUTS_INFO,
        )

    async def process(self, msg: NodeMessage) -> Any:
        sql = str(self.get_param("sql", "") or "").strip()
        if not sql:
            raise NodeUserError("SQL is empty (box settings)")
        try:
            params = query_params(sql, self._data(msg))
        except SqlError as exc:
            return self._fail(msg, str(exc))
        return await self._guarded(msg, ops.run_query, sql, params, self._int("max_rows", 1000))


connections.register_tester("postgres", ops.test_profile)

__all__ = ["PostgresInsertNode", "PostgresUpdateNode", "PostgresDeleteNode", "PostgresQueryNode"]
