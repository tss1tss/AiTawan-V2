"""Background writer of the PostgreSQL Insert box (mode 'queue').

The Engine runs boxes one after another, so a box that waits for the database would slow the whole flow.
In queue mode ``process()`` only puts the row into a queue (microseconds) and this thread writes batches:
when ``batch_size`` rows are waiting or the oldest row has waited ``flush_seconds``.

* Success -> ONE summary message on output 1 per batch (``self.emit``).
* A row the database refuses (wrong type, constraint, ...) -> that row on output 2; the other rows of the
  batch are still written (the batch is retried row by row to find the bad ones).
* Database unreachable / setting problem -> rows stay in the queue (bounded by the queue limit) and the
  writer retries every ``RETRY_SECONDS``; the box shows the reason in red.
* Stop Flow -> everything still waiting is written, then the thread ends (owner's rule). If the database is
  unreachable, it tries for ``STOP_FLUSH_SECONDS`` and then logs how many rows were lost.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from AiTawan.sdk import NodeMessage, connections

from . import driver, ops, pool
from .buffer import RowQueue
from .sqlgen import SqlError, json_safe, parse_list, parse_mapping, prepare_row

RETRY_SECONDS = 5.0
STOP_FLUSH_SECONDS = 10.0


@dataclass
class InsertSettings:
    connection: str = ""
    table: str = ""
    unknown: str = "ignore"
    batch_size: int = 100
    flush_seconds: float = 1.0
    queue_limit: int = 10000
    when_full: str = "drop_oldest"
    conflict: str = "none"
    conflict_columns: list[str] = field(default_factory=list)
    returning: list[str] = field(default_factory=list)
    output_key: str = "postgres"


class Retryable(Exception):
    """Write later: database unreachable, connection / table setting wrong, driver missing."""


class TableCache:
    def __init__(self) -> None:
        self._key: Optional[tuple[str, str]] = None
        self._info: Optional[ops.TableInfo] = None

    def get(self, conn: Any, connection: str, table: str) -> ops.TableInfo:
        if self._info is None or self._key != (connection, table):
            self._info = ops.load_table(conn, table)
            self._key = (connection, table)
        return self._info

    def forget(self) -> None:
        self._info = None


class PoolLease:
    """The pool of the connection currently named in the settings (re-leased when the name changes)."""

    def __init__(self) -> None:
        self._pool: Optional[pool.Pool] = None
        self._name = ""

    def get(self, name: str) -> pool.Pool:
        if self._pool is None or self._name != name:
            self.release()
            profile = connections.get_profile(name, kind="postgres")   # ProfileError: readable
            self._pool, self._name = pool.lease(profile), name
        return self._pool

    def release(self) -> None:
        if self._pool is not None:
            pool.give_back(self._pool)
        self._pool, self._name = None, ""


def write_batch(lease: PoolLease, tables: TableCache, s: InsertSettings, rows: list[dict[str, Any]]
                ) -> tuple[int, list[Any], list[tuple[dict[str, Any], str]]]:
    """Insert rows. Returns (rows written, returned values, [(row, error)] refused rows).

    Raises Retryable when nothing could be decided (connection / setting / driver problem).
    """
    try:
        db = lease.get(s.connection)
        wrap = ops.json_wrapper()
    except (connections.ProfileError, driver.DriverMissing) as exc:
        raise Retryable(str(exc)) from None
    refused: list[tuple[dict[str, Any], str]] = []
    try:
        with db.connection() as conn:
            info = tables.get(conn, s.connection, s.table)
            ready: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for raw in rows:
                try:
                    ready.append((raw, prepare_row(raw, info.columns, s.unknown, wrap)))
                except SqlError as exc:
                    refused.append((raw, str(exc)))
            if not ready:
                return 0, [], refused
            try:
                count, returned = ops.insert_rows(conn, info, [r for _, r in ready], s.conflict,
                                                  s.conflict_columns, s.returning)
                return count, returned, refused
            except Exception as exc:
                if driver.is_connection_error(exc):
                    raise
                conn.rollback()
                tables.forget()                  # the table may have changed
                if len(ready) == 1:
                    return 0, [], refused + [(ready[0][0], str(exc).strip())]
            # several rows and the batch failed: write them one by one to find the bad ones
            count, returned = 0, []
            for raw, row in ready:
                try:
                    n, ret = ops.insert_rows(conn, info, [row], s.conflict, s.conflict_columns, s.returning)
                    count, returned = count + n, returned + ret
                except Exception as exc:
                    if driver.is_connection_error(exc):
                        raise
                    conn.rollback()
                    refused.append((raw, str(exc).strip()))
            return count, returned, refused
    except ops.ConfigError as exc:
        raise Retryable(str(exc)) from None
    except TimeoutError as exc:
        raise Retryable(str(exc)) from None
    except Exception as exc:
        if driver.is_connection_error(exc):
            raise Retryable(f"database '{s.connection}' not reachable: {str(exc).strip()}") from None
        raise


class BackgroundWriter(threading.Thread):
    """One per Insert box while the flow is On. NOT a daemon: Python waits for the final flush at exit."""

    def __init__(self, node: Any, settings: Callable[[], InsertSettings]) -> None:
        super().__init__(name=f"postgres-insert-{node.node_id}", daemon=False)
        self.node = node
        self.settings = settings
        self.queue = RowQueue()
        self._stopping = False
        self._lease = PoolLease()
        self._tables = TableCache()
        self.written = 0

    # ---------------------------------------------------------------- called by the box (event loop)
    def submit(self, row: dict[str, Any], s: InsertSettings) -> int:
        with self.queue.lock:
            dropped = self.queue.add((row, time.monotonic()), s.queue_limit, s.when_full)
            if len(self.queue) >= s.batch_size or len(self.queue) == 1:
                self.queue.lock.notify()
        return dropped

    def stop(self) -> None:
        """Write what is waiting, then end. Never blocks the caller."""
        with self.queue.lock:
            self._stopping = True
            self.queue.lock.notify()

    # ---------------------------------------------------------------- thread
    def _next_batch(self) -> Optional[list[tuple[dict[str, Any], float]]]:
        """Queue items (row, arrival time) to write next; None = stopped and nothing left."""
        with self.queue.lock:
            while True:
                s = self.settings()
                if self._stopping:
                    if not len(self.queue):
                        return None
                    return self.queue.take(max(1, s.batch_size))
                if len(self.queue) >= s.batch_size:
                    return self.queue.take(s.batch_size)
                oldest = self.queue.oldest()
                if oldest is not None:
                    wait = oldest[1] + max(0.0, s.flush_seconds) - time.monotonic()
                    if wait <= 0:
                        return self.queue.take(s.batch_size)
                    self.queue.lock.wait(timeout=wait)
                else:
                    self.queue.lock.wait(timeout=1.0)

    def _sleep(self, seconds: float) -> None:
        with self.queue.lock:
            if not self._stopping:
                self.queue.lock.wait(timeout=seconds)

    def run(self) -> None:
        stop_deadline: Optional[float] = None
        try:
            while True:
                items = self._next_batch()
                if items is None:
                    break
                batch = [row for row, _ in items]
                s = self.settings()
                started = time.monotonic()
                try:
                    count, returned, refused = write_batch(self._lease, self._tables, s, batch)
                except Retryable as exc:
                    with self.queue.lock:
                        lost = self.queue.put_back(items, s.queue_limit, s.when_full)
                        waiting = len(self.queue)
                        stopping = self._stopping
                    text = f"{exc} - {waiting} row(s) waiting, retry in {RETRY_SECONDS:.0f} s"
                    self.node.set_status("error", error=text + (f", {lost} dropped" if lost else ""))
                    if stopping:
                        stop_deadline = stop_deadline or time.monotonic() + STOP_FLUSH_SECONDS
                        if time.monotonic() >= stop_deadline:
                            with self.queue.lock:
                                lost_rows = self.queue.clear()
                            self.node.logger.error(
                                f"Stop Flow: {lost_rows} row(s) for table '{s.table}' NOT written ({exc})")
                            break
                        time.sleep(min(1.0, RETRY_SECONDS))
                    else:
                        self._sleep(RETRY_SECONDS)
                    continue
                except Exception as exc:          # unexpected: report, never kill the thread silently
                    self.node.logger.error(f"PostgreSQL Insert: unexpected error: {exc}", exc_info=True)
                    refused, count, returned = [(r, f"{type(exc).__name__}: {exc}") for r in batch], 0, []
                self.written += count
                elapsed_ms = round((time.monotonic() - started) * 1000, 1)
                self._report(s, count, returned, refused, elapsed_ms)
        finally:
            self._lease.release()

    def _report(self, s: InsertSettings, count: int, returned: list[Any],
                refused: list[tuple[dict[str, Any], str]], elapsed_ms: float) -> None:
        with self.queue.lock:
            waiting, dropped = len(self.queue), self.queue.dropped
        key = s.output_key or "postgres"
        if count or not refused:
            summary = {"ok": True, "op": "insert", "table": s.table, "rows": count,
                       "returning": returned[:1000], "time_ms": elapsed_ms, "waiting": waiting,
                       "dropped_total": dropped, "written_total": self.written}
            self.node.emit([NodeMessage(payload={key: summary}), None])
        for raw, error in refused:
            self.node.emit([None, NodeMessage(payload={key: {"ok": False, "op": "insert", "table": s.table,
                                                             "error": error, "row": json_safe(raw)}})])
        if refused:
            self.node.set_status("error", error=f"{len(refused)} row(s) refused: {refused[-1][1]}")
        else:
            self.node.set_status(f"{self.written} written" + (f", {waiting} waiting" if waiting else ""))


def _has_mapping(text: Any) -> bool:
    try:
        return bool(parse_mapping(text))
    except SqlError:
        return True


def settings_from_params(get: Callable[[str, Any], Any]) -> InsertSettings:
    def num(name: str, default: Any, cast: Callable[[Any], Any], low: Any) -> Any:
        try:
            return max(low, cast(get(name, default)))
        except (TypeError, ValueError):
            return default

    return InsertSettings(
        connection=str(get("connection", "") or "").strip(),
        table=str(get("table", "") or "").strip(),
        # with a Column mapping every mapped column must exist (a typo is reported, not silently skipped)
        unknown="error" if (str(get("unknown_keys", "ignore")) == "error"
                            or _has_mapping(get("mapping", ""))) else "ignore",
        batch_size=num("batch_size", 100, int, 1),
        flush_seconds=num("flush_seconds", 1.0, float, 0.0),
        queue_limit=num("queue_limit", 10000, int, 0),
        when_full="drop_newest" if str(get("when_full", "drop_oldest")) == "drop_newest" else "drop_oldest",
        conflict=str(get("on_conflict", "none")) if str(get("on_conflict", "none")) in (
            "none", "do_nothing", "update") else "none",
        conflict_columns=parse_list(get("conflict_columns", "")),
        returning=parse_list(get("returning", "")),
        output_key=str(get("output_key", "postgres") or "postgres").strip() or "postgres",
    )
