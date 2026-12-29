"""A stand-in for psycopg 3 for the unit tests: records SQL, answers like a tiny database.

Only what the plugin uses: connect(**kw) -> connection with execute / commit / rollback / close, cursors with
rowcount / description / fetchone / fetchall / fetchmany, the DB-API error classes and Jsonb.
The real driver is tested by test_postgres_real.py (needs a PostgreSQL server).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

class Error(Exception):
    pass


class InterfaceError(Error):
    pass


class DatabaseError(Error):
    pass


class OperationalError(DatabaseError):
    pass


class DataError(DatabaseError):
    pass


class IntegrityError(DatabaseError):
    pass


class Jsonb:
    def __init__(self, obj: Any) -> None:
        self.obj = obj

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Jsonb) and other.obj == self.obj


@dataclass
class Column:
    name: str


@dataclass
class FakeDB:
    tables: dict[str, list[tuple[str, str]]] = field(default_factory=lambda: {
        "inspection": [("id", "int4"), ("line", "text"), ("result", "text"), ("score", "float8"),
                       ("detail", "jsonb"), ("created", "timestamptz")],
    })
    reachable: bool = True
    fail_values: set = field(default_factory=set)        # a parameter equal to one of these -> DataError
    match_count: int = 1                                  # rows changed by UPDATE / DELETE
    query_columns: list[str] = field(default_factory=lambda: ["a"])
    query_rows: list[tuple] = field(default_factory=list)
    statements: list[tuple[str, Any]] = field(default_factory=list)
    committed: list[tuple[str, Any]] = field(default_factory=list)
    next_id: int = 1
    connects: int = 0
    last_kwargs: dict = field(default_factory=dict)

    def rows_written(self) -> int:
        """Rows of committed INSERT statements."""
        return sum(_groups(sql) for sql, _ in self.committed if sql.startswith("INSERT"))

    def written_values(self, column_index: int = 0) -> list[Any]:
        """Committed INSERT parameters, flattened."""
        return [v for sql, params in self.committed if sql.startswith("INSERT") for v in params]


DB = FakeDB()


def reset() -> FakeDB:
    global DB
    DB = FakeDB()
    return DB


class Cursor:
    def __init__(self, rows: Optional[list[tuple]] = None, rowcount: int = -1,
                 description: Optional[list[Column]] = None) -> None:
        self._rows = list(rows or [])
        self.rowcount = rowcount
        self.description = description

    def fetchone(self):
        return self._rows.pop(0) if self._rows else None

    def fetchall(self):
        rows, self._rows = self._rows, []
        return rows

    def fetchmany(self, n: int):
        rows, self._rows = self._rows[:n], self._rows[n:]
        return rows


_GROUP = re.compile(r"\((?:%s|DEFAULT)(?:, (?:%s|DEFAULT))*\)")


def _groups(sql: str) -> int:
    values = sql.split(" VALUES ", 1)[1].split(" ON CONFLICT")[0].split(" RETURNING")[0]
    return len(_GROUP.findall(values))


class Connection:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.closed = False
        self.broken = False
        self._pending: list[tuple[str, Any]] = []

    def execute(self, sql: str, params: Any = None) -> Cursor:
        if self.closed:
            raise InterfaceError("the connection is closed")
        if not DB.reachable:
            self.broken = True
            raise OperationalError("connection to server failed: Connection refused")
        DB.statements.append((sql, params))
        values = list(params.values()) if isinstance(params, dict) else list(params or [])
        if any(not isinstance(v, (dict, list, Jsonb)) and v in DB.fail_values for v in values):
            raise DataError(f'invalid input syntax for type integer: "{[v for v in values if v in DB.fail_values][0]}"')
        if sql == "SELECT 1":
            return Cursor([(1,)], 1)
        if sql.startswith("SELECT version()"):
            return Cursor([("PostgreSQL 16.4 on x86_64-pc-linux-gnu, compiled by gcc",)], 1)
        if "information_schema.columns" in sql:
            table = values[-1]
            return Cursor(list(DB.tables.get(table, [])), len(DB.tables.get(table, [])))
        if sql.startswith("INSERT"):
            groups = _groups(sql)
            self._pending.append((sql, values))
            rows = []
            if " RETURNING " in sql:
                for _ in range(groups):
                    rows.append((DB.next_id,))
                    DB.next_id += 1
            return Cursor(rows, groups)
        if sql.startswith(("UPDATE", "DELETE")):
            self._pending.append((sql, values))
            rows = [(42,)] * DB.match_count if " RETURNING " in sql else []
            return Cursor(rows, DB.match_count)
        cols = [Column(c) for c in DB.query_columns]
        return Cursor(list(DB.query_rows), len(DB.query_rows), cols)

    def commit(self) -> None:
        DB.committed.extend(self._pending)
        self._pending = []

    def rollback(self) -> None:
        self._pending = []

    def close(self) -> None:
        self.closed = True


def connect(**kwargs: Any) -> Connection:
    DB.connects += 1
    DB.last_kwargs = kwargs
    if not DB.reachable:
        raise OperationalError("connection to server failed: Connection refused")
    return Connection(**kwargs)
