"""Database work on ONE connection (blocking - worker threads only). Every function commits on success;
on an exception the pool's ``connection()`` context rolls back."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Optional

from . import driver
from .sqlgen import (
    SqlError,
    build_delete,
    build_insert,
    build_update,
    columns_query,
    json_safe,
    split_table,
)


class ConfigError(Exception):
    """A box setting does not match the database (table missing, ...). Data is kept, not dropped."""


@dataclass
class TableInfo:
    schema: Optional[str]
    table: str
    columns: dict[str, str]          # name -> type (udt_name), table order

    @property
    def order(self) -> list[str]:
        return list(self.columns)


def json_wrapper() -> Any:
    """psycopg's Jsonb adapter (dict / list -> jsonb parameter)."""
    pg = driver.driver()
    wrapper = getattr(pg, "Jsonb", None)              # test doubles provide it directly
    if wrapper is not None:
        return wrapper
    return importlib.import_module(pg.__name__ + ".types.json").Jsonb


def load_table(conn: Any, table_setting: str) -> TableInfo:
    try:
        schema, table = split_table(table_setting)
    except SqlError as exc:
        raise ConfigError(str(exc)) from None
    sql, params = columns_query(schema, table)
    rows = conn.execute(sql, params).fetchall()
    conn.rollback()
    if not rows:
        where = f"schema '{schema}'" if schema else "the current schema (usually public)"
        raise ConfigError(f"table '{table}' not found in {where}, or the user has no access to it")
    return TableInfo(schema, table, {str(r[0]): str(r[1]) for r in rows})


def _returned(cur: Any, returning: Optional[list[str]]) -> list[Any]:
    if not returning:
        return []
    rows = cur.fetchall()
    if len(returning) == 1:
        return [json_safe(r[0]) for r in rows]
    return [{c: json_safe(v) for c, v in zip(returning, r, strict=False)} for r in rows]


def insert_rows(conn: Any, info: TableInfo, rows: list[dict[str, Any]], conflict: str,
                conflict_columns: list[str], returning: Optional[list[str]]) -> tuple[int, list[Any]]:
    total, returned = 0, []
    for sql, params in build_insert(info.schema, info.table, rows, info.order, conflict, conflict_columns,
                                    returning):
        cur = conn.execute(sql, params)
        total += max(0, int(cur.rowcount or 0))
        returned.extend(_returned(cur, returning))
    conn.commit()
    return total, returned


def update_row(conn: Any, info: TableInfo, row: dict[str, Any], keys: list[str], set_columns: list[str],
               returning: Optional[list[str]]) -> tuple[int, list[Any]]:
    unknown = [k for k in keys + set_columns if k not in info.columns]
    if unknown:
        raise ConfigError(f"not columns of table '{info.table}': {', '.join(unknown)}")
    sql, params = build_update(info.schema, info.table, row, keys, set_columns or None, returning)
    cur = conn.execute(sql, params)
    count, returned = max(0, int(cur.rowcount or 0)), _returned(cur, returning)
    conn.commit()
    return count, returned


def delete_rows(conn: Any, info: TableInfo, data: dict[str, Any], keys: list[str],
                returning: Optional[list[str]]) -> tuple[int, list[Any]]:
    unknown = [k for k in keys if k not in info.columns]
    if unknown:
        raise ConfigError(f"not columns of table '{info.table}': {', '.join(unknown)}")
    sql, params = build_delete(info.schema, info.table, data, keys, returning)
    cur = conn.execute(sql, params)
    count, returned = max(0, int(cur.rowcount or 0)), _returned(cur, returning)
    conn.commit()
    return count, returned


def run_query(conn: Any, sql: str, params: Optional[dict[str, Any]], max_rows: int) -> dict[str, Any]:
    cur = conn.execute(sql, params)
    result: dict[str, Any] = {"columns": [], "rows": [], "rowcount": max(0, int(cur.rowcount or 0)),
                              "truncated": False}
    if cur.description:
        columns = [str(d.name) for d in cur.description]
        fetched = cur.fetchmany(max_rows + 1) if max_rows > 0 else cur.fetchall()
        if max_rows > 0 and len(fetched) > max_rows:
            fetched, result["truncated"] = fetched[:max_rows], True
        result["columns"] = columns
        result["rows"] = [{c: json_safe(v) for c, v in zip(columns, r, strict=False)} for r in fetched]
    conn.commit()
    return result


def test_profile(profile: Any) -> str:
    """Database Connections > Test: open one fresh connection, report the server version."""
    conn = driver.connect(profile)
    try:
        version = driver.server_version(conn)
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return f"Connected: {version} - database '{profile.database}' as '{profile.user}'"
