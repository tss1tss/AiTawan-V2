"""SQL text for the boxes - pure functions, no driver needed (unit-tested on any PC).

Safety rules:
* VALUES always go as parameters (``%s`` / ``%(name)s``), never into the SQL text.
* Table and column NAMES cannot be parameters: they are quoted as identifiers ("name", "" doubled) AND a
  data key becomes a column only when the table really has that column (read from information_schema),
  so a payload key can never inject SQL.
"""

from __future__ import annotations

import base64
import datetime
import decimal
import re
import uuid
from typing import Any, Callable, Iterable, Optional

MAX_PARAMS_PER_STATEMENT = 30000          # PostgreSQL allows 65535 bind parameters per statement
JSON_TYPES = {"json", "jsonb"}
_NAMED_PARAM = re.compile(r"(?<!%)%\((\w+)\)s")


class SqlError(ValueError):
    """Readable problem with a box setting or with the data (sent to output 2 / shown on the box)."""


def quote_ident(name: str) -> str:
    """PostgreSQL identifier quoting: "name" with any " doubled.

    % is doubled too: our statements always go with parameters, where psycopg reads %% as a literal %.
    """
    name = str(name)
    if not name or "\x00" in name:
        raise SqlError("empty or invalid name")
    return '"' + name.replace('"', '""').replace("%", "%%") + '"'


def split_table(text: str) -> tuple[Optional[str], str]:
    """'inspection' -> (None, 'inspection');  'qc.inspection' -> ('qc', 'inspection').

    Names are taken literally (case-sensitive, like quoted names in SQL). A table created as
    CREATE TABLE Inspection (unquoted) is stored as 'inspection' - type it in lower case.
    """
    text = (text or "").strip()
    if not text:
        raise SqlError("Table is empty: set the table name in the box settings (e.g. inspection or qc.inspection)")
    schema, dot, table = text.partition(".")
    if not dot:
        return None, schema
    if not schema or not table or "." in table:
        raise SqlError(f"Table '{text}': use table or schema.table")
    return schema, table


def table_sql(schema: Optional[str], table: str) -> str:
    return (quote_ident(schema) + "." if schema else "") + quote_ident(table)


def columns_query(schema: Optional[str], table: str) -> tuple[str, list[Any]]:
    """Columns (name, type) of a table in table order; no schema = the connection's current schema."""
    head = "SELECT column_name, udt_name FROM information_schema.columns WHERE "
    if schema:
        return head + "table_schema = %s AND table_name = %s ORDER BY ordinal_position", [schema, table]
    return head + "table_schema = current_schema() AND table_name = %s ORDER BY ordinal_position", [table]


def parse_list(text: Any) -> list[str]:
    """'id, line' -> ['id', 'line'] (empty items dropped, order kept, duplicates removed)."""
    seen: list[str] = []
    for part in str(text or "").split(","):
        part = part.strip()
        if part and part not in seen:
            seen.append(part)
    return seen


def pick_data(payload: dict[str, Any], data_key: str) -> dict[str, Any]:
    """The dict that holds the row: the whole payload, or payload[data_key] ('a.b' = nested).

    When payload[data_key] is a single value (not a dict) the row is {last part of the key: value}.
    """
    data: Any = payload
    key = (data_key or "").strip()
    if key:
        for part in key.split("."):
            if not isinstance(data, dict) or part not in data:
                raise SqlError(f"payload has no '{key}' (setting 'Data from'); keys: {', '.join(map(str, payload))}")
            data = data[part]
    if not isinstance(data, dict):
        if not key:
            raise SqlError(f"msg.payload must be a dict, got {type(data).__name__}")
        # one value (text, number, list): goes to the column named like the last part of the key,
        # e.g. Data from = result -> column "result"; use Column mapping for another column name
        return {key.split(".")[-1]: data}
    return data


_MAPPING_LINE = re.compile(r"^\s*([^=]+?)\s*=\s*(.+?)\s*$")
_PATH_PART = re.compile(r"([^.\[\]]+)|\[(\d+)\]")
MISSING = object()


def parse_path(path: str) -> list[Any]:
    """'detect.objects[0].class' -> ['detect', 'objects', 0, 'class']  ('objects.0' works too)."""
    path = (path or "").strip()
    parts: list[Any] = []
    pos = 0
    for m in _PATH_PART.finditer(path):
        gap = path[pos:m.start()]
        if gap not in ("", "."):
            raise SqlError(f"cannot read the path '{path}'")
        pos = m.end()
        if m.group(2) is not None:
            parts.append(int(m.group(2)))
        else:
            parts.append(int(m.group(1)) if m.group(1).isdigit() else m.group(1))
    if not parts or path[pos:] not in ("", "."):
        raise SqlError(f"cannot read the path '{path}'")
    return parts


def get_path(data: Any, parts: list[Any]) -> Any:
    """Value at the path, or MISSING."""
    for part in parts:
        if isinstance(part, int) and isinstance(data, (list, tuple)):
            if not -len(data) <= part < len(data):
                return MISSING
            data = data[part]
        elif isinstance(data, dict) and (part in data or str(part) in data):
            data = data[part] if part in data else data[str(part)]
        else:
            return MISSING
    return data


def parse_mapping(text: Any) -> list[tuple[str, list[Any], str]]:
    """'Column mapping' setting: one line per column, ``column = path in the data``.

        defect_count = detect.count
        top_class    = detect.objects[0].class
        created      = timestamp
        # comment lines and empty lines are ignored

    Returns [(column, parsed path, path text)]. Empty setting = [] (automatic: same names).
    """
    result: list[tuple[str, list[Any], str]] = []
    seen: set[str] = set()
    for number, line in enumerate(str(text or "").splitlines(), start=1):
        if not line.strip() or line.strip().startswith("#"):
            continue
        m = _MAPPING_LINE.match(line)
        if not m:
            raise SqlError(f"Column mapping line {number}: write  column = path  (e.g. defect_count = detect.count)")
        column, path = m.group(1).strip(), m.group(2).strip()
        if column in seen:
            raise SqlError(f"Column mapping line {number}: column '{column}' is mapped twice")
        try:
            parts = parse_path(path)
        except SqlError as exc:
            raise SqlError(f"Column mapping line {number}: {exc}") from None
        seen.add(column)
        result.append((column, parts, path))
    return result


def apply_mapping(data: dict[str, Any], mapping: list[tuple[str, list[Any], str]]) -> dict[str, Any]:
    """Row {column: value} from the mapping. A path missing in this message leaves its column out
    (the column's DEFAULT / NULL); if NONE of the paths exists, that is an error."""
    row = {}
    for column, parts, _text in mapping:
        value = get_path(data, parts)
        if value is not MISSING:
            row[column] = value
    if mapping and not row:
        paths = ", ".join(text for _, _, text in mapping)
        raise SqlError(f"none of the mapped paths ({paths}) is in the data; keys: {', '.join(map(str, data))}")
    return row


def _has_long_text(value: Any) -> bool:
    if isinstance(value, str):
        return len(value) > 1
    if isinstance(value, (list, tuple)):
        return any(_has_long_text(v) for v in value)
    return False


def prepare_row(data: dict[str, Any], columns: dict[str, str], unknown: str,
                wrap_json: Callable[[Any], Any]) -> dict[str, Any]:
    """Keep the keys that are columns of the table and adapt values.

    unknown = 'ignore' (default: other keys such as timestamp are skipped) or 'error'.
    * dict -> only json / jsonb columns (wrapped with ``wrap_json``)
    * list -> json / jsonb columns (wrapped) or ARRAY columns (type name starts with "_", e.g. text[] = _text);
      psycopg sends a Python list as a PostgreSQL array
    * PostgreSQL's 1-byte type "char" / "char"[] silently keeps only the FIRST letter of a text: refused
    """
    row: dict[str, Any] = {}
    extra = [k for k in data if k not in columns]
    if extra and unknown == "error":
        raise SqlError(f"not columns of the table: {', '.join(map(str, extra))} (or set 'Other keys' = ignore)")
    for key, value in data.items():
        udt = columns.get(key)
        if udt is None:
            continue
        is_array = udt.startswith("_")
        if udt in ("char", "_char") and _has_long_text(value):
            raise SqlError(f"column '{key}' has the 1-letter type \"char\"{'[]' if is_array else ''}: PostgreSQL "
                           f"would keep only the first letter. Change the column to "
                           f"{'text[] or varchar(n)[]' if is_array else 'text or varchar(n)'}")
        if isinstance(value, tuple):
            value = list(value)
        if isinstance(value, dict) or (isinstance(value, list) and not is_array):
            if udt not in JSON_TYPES:
                kind = "dict" if isinstance(value, dict) else "list"
                hint = "a json / jsonb column" + (" or an array column (e.g. text[])" if kind == "list" else "")
                raise SqlError(f"column '{key}' ({udt}) cannot store a {kind}; use {hint}")
            value = wrap_json(value)
        elif isinstance(value, list) and any(isinstance(v, dict) for v in value):
            raise SqlError(f"column '{key}' is an array ({udt[1:]}[]): its items cannot be dicts; "
                           "use a json / jsonb column")
        row[key] = value
    if not row:
        raise SqlError("none of the data keys is a column of the table "
                       f"(keys: {', '.join(map(str, data)) or 'none'}; columns: {', '.join(columns)})")
    return row


def build_insert(schema: Optional[str], table: str, rows: list[dict[str, Any]], table_order: Iterable[str],
                 conflict: str = "none", conflict_columns: Optional[list[str]] = None,
                 returning: Optional[list[str]] = None) -> list[tuple[str, list[Any]]]:
    """One or more multi-row INSERT statements (split to stay under the parameter limit).

    Rows may have different keys: the statement lists every column used; a row without a value for
    a column gets DEFAULT (the column's default / NULL), never NULL forced by us.
    conflict: 'none' | 'do_nothing' | 'update' (upsert on conflict_columns).
    """
    if not rows:
        return []
    used = {k for row in rows for k in row}
    cols = [c for c in table_order if c in used]
    conflict_columns = conflict_columns or []
    if conflict == "update" and not conflict_columns:
        raise SqlError("'On conflict = update' needs 'Conflict columns' (e.g. the primary key)")
    tail = ""
    if conflict == "do_nothing":
        tail = " ON CONFLICT" + (" (" + ", ".join(map(quote_ident, conflict_columns)) + ")" if conflict_columns
                                 else "") + " DO NOTHING"
    elif conflict == "update":
        target = " (" + ", ".join(map(quote_ident, conflict_columns)) + ")"
        updates = [c for c in cols if c not in conflict_columns]
        if updates:
            tail = " ON CONFLICT" + target + " DO UPDATE SET " + ", ".join(
                f"{quote_ident(c)} = EXCLUDED.{quote_ident(c)}" for c in updates)
        else:
            tail = " ON CONFLICT" + target + " DO NOTHING"
    if returning:
        tail += " RETURNING " + ", ".join(map(quote_ident, returning))
    head = f"INSERT INTO {table_sql(schema, table)} (" + ", ".join(map(quote_ident, cols)) + ") VALUES "
    per_stmt = max(1, MAX_PARAMS_PER_STATEMENT // max(1, len(cols)))
    statements: list[tuple[str, list[Any]]] = []
    for start in range(0, len(rows), per_stmt):
        values_sql, params = [], []
        for row in rows[start:start + per_stmt]:
            parts = []
            for c in cols:
                if c in row:
                    parts.append("%s")
                    params.append(row[c])
                else:
                    parts.append("DEFAULT")
            values_sql.append("(" + ", ".join(parts) + ")")
        statements.append((head + ", ".join(values_sql) + tail, params))
    return statements


def _where(keys: list[str], data: dict[str, Any]) -> tuple[str, list[Any]]:
    if not keys:
        raise SqlError("'Key columns' is empty: name the column(s) that identify the row (e.g. id)")
    missing = [k for k in keys if data.get(k) is None]
    if missing:
        raise SqlError(f"key value missing in the data: {', '.join(missing)}")
    return " WHERE " + " AND ".join(f"{quote_ident(k)} = %s" for k in keys), [data[k] for k in keys]


def build_update(schema: Optional[str], table: str, row: dict[str, Any], keys: list[str],
                 set_columns: Optional[list[str]] = None,
                 returning: Optional[list[str]] = None) -> tuple[str, list[Any]]:
    where, where_params = _where(keys, row)
    cols = [c for c in (set_columns or list(row)) if c in row and c not in keys]
    if not cols:
        raise SqlError("nothing to update: the data has no column besides the key column(s)"
                       + (f" among 'Columns to set' ({', '.join(set_columns)})" if set_columns else ""))
    sql = (f"UPDATE {table_sql(schema, table)} SET " + ", ".join(f"{quote_ident(c)} = %s" for c in cols)
           + where)
    if returning:
        sql += " RETURNING " + ", ".join(map(quote_ident, returning))
    return sql, [row[c] for c in cols] + where_params


def build_delete(schema: Optional[str], table: str, data: dict[str, Any], keys: list[str],
                 returning: Optional[list[str]] = None) -> tuple[str, list[Any]]:
    where, params = _where(keys, data)
    sql = f"DELETE FROM {table_sql(schema, table)}" + where
    if returning:
        sql += " RETURNING " + ", ".join(map(quote_ident, returning))
    return sql, params


def query_params(sql: str, data: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Values for %(name)s placeholders of a user SQL (None when it has none)."""
    names = list(dict.fromkeys(_NAMED_PARAM.findall(sql or "")))
    if not names:
        return None
    missing = [n for n in names if n not in data]
    if missing:
        raise SqlError(f"SQL uses %({missing[0]})s but the data has no '{missing[0]}' "
                       f"(keys: {', '.join(map(str, data)) or 'none'})")
    return {n: data[n] for n in names}


def json_safe(value: Any) -> Any:
    """Database values -> JSON values for msg.payload (payload must stay small JSON)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return value.total_seconds()
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return base64.b64encode(bytes(value)).decode("ascii")
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    inner = getattr(value, "obj", None)           # psycopg Json / Jsonb wrapper
    if inner is not None:
        return json_safe(inner)
    return str(value)
