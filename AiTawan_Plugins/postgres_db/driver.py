"""The PostgreSQL driver (psycopg 3), installed by the USER into this plugin's ``lib`` folder.

AiTawan does not ship the driver. The compiled platform cannot see packages installed with a normal
``pip install``, so the user installs it next to the plugin (once per PC):

    py -3.12 -m pip install --target "C:\\AiTawan-Plugins\\postgres_db\\lib" "psycopg[binary]"

The platform loader puts ``lib`` on ``sys.path`` when it loads the plugin; ``driver()`` does the same when the
folder was created later, so no restart is needed. Tests replace the driver with ``use_driver(fake)``.
"""

from __future__ import annotations

import importlib
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

LIB_DIR = Path(__file__).resolve().parent / "lib"
INSTALL_CMD = f'py -3.12 -m pip install --target "{LIB_DIR}" "psycopg[binary]"'
APPLICATION_NAME = "AiTawan Platform"

_lock = threading.Lock()
_module: Optional[ModuleType] = None
_override: Optional[Any] = None


class DriverMissing(Exception):
    """psycopg is not installed (or not for this Python): the message says how to install it."""


def use_driver(module: Optional[Any]) -> None:
    """Tests: use ``module`` instead of psycopg (None = back to the real driver)."""
    global _override
    _override = module


def driver() -> Any:
    """The psycopg module, imported on first use."""
    global _module
    if _override is not None:
        return _override
    with _lock:
        if _module is not None:
            return _module
        if LIB_DIR.is_dir() and str(LIB_DIR) not in sys.path:
            sys.path.append(str(LIB_DIR))
            importlib.invalidate_caches()
        try:
            _module = importlib.import_module("psycopg")
        except ImportError as exc:
            raise DriverMissing(
                "PostgreSQL driver (psycopg 3) is not installed for AiTawan. Install it once in a Command "
                f"Prompt:  {INSTALL_CMD}   then turn the flow Off and On again. (Python said: {exc})"
            ) from None
        return _module


def connect_kwargs(profile: Any) -> dict[str, Any]:
    """libpq connection parameters from a connection profile (AiTawan.sdk.connections)."""
    opts = dict(profile.options or {})
    kwargs: dict[str, Any] = {
        "host": profile.host,
        "port": int(profile.port),
        "dbname": profile.database,
        "user": profile.user,
        "connect_timeout": max(1, int(opts.get("connect_timeout", 5) or 5)),
        "sslmode": str(opts.get("sslmode", "prefer") or "prefer"),
        "application_name": APPLICATION_NAME,
    }
    if profile.password:
        kwargs["password"] = profile.password
    statement_timeout = int(opts.get("statement_timeout_ms", 30000) or 0)
    if statement_timeout > 0:
        kwargs["options"] = f"-c statement_timeout={statement_timeout}"
    return kwargs


def connect(profile: Any) -> Any:
    """New connection (autocommit off: callers commit / roll back)."""
    return driver().connect(**connect_kwargs(profile))


def is_connection_error(exc: BaseException) -> bool:
    """True when the server could not be reached / the connection broke (worth retrying later)."""
    pg = driver()
    kinds = tuple(k for k in (getattr(pg, "OperationalError", None), getattr(pg, "InterfaceError", None)) if k)
    return bool(kinds) and isinstance(exc, kinds)


def server_version(conn: Any) -> str:
    """'PostgreSQL 16.4 ...' (first part of SELECT version())."""
    cur = conn.execute("SELECT version()")
    row = cur.fetchone()
    conn.rollback()
    text = str(row[0]) if row else "PostgreSQL"
    return text.split(" on ")[0].split(",")[0]
