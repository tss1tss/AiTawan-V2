"""Database connection profiles: one file per PC, shared by the UI and the Engine.

A flow stores only the PROFILE NAME (e.g. ``line1_pg``); host, user and password live here, so passwords
never end up in ``.aiflow`` files and a flow moves to another PC by creating a profile with the same name.

File: ``%PROGRAMDATA%\\AiTawan\\db\\connections.json`` (override: environment variable ``AITAWAN_DB_PROFILES``)::

    {"version": 1,
     "profiles": {"line1_pg": {"kind": "postgres", "host": "127.0.0.1", "port": 5432, "database": "factory",
                               "user": "aitawan", "password": "dpapi:<base64>", "options": {...},
                               "description": ""}}}

Passwords on Windows are encrypted with DPAPI, machine scope (``CRYPTPROTECT_LOCAL_MACHINE``): any Windows
user of THIS PC can use the profile, a copy of the file on another PC cannot be decrypted. On other systems
(tests, development) the password is only base64-encoded (``b64:``) and NOT protected.

Pure standard library + pydantic: imported by the UI (Database Connections dialog, settings dropdown) and,
through ``AiTawan.sdk.connections``, by plugin boxes in the Engine.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

FILE_VERSION = 1
ENV_OVERRIDE = "AITAWAN_DB_PROFILES"
KINDS = {"postgres": "PostgreSQL"}           # kind -> display name (more kinds later: mongodb, ...)
NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")
_DPAPI_ENTROPY = b"AiTawan DB connection profile v1"
_LOCK = threading.Lock()


class ProfileError(Exception):
    """Readable problem with the profile file or one profile (shown to the user as is)."""


class ConnectionProfile(BaseModel):
    """One named connection. ``password`` is plain text in memory only (encrypted in the file)."""

    model_config = ConfigDict(extra="ignore")

    name: str
    kind: str = "postgres"
    host: str = "127.0.0.1"
    port: int = Field(default=5432, ge=1, le=65535)
    database: str = ""
    user: str = ""
    password: str = ""
    options: dict[str, Any] = Field(default_factory=dict)   # e.g. sslmode, connect_timeout, statement_timeout_ms
    description: str = ""

    def fingerprint(self) -> str:
        """Changes whenever anything that affects the connection changes (pools are keyed by it)."""
        data = self.model_dump(exclude={"description"})
        return json.dumps(data, sort_keys=True, default=str)

    def public_dict(self) -> dict[str, Any]:
        """Everything except the password (for logs / UI lists)."""
        return self.model_dump(exclude={"password"})


# ----------------------------------------------------------------------------------------------
# File location
# ----------------------------------------------------------------------------------------------

def profiles_path() -> Path:
    override = os.environ.get(ENV_OVERRIDE)
    if override:
        return Path(override)
    from AiTawan.app_config import machine_config_dir  # stdlib-only module, safe for UI and Engine

    return machine_config_dir() / "db" / "connections.json"


# ----------------------------------------------------------------------------------------------
# Password protection
# ----------------------------------------------------------------------------------------------

def _dpapi(data: bytes, encrypt: bool) -> bytes:
    """Windows DPAPI (crypt32.CryptProtectData / CryptUnprotectData), machine scope, no UI."""
    import ctypes
    from ctypes import wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    def blob(raw: bytes) -> tuple[DATA_BLOB, Any]:
        buf = ctypes.create_string_buffer(raw, len(raw))
        return DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    CRYPTPROTECT_UI_FORBIDDEN, CRYPTPROTECT_LOCAL_MACHINE = 0x1, 0x4

    data_in, _keep_in = blob(data)
    entropy, _keep_ent = blob(_DPAPI_ENTROPY)
    data_out = DATA_BLOB()
    if encrypt:
        ok = crypt32.CryptProtectData(ctypes.byref(data_in), "AiTawan DB profile", ctypes.byref(entropy), None,
                                      None, CRYPTPROTECT_UI_FORBIDDEN | CRYPTPROTECT_LOCAL_MACHINE,
                                      ctypes.byref(data_out))
    else:
        ok = crypt32.CryptUnprotectData(ctypes.byref(data_in), None, ctypes.byref(entropy), None, None,
                                        CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(data_out))
    if not ok:
        raise OSError(ctypes.get_last_error(), "DPAPI " + ("encrypt" if encrypt else "decrypt") + " failed")
    try:
        return ctypes.string_at(data_out.pbData, data_out.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(data_out.pbData, ctypes.c_void_p))


def protect_password(password: str) -> str:
    if not password:
        return ""
    raw = password.encode("utf-8")
    if sys.platform == "win32":
        return "dpapi:" + base64.b64encode(_dpapi(raw, encrypt=True)).decode("ascii")
    return "b64:" + base64.b64encode(raw).decode("ascii")


def unprotect_password(stored: str, profile_name: str = "") -> str:
    if not stored:
        return ""
    scheme, _, data = stored.partition(":")
    try:
        if scheme == "dpapi":
            if sys.platform != "win32":
                raise ProfileError("password was encrypted on Windows")
            return _dpapi(base64.b64decode(data, validate=True), encrypt=False).decode("utf-8")
        if scheme == "b64":
            return base64.b64decode(data, validate=True).decode("utf-8")
        if scheme == "plain":                       # hand-written file (documented, not recommended)
            return data
    except ProfileError:
        raise
    except Exception:
        pass
    raise ProfileError(
        f"Connection '{profile_name}': the password cannot be read on this PC "
        "(file copied from another PC?). Enter the password again in Database Connections."
    )


# ----------------------------------------------------------------------------------------------
# Read / write
# ----------------------------------------------------------------------------------------------

def check_name(name: str) -> str:
    name = (name or "").strip()
    if not NAME_RE.match(name):
        raise ProfileError(
            "Connection name: 1-64 characters, letters / digits / _ . - (starting with a letter, digit or _)"
        )
    return name


def _read_raw(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": FILE_VERSION, "profiles": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ProfileError(f"{path}: invalid JSON (line {exc.lineno}): {exc.msg}") from None
    except OSError as exc:
        raise ProfileError(f"{path}: cannot read ({exc})") from None
    if not isinstance(raw, dict) or not isinstance(raw.get("profiles", {}), dict):
        raise ProfileError(f"{path}: unexpected content (no 'profiles' object)")
    raw.setdefault("profiles", {})
    return raw


def load_profiles(path: Optional[Path] = None, decrypt: bool = True) -> dict[str, ConnectionProfile]:
    """All profiles by name. ``decrypt=False`` leaves ``password`` empty (lists, dropdowns)."""
    path = Path(path) if path else profiles_path()
    with _LOCK:
        raw = _read_raw(path)
    result: dict[str, ConnectionProfile] = {}
    for name, data in raw["profiles"].items():
        if not isinstance(data, dict):
            continue
        data = dict(data)
        stored = str(data.pop("password", "") or "")
        profile = ConnectionProfile(name=name, **{k: v for k, v in data.items() if k != "name"})
        if decrypt:
            profile.password = unprotect_password(stored, name)
        result[name] = profile
    return result


def profile_names(kind: Optional[str] = None, path: Optional[Path] = None) -> list[str]:
    """Sorted names (optionally only one kind). Never raises: a broken file gives an empty list."""
    try:
        profiles = load_profiles(path, decrypt=False)
    except ProfileError:
        return []
    return sorted(n for n, p in profiles.items() if kind is None or p.kind == kind)


def get_profile(name: str, kind: Optional[str] = None, path: Optional[Path] = None) -> ConnectionProfile:
    """One profile with its password, or ProfileError with a message for the user."""
    name = (name or "").strip()
    if not name:
        raise ProfileError("No connection selected. Choose one in the box settings "
                           "(create it first: menu Tools > Database Connections…)")
    path = Path(path) if path else profiles_path()
    profiles = load_profiles(path, decrypt=False)
    if name not in profiles:
        known = ", ".join(sorted(profiles)) or "none"
        raise ProfileError(f"Connection '{name}' does not exist on this PC (known: {known}). "
                           "Create it in menu Tools > Database Connections…")
    profile = profiles[name]
    if kind is not None and profile.kind != kind:
        raise ProfileError(f"Connection '{name}' is a {KINDS.get(profile.kind, profile.kind)} connection, "
                           f"this box needs {KINDS.get(kind, kind)}")
    with _LOCK:
        stored = str(_read_raw(path)["profiles"][name].get("password", "") or "")
    profile.password = unprotect_password(stored, name)
    return profile


def save_profiles(profiles: dict[str, ConnectionProfile], path: Optional[Path] = None) -> Path:
    """Write ALL profiles (atomic replace). Passwords are encrypted here."""
    path = Path(path) if path else profiles_path()
    out: dict[str, Any] = {}
    for name, profile in sorted(profiles.items()):
        check_name(name)
        if profile.kind not in KINDS:
            raise ProfileError(f"Connection '{name}': unknown type '{profile.kind}'")
        data = profile.model_dump(exclude={"name", "password"})
        data["password"] = protect_password(profile.password)
        out[name] = data
    text = json.dumps({"version": FILE_VERSION, "profiles": out}, indent=2, ensure_ascii=False)
    with _LOCK:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            raise ProfileError(f"Cannot save {path}: {exc}. Ask IT to allow writing to this folder.") from None
    return path


__all__ = [
    "ConnectionProfile", "ProfileError", "KINDS", "profiles_path", "load_profiles", "profile_names",
    "get_profile", "save_profiles", "check_name", "protect_password", "unprotect_password",
]
