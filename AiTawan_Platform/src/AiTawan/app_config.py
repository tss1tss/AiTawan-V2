"""Application configuration, paths and logging for AiTawan-Platform.

Used by both processes (UI and Engine) and by the installed .exe.

Configuration precedence (highest first)
----------------------------------------
1. Command line            --plugin-dir / --rep-port / --pub-port
2. Environment variables   AITAWAN_PLUGIN_DIR / AITAWAN_REP_PORT / AITAWAN_PUB_PORT
3. User config             %APPDATA%\\AiTawan\\config.json
4. Machine config          %PROGRAMDATA%\\AiTawan\\config.json   (written by the installer)
5. Built-in defaults       C:\\AiTawan-Plugins, 5555, 5556

config.json example::

    { "plugin_dir": "D:\\\\Factory\\\\AiTawan-Plugins", "rep_port": 5555, "pub_port": 5556 }

Logs (the windowed .exe has no console)
---------------------------------------
    %LOCALAPPDATA%\\AiTawan\\logs\\aitawan-ui.log
    %LOCALAPPDATA%\\AiTawan\\logs\\aitawan-engine.log
Rotating (5 MB x 5 files). One file per process, because two processes must
never rotate the same file on Windows.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from AiTawan import __version__

APP_NAME = "AiTawan-Platform"          # internal id (folders, mutex): unchanged so existing installs keep working
APP_DISPLAY_NAME = "AiTawan Platform"  # name the user sees
APP_EXE_NAME = "AiTawan-Platform"
COMPANY_NAME = "AiTawan Solution"
APP_VERSION = __version__

DEFAULT_PLUGIN_DIR = r"C:\AiTawan-Plugins"
DEFAULT_REP_PORT = 5555
DEFAULT_PUB_PORT = 5556

LOG_FORMAT = "%(asctime)s [%(levelname)s] (%(processName)s) %(name)s: %(message)s"


def _env_dir(var: str, fallback: Path) -> Path:
    value = os.environ.get(var)
    return Path(value) if value else fallback


def machine_config_dir() -> Path:
    """%PROGRAMDATA%\\AiTawan (installer-managed, all users)."""
    if sys.platform == "win32":
        return _env_dir("PROGRAMDATA", Path(r"C:\ProgramData")) / "AiTawan"
    return Path("/etc/aitawan")


def user_config_dir() -> Path:
    """%APPDATA%\\AiTawan (per-user overrides)."""
    if sys.platform == "win32":
        return _env_dir("APPDATA", Path.home() / "AppData" / "Roaming") / "AiTawan"
    return _env_dir("XDG_CONFIG_HOME", Path.home() / ".config") / "aitawan"


def log_dir() -> Path:
    """%LOCALAPPDATA%\\AiTawan\\logs (always writable by the current user)."""
    override = os.environ.get("AITAWAN_LOG_DIR")
    if override:
        return Path(override)
    if sys.platform == "win32":
        return _env_dir("LOCALAPPDATA", Path.home() / "AppData" / "Local") / "AiTawan" / "logs"
    return _env_dir("XDG_STATE_HOME", Path.home() / ".local" / "state") / "aitawan" / "logs"


def is_frozen() -> bool:
    """True when running as a built .exe (PyInstaller or Nuitka)."""
    return bool(getattr(sys, "frozen", False)) or "__compiled__" in globals()


@dataclass
class AppConfig:
    plugin_dir: str = DEFAULT_PLUGIN_DIR
    rep_port: int = DEFAULT_REP_PORT
    pub_port: int = DEFAULT_PUB_PORT
    sources: list[str] = field(default_factory=list)  # where values came from (for support)

    def as_dict(self) -> dict[str, Any]:
        return {"plugin_dir": self.plugin_dir, "rep_port": self.rep_port, "pub_port": self.pub_port}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:  # broken file must never stop the app
        logging.getLogger("AiTawan.Config").warning(f"Ignoring invalid config '{path}': {exc}")
        return {}


def _apply(cfg: AppConfig, data: dict[str, Any], source: str) -> None:
    applied = False
    if data.get("plugin_dir"):
        cfg.plugin_dir = str(data["plugin_dir"])
        applied = True
    for key in ("rep_port", "pub_port"):
        if data.get(key) not in (None, ""):
            try:
                port = int(data[key])
                if 1 <= port <= 65535:
                    setattr(cfg, key, port)
                    applied = True
            except (TypeError, ValueError):
                pass
    if applied:
        cfg.sources.append(source)


def load_config(
    plugin_dir: Optional[str] = None,
    rep_port: Optional[int] = None,
    pub_port: Optional[int] = None,
) -> AppConfig:
    """Resolve the effective configuration (see module docstring for precedence)."""
    cfg = AppConfig()
    machine_file = machine_config_dir() / "config.json"
    user_file = user_config_dir() / "config.json"
    _apply(cfg, _read_json(machine_file), str(machine_file))
    _apply(cfg, _read_json(user_file), str(user_file))
    _apply(
        cfg,
        {
            "plugin_dir": os.environ.get("AITAWAN_PLUGIN_DIR"),
            "rep_port": os.environ.get("AITAWAN_REP_PORT"),
            "pub_port": os.environ.get("AITAWAN_PUB_PORT"),
        },
        "environment",
    )
    _apply(
        cfg,
        {"plugin_dir": plugin_dir, "rep_port": rep_port, "pub_port": pub_port},
        "command line",
    )
    return cfg


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    """True if nothing is listening on host:port (used before starting the Engine)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def setup_logging(role: str, level: int = logging.INFO) -> Path:
    """Configure logging for one process ("ui" or "engine").

    Writes to a rotating file and, when a console exists, to stderr as well.
    Returns the log file path.
    """
    target_dir = log_dir()
    log_file = target_dir / f"aitawan-{role}.log"
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(LOG_FORMAT)
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8", delay=True
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    except OSError:
        log_file = Path(os.devnull)

    # Windowed .exe: sys.stderr is None -> no console handler
    if sys.stderr is not None:
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(formatter)
        root.addHandler(console)
    return log_file


def install_excepthook(role: str) -> None:
    """Log uncaught exceptions (otherwise they vanish in a windowed .exe)."""
    log = logging.getLogger(f"AiTawan.{role}")
    previous = sys.excepthook

    def _hook(exc_type, exc, tb):  # type: ignore[no-untyped-def]
        if issubclass(exc_type, KeyboardInterrupt):
            previous(exc_type, exc, tb)
            return
        log.critical("Unhandled exception", exc_info=(exc_type, exc, tb))
        if sys.stderr is not None:
            previous(exc_type, exc, tb)

    sys.excepthook = _hook


def describe_environment(cfg: AppConfig) -> str:
    """One-line summary written at start-up (helps support read logs)."""
    mode = "frozen exe" if is_frozen() else "source"
    return (
        f"{APP_DISPLAY_NAME} {APP_VERSION} ({mode}, Python {sys.version.split()[0]}) | "
        f"plugin_dir={cfg.plugin_dir} | ports={cfg.rep_port}/{cfg.pub_port} | "
        f"config from: {', '.join(cfg.sources) or 'defaults'}"
    )


__all__ = [
    "APP_NAME",
    "APP_EXE_NAME",
    "COMPANY_NAME",
    "APP_DISPLAY_NAME",
    "APP_VERSION",
    "AppConfig",
    "DEFAULT_PLUGIN_DIR",
    "DEFAULT_REP_PORT",
    "DEFAULT_PUB_PORT",
    "describe_environment",
    "install_excepthook",
    "is_frozen",
    "load_config",
    "log_dir",
    "machine_config_dir",
    "port_is_free",
    "setup_logging",
    "user_config_dir",
]
