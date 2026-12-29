"""Deployment of the source: app config, logging, entry point, branding.

Build / installer tests live with the installer (AiTawan_Installer\\platform\\tests)."""

from __future__ import annotations

import json
import logging
import socket
import sys
from pathlib import Path

import pytest

import run_app
from AiTawan import app_config

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Configuration precedence
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    machine, user = tmp_path / "machine", tmp_path / "user"
    machine.mkdir()
    user.mkdir()
    monkeypatch.setattr(app_config, "machine_config_dir", lambda: machine)
    monkeypatch.setattr(app_config, "user_config_dir", lambda: user)
    for var in ("AITAWAN_PLUGIN_DIR", "AITAWAN_REP_PORT", "AITAWAN_PUB_PORT"):
        monkeypatch.delenv(var, raising=False)
    return machine, user


def test_defaults(isolated_config):
    cfg = app_config.load_config()
    assert (cfg.plugin_dir, cfg.rep_port, cfg.pub_port) == (r"C:\AiTawan-Plugins", 5555, 5556)
    assert cfg.sources == []


def test_precedence_cli_env_user_machine(isolated_config, monkeypatch):
    machine, user = isolated_config
    (machine / "config.json").write_text(
        json.dumps({"plugin_dir": "M:\\plugins", "rep_port": 6000, "pub_port": 6001}), "utf-8")
    cfg = app_config.load_config()
    assert (cfg.plugin_dir, cfg.rep_port, cfg.pub_port) == ("M:\\plugins", 6000, 6001)

    (user / "config.json").write_text(json.dumps({"plugin_dir": "U:\\plugins"}), "utf-8")
    assert app_config.load_config().plugin_dir == "U:\\plugins"

    monkeypatch.setenv("AITAWAN_REP_PORT", "7000")
    cfg = app_config.load_config()
    assert cfg.rep_port == 7000 and cfg.pub_port == 6001

    cfg = app_config.load_config(plugin_dir="CLI:\\p", rep_port=8000)
    assert (cfg.plugin_dir, cfg.rep_port) == ("CLI:\\p", 8000)
    assert cfg.sources[-1] == "command line"


def test_broken_config_is_ignored(isolated_config):
    machine, _ = isolated_config
    (machine / "config.json").write_text("{ broken", "utf-8")
    (machine / "config.json").write_text('{"rep_port": "abc", "pub_port": 99999}', "utf-8")
    cfg = app_config.load_config()
    assert (cfg.rep_port, cfg.pub_port) == (5555, 5556)


def test_installer_style_config_with_bom_is_read(isolated_config):
    machine, _ = isolated_config
    # Inno Setup writes UTF-8 with BOM and escaped backslashes
    (machine / "config.json").write_bytes(
        '{\r\n  "plugin_dir": "D:\\\\AiTawan-Plugins",\r\n  "rep_port": 5555,\r\n  "pub_port": 5556\r\n}'
        .encode("utf-8-sig"))
    assert app_config.load_config().plugin_dir == "D:\\AiTawan-Plugins"


def test_port_is_free():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        busy = s.getsockname()[1]
        assert app_config.port_is_free(busy) is False


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def test_setup_logging_writes_per_role_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AITAWAN_LOG_DIR", str(tmp_path))
    try:
        path = app_config.setup_logging("unittest")
        logging.getLogger("AiTawan.Test").info("hello log")
        for handler in logging.getLogger().handlers:
            handler.flush()
        assert path == tmp_path / "aitawan-unittest.log"
        assert "hello log" in path.read_text(encoding="utf-8")
    finally:
        for handler in list(logging.getLogger().handlers):
            handler.close()
            logging.getLogger().removeHandler(handler)


def test_setup_logging_without_console(tmp_path, monkeypatch):
    monkeypatch.setenv("AITAWAN_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "stderr", None)
    try:
        app_config.setup_logging("windowed")
        assert all(not isinstance(h, logging.StreamHandler) or isinstance(h, logging.FileHandler)
                   for h in logging.getLogger().handlers)
    finally:
        for handler in list(logging.getLogger().handlers):
            handler.close()
            logging.getLogger().removeHandler(handler)


# ---------------------------------------------------------------------------
# run_app entry point
# ---------------------------------------------------------------------------


def test_engine_only_refuses_busy_port(monkeypatch, tmp_path):
    from unittest.mock import patch

    monkeypatch.setenv("AITAWAN_LOG_DIR", str(tmp_path))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        busy = s.getsockname()[1]
        argv = ["run_app.py", "--engine-only", "--rep-port", str(busy), "--pub-port", "0"]
        with patch.object(sys, "argv", argv), patch("run_app.run_engine_process") as engine:
            assert run_app.main() == 2
            engine.assert_not_called()


def test_version_flag(monkeypatch, capsys):
    from unittest.mock import patch

    with patch.object(sys, "argv", ["run_app.py", "--version"]):
        with pytest.raises(SystemExit) as exc:
            run_app.main()
    assert exc.value.code == 0
    assert app_config.APP_VERSION in capsys.readouterr().out


def test_branding():
    assert app_config.APP_DISPLAY_NAME == "AiTawan Platform"
    assert app_config.COMPANY_NAME == "AiTawan Solution"
    assert app_config.APP_NAME == "AiTawan-Platform"          # internal id: folders / mutex unchanged
    assert run_app.APP_MUTEX_NAME == "AiTawan-Platform-Running"
    assert (ROOT / "src" / "AiTawan" / "ui" / "assets" / "icons" / "ui" / "app.png").is_file()
    assert (ROOT / "src" / "AiTawan" / "ui" / "assets" / "icons" / "ui" / "check.svg").is_file()
