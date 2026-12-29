"""Tests for entry point execution, freeze_support, and build configuration."""

import multiprocessing
import socket
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import run_app


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_freeze_support_is_present():
    """CRITICAL: multiprocessing.freeze_support must be present in run_app."""
    assert hasattr(multiprocessing, "freeze_support")
    # Verify run_app source calls freeze_support
    source_text = Path(run_app.__file__).read_text(encoding="utf-8")
    assert "multiprocessing.freeze_support()" in source_text


def test_cli_argument_parsing():
    """Verify CLI options for ports, plugin dir, and headless/ui-only flags."""
    # Free ports, not fixed ones: on the owner's PC port 7778 was in use, so main() correctly returned 2
    rep_port, pub_port = _get_free_port(), _get_free_port()
    test_args = [
        "run_app.py",
        "--rep-port",
        str(rep_port),
        "--pub-port",
        str(pub_port),
        "--plugin-dir",
        r"C:\CustomPlugins",
        "--engine-only",
    ]
    with patch.object(sys, "argv", test_args):
        with patch("run_app.run_engine_process") as mock_engine:
            exit_code = run_app.main()
            assert exit_code == 0
            assert mock_engine.called
            args, _ = mock_engine.call_args
            assert args[0] == rep_port
            assert args[1] == pub_port
            assert args[2] == r"C:\CustomPlugins"


def test_engine_process_lifecycle(tmp_path):
    """Verify run_engine_process starts ZMQ server, responds to stop_event, and terminates cleanly."""
    rep_p = _get_free_port()
    pub_p = _get_free_port()
    stop_event = multiprocessing.Event()

    engine_thread = threading.Thread(
        target=run_app.run_engine_process,
        args=(rep_p, pub_p, str(tmp_path), stop_event),
        daemon=True,
    )
    engine_thread.start()

    # Wait for server to start
    time.sleep(0.4)

    # Connect client over ZMQ
    import zmq
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, 3000)
    sock.connect(f"tcp://127.0.0.1:{rep_p}")

    try:
        sock.send_json({"command": "GetStatus"})
        reply = sock.recv_json()
        assert reply["status"] == "ok"
    finally:
        sock.close()
        ctx.term()
        # Signal stop event and verify clean termination
        stop_event.set()
        engine_thread.join(timeout=3.0)
        assert not engine_thread.is_alive()


# The build-script check (plugin folder never bundled) lives with the build script:
# AiTawan_Installer\platform\tests\test_build.py::test_build_script_never_bundles_plugins
