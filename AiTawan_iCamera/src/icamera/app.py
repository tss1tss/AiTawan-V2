"""iCamera entry point.

    iCamera.exe [--port 5590] [--mvimport <MvImport folder>]

Port: --port, else the AITAWAN_ICAMERA_PORT environment variable, else 5590 (the iCamera box uses the same default).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from . import __version__
from .camera_ids import CameraIds
from .manager import CameraManager
from .server import DEFAULT_PORT, FrameServer, FrameService, ServerError


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="iCamera", description="AiTawan iCamera - industrial cameras for the platform")
    ap.add_argument("--port", type=int, default=int(os.environ.get("AITAWAN_ICAMERA_PORT", DEFAULT_PORT)),
                    help=f"platform link port (default {DEFAULT_PORT})")
    ap.add_argument("--mvimport", default="", help="MvImport folder of Hikrobot MVS (default: searched)")
    ap.add_argument("--version", action="version", version=f"iCamera {__version__}")
    return ap.parse_args(argv)


def _setup_logging() -> None:
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "AiTawan" / "iCamera"
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        base.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(base / "icamera.log", encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    _setup_logging()
    from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: PLC0415

    from .gui import ICameraWindow  # noqa: PLC0415

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    ids = CameraIds()
    service = FrameService(lambda: manager.sessions(), ids)
    manager = CameraManager(args.mvimport, on_closed=service.drop_camera)
    server = FrameServer(service, port=args.port)
    try:
        server.start()
        link = f"Listening on 127.0.0.1:{args.port} - iCamera boxes in AiTawan Platform get frames from here."
    except ServerError as exc:
        link = f"NOT running: {exc}"
        QMessageBox.warning(None, "iCamera - platform link", str(exc))
    window = ICameraWindow(manager, link, ids)
    window.requests_source = lambda: service.requests
    if ids.load_error:
        QMessageBox.warning(window, "iCamera - camera IDs", ids.load_error)
    window.show()
    try:
        return app.exec()
    finally:
        server.stop()
        manager.close_all()
        service.close()


if __name__ == "__main__":
    sys.exit(main())
