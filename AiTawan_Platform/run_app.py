"""AiTawan-Platform - Master Application Entry Point.

CRITICAL ARCHITECTURAL RULES:
1. multiprocessing.freeze_support() MUST be called immediately at the top level
   to prevent recursive process spawning when compiled into a standalone Windows .exe.
2. Process Isolation: PySide6 UI (Main process) and asyncio Engine (Child process)
   run in separate processes and communicate EXCLUSIVELY via ZeroMQ.
"""

import argparse
import asyncio
import logging
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

# CRITICAL FOR WINDOWS FROZEN EXECUTABLES
multiprocessing.freeze_support()

# A windowed .exe has no console: sys.stdout / sys.stderr are None, and any
# print() or argparse output would crash. Point them at os.devnull instead.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

# Ensure src/ is on sys.path when running from source
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# Logging is configured per process by AiTawan.app_config.setup_logging():
#   %LOCALAPPDATA%\AiTawan\logs\aitawan-ui.log / aitawan-engine.log
logger = logging.getLogger("AiTawan.EntryPoint")

# Named mutex: lets the installer detect a running app and prevents two UIs
# fighting over the same ZMQ ports.
APP_MUTEX_NAME = "AiTawan-Platform-Running"
_app_mutex_handle = None


def acquire_single_instance() -> bool:
    """Windows: True if this is the only running UI instance (named mutex)."""
    global _app_mutex_handle
    if sys.platform != "win32":
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        _app_mutex_handle = kernel32.CreateMutexW(None, False, APP_MUTEX_NAME)
        return kernel32.GetLastError() != 183  # ERROR_ALREADY_EXISTS
    except Exception:
        return True


def show_startup_error(title: str, text: str) -> None:
    """Show a message box (UI modes) - the windowed .exe has no console."""
    logger.error(f"{title}: {text}")
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        _app = QApplication.instance() or QApplication(sys.argv)  # needed for a message box
        QMessageBox.critical(None, title, text)
    except Exception:
        pass


def run_engine_process(
    rep_port: int,
    pub_port: int,
    plugin_dir: str,
    stop_event: Any,
) -> None:
    """Entry point for the Engine worker process (runs asyncio event loop & ZMQ server)."""
    if multiprocessing.parent_process() is not None:
        # Spawned child process: configure its own log file
        from AiTawan.app_config import install_excepthook, setup_logging

        setup_logging("engine")
        install_excepthook("engine")
    if sys.platform == "win32":
        try:
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        except Exception:
            pass

    from AiTawan.core.engine import EngineScheduler
    from AiTawan.core.plugin_loader import PluginLoader
    from AiTawan.core.shm_manager import SharedMemoryManager
    from AiTawan.core.zmq_server import ZmqServer

    logger.info("Initializing AiTawan Engine Process...")

    async def _engine_runner() -> None:
        engine = EngineScheduler()

        rep_ep = f"tcp://127.0.0.1:{rep_port}"
        pub_ep = f"tcp://127.0.0.1:{pub_port}"
        server = ZmqServer(
            engine=engine,
            rep_endpoint=rep_ep,
            pub_endpoint=pub_ep,
        )
        # 1. Start ZMQ server immediately so REP socket is instantly responsive
        await server.start()
        logger.info(f"Engine ZMQ Server online: REP={rep_ep}, PUB={pub_ep}")

        try:
            # 2. Load external plugins asynchronously in background thread to prevent blocking
            loader = PluginLoader(plugin_dir=plugin_dir)
            server.plugin_loader = loader  # ReloadPlugins re-reads the folder with it

            def _load_plugins_worker():
                try:
                    loaded_nodes = loader.load_plugins()
                    states = [st.state for st in loader.statuses.values()]
                    logger.info(
                        f"External plugins directory: '{plugin_dir}' - "
                        f"{states.count('loaded')} plugin(s) loaded ({len(loaded_nodes)} nodes), "
                        f"{states.count('failed') + states.count('incompatible')} failed, "
                        f"{states.count('disabled')} disabled"
                    )
                except Exception as exc:
                    logger.warning(f"Plugin loading error: {exc}")

            async def _load_plugins_then_notify() -> None:
                async with server.plugins_lock:
                    await asyncio.to_thread(_load_plugins_worker)
                # Tell the UI (PUB) that plugins are ready -> it refreshes the Plugins tab
                server._on_node_status("__engine__", "plugins_loaded", None, None)

            # Keep a strong reference so the task cannot be garbage-collected mid-flight
            plugin_task = asyncio.create_task(_load_plugins_then_notify())

            # Parent-process watchdog: if the UI dies abruptly (crash, Task Manager
            # kill) the engine must not linger as a zombie holding port 5555.
            parent = multiprocessing.parent_process()

            # Run loop until UI signals shutdown (or the UI process disappears)
            while not stop_event.is_set():
                if parent is not None and not parent.is_alive():
                    logger.warning("UI process is gone; shutting down orphaned Engine.")
                    break
                await asyncio.sleep(0.05)

            if not plugin_task.done():
                plugin_task.cancel()
        finally:
            logger.info("Shutting down Engine ZMQ Server and Scheduler...")
            try:
                await server.stop()
            finally:
                await engine.stop()
                SharedMemoryManager.clear_all()
                logger.info("Engine Process shutdown complete.")

    try:
        asyncio.run(_engine_runner())
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        logger.error(f"Fatal error in Engine Process: {exc}", exc_info=True)


def shutdown_engine_process(
    engine_process: Any,
    stop_event: Any,
    graceful_timeout: float = 2.0,
) -> None:
    """Strictly guarantee the Engine process is gone (no zombie holding port 5555).

    Sequence:
      1. Signal a graceful shutdown (stop_event) and wait briefly so the engine
         can close its ZMQ sockets (LINGER=0) and unlink shared memory.
      2. engine_process.terminate() + join(timeout=2).
      3. engine_process.kill() if it is STILL alive, then a final join.
    """
    if engine_process is None:
        return

    try:
        stop_event.set()
    except Exception:
        pass

    try:
        engine_process.join(timeout=graceful_timeout)
    except Exception:
        pass

    if engine_process.is_alive():
        logger.warning("Engine process did not exit gracefully; terminating.")
        engine_process.terminate()
        engine_process.join(timeout=2)

    if engine_process.is_alive():
        logger.error("Engine process ignored terminate(); killing.")
        engine_process.kill()
        engine_process.join(timeout=2)

    try:
        engine_process.close()
    except Exception:
        pass


def run_ui_process(rep_port: int, pub_port: int, plugin_dir: Optional[str] = None) -> int:
    """Entry point for the UI process (PySide6 application & canvas)."""
    from PySide6.QtWidgets import QApplication
    from AiTawan.ui.main_window import MainWindow

    logger.info("Initializing AiTawan UI Process (PySide6)...")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("AiTawan Platform")
    app.setOrganizationName("AiTawan Solution")
    try:
        from AiTawan import __version__
        from PySide6.QtGui import QIcon

        app.setApplicationVersion(__version__)
        icon_file = Path(__file__).resolve().parent / "src" / "AiTawan" / "ui" / "assets" / "icons" / "ui" / "app.png"
        if not icon_file.exists():  # frozen build: package data next to the modules
            import AiTawan.ui as _ui_pkg

            icon_file = Path(_ui_pkg.__file__).resolve().parent / "assets" / "icons" / "ui" / "app.png"
        if icon_file.exists():
            app.setWindowIcon(QIcon(str(icon_file)))
    except Exception:
        pass

    rep_ep = f"tcp://127.0.0.1:{rep_port}"
    pub_ep = f"tcp://127.0.0.1:{pub_port}"

    # plugin_dir lets the UI show plugin icons from <plugin_dir>/icons/
    window = MainWindow(rep_endpoint=rep_ep, pub_endpoint=pub_ep, plugin_dir=plugin_dir)
    window.show()

    # Query engine for loaded plugins and update library
    window.refresh_library_from_engine()

    return app.exec()


def run_self_test() -> int:
    """Check that a build / installation is complete (no Engine, no ports).

    Verifies: Qt widgets + SVG support, bundled icons, AiTawan SDK, plugin
    runtime libraries, the main window can be created, and an image can make a
    shared-memory round-trip. Writes selftest-report.txt into the log folder.
    Exit code 0 = OK, 1 = problems found.
    """
    import traceback

    from AiTawan.app_config import APP_DISPLAY_NAME, APP_VERSION, log_dir

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    results: list[tuple[str, bool, str]] = []

    def check(name: str, func) -> None:  # type: ignore[no-untyped-def]
        try:
            detail = func() or ""
            results.append((name, True, str(detail)))
        except Exception as exc:
            results.append((name, False, f"{type(exc).__name__}: {exc}"))
            logger.debug(traceback.format_exc())

    def _plugin_runtime() -> str:
        import cv2
        import numpy
        import pydantic
        import zmq

        return (f"numpy {numpy.__version__}, opencv {cv2.__version__}, "
                f"pydantic {pydantic.VERSION}, pyzmq {zmq.__version__}")

    def _sdk() -> str:
        from AiTawan.sdk import SDK_VERSION, BaseNode, images  # noqa: F401

        return f"SDK {SDK_VERSION}"

    def _builtin_nodes() -> str:
        # Runs after the SDK check on purpose: importing AiTawan.sdk first once broke a built-in node
        # (circular import) and the Engine then had fewer nodes than BUILTIN_NODES.
        import AiTawan.builtin_nodes as builtins
        from AiTawan.core.node_registry import global_node_registry

        names = [cls.define_spec().node_type for cls in builtins.BUILTIN_NODES]
        missing = [n for n in names if not global_node_registry.is_registered(n)]
        if missing:
            raise RuntimeError(f"not registered: {', '.join(missing)}")
        return f"{len(names)} registered"

    def _shm() -> str:
        import numpy as np

        from AiTawan.sdk import images

        frame = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        name = images.write(frame, name=images.block_name_for("__selftest__"))
        try:
            ok = bool((images.read(name) == frame).all())
        finally:
            images.release(name)
        if not ok:
            raise RuntimeError("image round-trip mismatch")
        return "ok"

    def _qt_svg() -> str:
        from PySide6.QtSvg import QSvgRenderer
        from PySide6.QtWidgets import QApplication

        QApplication.instance() or QApplication(sys.argv[:1])
        from AiTawan.ui.icon_registry import icon_registry

        gear = icon_registry.find_ui_icon_path("gear")
        if gear is None:
            raise FileNotFoundError("ui/assets/icons/ui/gear.svg not bundled")
        if not QSvgRenderer(str(gear)).isValid():
            raise RuntimeError("Qt cannot render SVG (QtSvg / imageformats plugin missing)")
        return str(gear)

    def _main_window() -> str:
        from PySide6.QtWidgets import QApplication

        from AiTawan.ui.main_window import MainWindow

        app = QApplication.instance() or QApplication(sys.argv[:1])
        window = MainWindow(rep_endpoint="tcp://127.0.0.1:1", pub_endpoint="tcp://127.0.0.1:2")
        window.client.stop()
        window.close()
        app.processEvents()
        return "created (its node library is filled by the Engine at start-up)"

    def _ai_models() -> str:
        from AiTawan.core.aimodel import pack, unpack

        _head, files = unpack(pack({"task": "selftest"}, {"model.json": b"{}"}))
        if files.get("model.json") != b"{}":
            raise RuntimeError(".aimodel round-trip mismatch")
        parts = ["model files: ok"]
        try:
            import onnxruntime as ort

            parts.append(f"onnxruntime {ort.__version__} ({', '.join(ort.get_available_providers())})")
            from AiTawan.core.inference import cuda_dll_dirs

            dirs = cuda_dll_dirs()
            parts.append("CUDA/cuDNN folders: " + (", ".join(dirs) if dirs else "none found (CUDA backend unavailable)"))
        except ImportError:
            parts.append("onnxruntime: not installed (ONNX backends unavailable)")
        try:
            import torch

            parts.append(f"torch {torch.__version__} (cuda: {torch.cuda.is_available()})")
        except ImportError:
            parts.append("torch: not installed (PyTorch backends unavailable)")
        return "; ".join(parts)

    check("Plugin runtime libraries", _plugin_runtime)
    check("AiTawan SDK", _sdk)
    check("Built-in nodes", _builtin_nodes)
    check("Shared memory", _shm)
    check("AI model nodes", _ai_models)
    check("Qt + SVG icons", _qt_svg)
    check("Main window", _main_window)

    lines = [f"{APP_DISPLAY_NAME} {APP_VERSION} self-test"]
    for name, ok, detail in results:
        lines.append(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")
    report = "\n".join(lines)
    logger.info(report)
    try:
        log_dir().mkdir(parents=True, exist_ok=True)
        (log_dir() / "selftest-report.txt").write_text(report + "\n", encoding="utf-8")
    except OSError:
        pass
    print(report)
    return 0 if all(ok for _, ok, _ in results) else 1


def run_check_model(path: str, backend: Optional[str], image: Optional[str], out: Optional[str]) -> int:
    """Load a .aimodel with the chosen backend and run it on one image. Prints / writes a JSON result.
    The windowed exe has no console, so ``--out`` (or the log folder) is where the result can be read."""
    import json as _json

    from AiTawan.app_config import log_dir

    result: dict = {"ok": False, "model": path}
    try:
        import numpy as np

        from AiTawan.core import inference

        backend = backend or inference.BACKEND_ORT_CPU
        result["backend"] = backend
        if image:
            import cv2

            frame = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"cannot read image {image}")
        else:
            frame = np.full((480, 640, 3), 114, np.uint8)
        task = None
        from AiTawan.core.aimodel import read_header

        with open(path, "rb") as fh:
            task = read_header(fh.read()).get("task")
        model = inference.load_model(path, backend, task)
        result.update({"task": model.task, "classes": model.classes, "title": model.title,
                       "runtime": model.runner.version, "device": model.runner.device})
        run = inference.detect if model.task == "detect" else inference.classify
        result["result"] = run(model, frame)
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001 - reported to the caller
        result["error"] = f"{type(exc).__name__}: {exc}"
    text = _json.dumps(result, ensure_ascii=False, indent=1)
    targets = [Path(out)] if out else []
    try:
        log_dir().mkdir(parents=True, exist_ok=True)
        targets.append(log_dir() / "checkmodel-report.json")
    except OSError:
        pass
    for target in targets:
        try:
            target.write_text(text, encoding="utf-8")
        except OSError:
            pass
    if sys.stdout is not None:
        print(text)
    return 0 if result["ok"] else 1


def main() -> int:
    """Master entry point coordinating CLI arguments and process isolation."""
    from AiTawan.app_config import (
        APP_DISPLAY_NAME,
        APP_VERSION,
        describe_environment,
        install_excepthook,
        load_config,
        log_dir,
        port_is_free,
        setup_logging,
    )

    parser = argparse.ArgumentParser(description=f"{APP_DISPLAY_NAME} {APP_VERSION}")
    parser.add_argument(
        "--rep-port", type=int, default=None, help="ZMQ REP socket port (default: config or 5555)"
    )
    parser.add_argument(
        "--pub-port", type=int, default=None, help="ZMQ PUB socket port (default: config or 5556)"
    )
    parser.add_argument(
        "--plugin-dir",
        type=str,
        default=None,
        help=r"External plugin directory (default: config.json or C:\AiTawan-Plugins)",
    )
    parser.add_argument(
        "--engine-only",
        action="store_true",
        help="Run only the Engine process in headless mode",
    )
    parser.add_argument(
        "--ui-only",
        action="store_true",
        help="Run only the UI process (connects to existing engine)",
    )
    parser.add_argument("--version", action="version", version=f"{APP_DISPLAY_NAME} {APP_VERSION}")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Check the installation (libraries, icons, Qt) and exit (0 = OK)",
    )
    parser.add_argument(
        "--check-model",
        metavar="FILE",
        help="Load a .aimodel and run it once (support / release check), then exit (0 = OK)",
    )
    parser.add_argument("--backend", default=None, help="with --check-model: backend name (default ONNX Runtime (CPU))")
    parser.add_argument("--image", default=None, help="with --check-model: image file (default: a grey test image)")
    parser.add_argument("--out", default=None, help="with --check-model: also write the JSON result to this file")
    args = parser.parse_args()

    if args.self_test:
        setup_logging("selftest")
        return run_self_test()
    if args.check_model:
        setup_logging("checkmodel")
        return run_check_model(args.check_model, args.backend, args.image, args.out)

    cfg = load_config(args.plugin_dir, args.rep_port, args.pub_port)
    role = "engine" if args.engine_only else "ui"
    log_file = setup_logging(role)
    install_excepthook(role)
    logger.info(describe_environment(cfg))
    logger.info(f"Log file: {log_file}")

    stop_event = multiprocessing.Event()
    busy = [p for p in (cfg.rep_port, cfg.pub_port) if not port_is_free(p)]

    # 1. Headless / Engine-Only mode
    if args.engine_only:
        if busy:
            logger.error(
                f"Port(s) {busy} already in use - is another AiTawan Engine running? "
                "Change rep_port/pub_port in config.json or use --rep-port/--pub-port."
            )
            return 2
        try:
            run_engine_process(cfg.rep_port, cfg.pub_port, cfg.plugin_dir, stop_event)
            return 0
        except KeyboardInterrupt:
            stop_event.set()
            return 0

    # 2. UI-Only mode
    if args.ui_only:
        return run_ui_process(cfg.rep_port, cfg.pub_port, cfg.plugin_dir)

    # 3. Standard Dual-Process Mode (Process Isolation)
    if not acquire_single_instance():
        show_startup_error(
            APP_DISPLAY_NAME,
            "AiTawan Platform is already running.\n\n"
            "Close the other window first (or check the taskbar / Task Manager).",
        )
        return 3
    if busy:
        show_startup_error(
            APP_DISPLAY_NAME,
            f"Cannot start: network port(s) {', '.join(map(str, busy))} on this computer "
            "are already in use by another program.\n\n"
            "Close that program, or set other ports in\n"
            "C:\\ProgramData\\AiTawan\\config.json  (\"rep_port\" / \"pub_port\")."
            f"\n\nLog files: {log_dir()}",
        )
        return 2

    engine_process = multiprocessing.Process(
        target=run_engine_process,
        name="AiTawan-EngineProcess",
        args=(cfg.rep_port, cfg.pub_port, cfg.plugin_dir, stop_event),
    )
    engine_process.daemon = True
    engine_process.start()

    # Allow engine ZMQ server a moment to bind sockets
    time.sleep(0.3)

    exit_code = 0
    try:
        # UI event loop (app.exec() runs inside run_ui_process)
        exit_code = run_ui_process(cfg.rep_port, cfg.pub_port, cfg.plugin_dir)
    finally:
        # ALWAYS runs - normal close, exception, or Ctrl+C - so the Engine
        # process can never survive the UI and keep port 5555 bound.
        logger.info("Signaling Engine Process termination...")
        shutdown_engine_process(engine_process, stop_event)
        logger.info("AiTawan Platform exited cleanly.")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
