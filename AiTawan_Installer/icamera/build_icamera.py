"""Build iCamera into a standalone Windows folder (then AiTawan-iCamera.iss packs it).

    python build_icamera.py                  # dev build (PyInstaller)
    python build_icamera.py --tool nuitka    # release   (Nuitka: compiled to C)
    python build_icamera.py --console        # keep a console window (debugging)

Output (in this folder):
    dist\\iCamera\\iCamera.exe (+ support files)
    dist\\plugin\\icamera\\     the platform box, COMPILED (..\\plugins\\build_plugin.py: Nuitka .pyd, no source code)
                              --plugin-source: copy the .py files instead (quick dev builds)

NOT bundled (Hikrobot, installed on the PC by Hikrobot's installer): MvCameraControl.dll, MvImport.
The build stops if a MvImport folder is found inside the source tree, so it can never slip into a release.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import HERE, SOURCE_ROOT, check_source  # noqa: E402

NAME = "iCamera"
DIST = HERE / "dist"
APP_DIR = DIST / NAME
PLUGIN_OUT = DIST / "plugin" / "icamera"
BUILD = HERE / "build"
ICON = HERE / "assets" / "app.ico"
HIDDEN = ["zmq", "multiprocessing.shared_memory", "cv2", "numpy"]
EXCLUDE = ["tkinter", "pytest", "matplotlib", "torch", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtPdf",
           "PySide6.QtWebEngineCore", "PySide6.QtMultimedia", "PySide6.Qt3DCore", "PySide6.QtCharts",
           # the Hikrobot wrapper is loaded at run time from the MVS installation, never bundled
           "MvCameraControl_class", "CameraParams_header", "CameraParams_const", "MvErrorDefine_const",
           "PixelType_header"]


def version() -> str:
    text = (SOURCE_ROOT / "src" / "icamera" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else "0.0.0.0"


def check_no_hikrobot_files() -> None:
    found = [p for p in SOURCE_ROOT.rglob("MvCameraControl_class.py")] + list(SOURCE_ROOT.rglob("MvCameraControl.dll"))
    if found:
        raise SystemExit("[ERROR] Hikrobot files inside the source tree (they must not be released):\n  "
                         + "\n  ".join(map(str, found)))


def run(cmd: list[str]) -> None:
    print(">>> " + " ".join(cmd), flush=True)
    if subprocess.call(cmd, cwd=str(SOURCE_ROOT)) != 0:
        raise SystemExit("[ERROR] build failed")


def build_pyinstaller(console: bool) -> None:
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--name", NAME,
           "--distpath", str(DIST), "--workpath", str(BUILD), "--specpath", str(BUILD),
           "--paths", str(SOURCE_ROOT / "src"), "--onedir", "--console" if console else "--windowed"]
    if ICON.is_file():
        cmd += ["--icon", str(ICON)]
    for h in HIDDEN:
        cmd += ["--hidden-import", h]
    for e in EXCLUDE:
        cmd += ["--exclude-module", e]
    run(cmd + [str(SOURCE_ROOT / "run_icamera.py")])


def build_nuitka(console: bool) -> None:
    v = version()
    cmd = [sys.executable, "-m", "nuitka", "--standalone", "--assume-yes-for-downloads",
           "--enable-plugin=pyside6", f"--output-dir={BUILD / 'nuitka'}", f"--output-filename={NAME}.exe",
           "--include-package=icamera", "--include-module=zmq", "--include-module=multiprocessing.shared_memory",
           f"--windows-console-mode={'force' if console else 'disable'}",
           "--company-name=AiTawan Solution", "--product-name=AiTawan iCamera", f"--file-version={v}",
           f"--product-version={v}", "--file-description=AiTawan iCamera - industrial cameras for AiTawan Platform"]
    if ICON.is_file():
        cmd.append(f"--windows-icon-from-ico={ICON}")
    cmd += [f"--nofollow-import-to={e}" for e in EXCLUDE]
    env_src = str(SOURCE_ROOT / "src")
    print(f"(PYTHONPATH += {env_src})")
    import os  # noqa: PLC0415

    os.environ["PYTHONPATH"] = env_src + os.pathsep + os.environ.get("PYTHONPATH", "")
    run(cmd + [str(SOURCE_ROOT / "run_icamera.py")])
    out = BUILD / "nuitka" / "run_icamera.dist"
    if APP_DIR.exists():
        shutil.rmtree(APP_DIR)
    shutil.move(str(out), str(APP_DIR))


def copy_plugin(source: bool) -> None:
    if PLUGIN_OUT.exists():
        shutil.rmtree(PLUGIN_OUT)
    if source:
        shutil.copytree(SOURCE_ROOT / "plugin" / "icamera", PLUGIN_OUT,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))
        return
    sys.path.insert(0, str(HERE.parent / "plugins"))
    import build_plugin  # noqa: PLC0415

    try:
        build_plugin.build(SOURCE_ROOT / "plugin" / "icamera", PLUGIN_OUT.parent)
    except build_plugin.BuildError as exc:
        raise SystemExit(f"[ERROR] compiling the iCamera box: {exc}") from None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", choices=("pyinstaller", "nuitka"), default="pyinstaller")
    ap.add_argument("--console", action="store_true")
    ap.add_argument("--plugin-source", action="store_true", help="ship the box as .py (dev only)")
    args = ap.parse_args()
    check_source()
    check_no_hikrobot_files()
    (build_nuitka if args.tool == "nuitka" else build_pyinstaller)(args.console)
    copy_plugin(args.plugin_source)
    exe = APP_DIR / f"{NAME}.exe"
    if not exe.is_file():
        raise SystemExit(f"[ERROR] {exe} missing after the build")
    print(f"\nOK  iCamera {version()} -> {APP_DIR}\n    plugin -> {PLUGIN_OUT}\n"
          f"Installer: ISCC.exe /DMyAppVersion={version()} AiTawan-iCamera.iss")
    return 0


if __name__ == "__main__":
    sys.exit(main())
