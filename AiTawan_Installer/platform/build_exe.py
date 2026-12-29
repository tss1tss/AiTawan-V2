"""Build AiTawan Platform into a standalone Windows application folder.

    python build_exe.py                     # dev build   (PyInstaller, fast)
    python build_exe.py --tool nuitka       # release     (Nuitka: compiled to C = IP protection)
    python build_exe.py --console           # keep a console window (debugging)

Source code: paths.SOURCE_ROOT (default ..\\..\\AiTawan_Platform, or %AITAWAN_PLATFORM_SRC%).
Output (both tools), inside this installer folder: dist\\AiTawan-Platform\\AiTawan-Platform.exe (+ support files).
The installer (AiTawan-Platform.iss) packs that folder.
Full pipeline incl. smoke test, signing and installer: build.bat release

Rules (AGENTS.md rule 8 / DECISIONS.md):
- The core code in src/AiTawan is bundled (compiled with Nuitka for releases).
- EXCLUDES the external plugin directory (C:\\AiTawan-Plugins): plugins are
  never bundled; they stay raw .py files loaded at runtime.
- Package data (node icons in builtin_nodes/, ui/assets/icons/ui/*) is
  collected from the AiTawan package itself.
- "Plugin runtime": the third-party libraries plugins may import from the exe
  (they cannot pip-install on customer PCs) are listed in PLUGIN_RUNTIME.
"""

from __future__ import annotations

import argparse
import datetime
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import HERE, SOURCE_ROOT, check_source  # noqa: E402

PROJECT_ROOT = SOURCE_ROOT              # the source code
SRC_DIR = PROJECT_ROOT / "src"
ENTRY_POINT = PROJECT_ROOT / "run_app.py"
OUTPUT_NAME = "AiTawan-Platform"
DIST_DIR = HERE / "dist"               # outputs stay in the installer folder
APP_DIR = DIST_DIR / OUTPUT_NAME
BUILD_DIR = HERE / "build"
APP_ICON = HERE / "assets" / "app.ico"

COMPANY_NAME = "AiTawan Solution"
PRODUCT_NAME = "AiTawan Platform"
FILE_DESCRIPTION = "AiTawan Platform - visual programming for AI & automation"
COPYRIGHT = f"(c) {datetime.date.today().year} AiTawan Solution"

# Libraries available to plugins and Python Script nodes inside the exe.
#   module name -> distribution name (for package metadata / version checks)
PLUGIN_RUNTIME = {
    "numpy": "numpy",
    "cv2": "opencv-python-headless",
    "pydantic": "pydantic",
    "zmq": "pyzmq",
}

HIDDEN_IMPORTS = [
    "multiprocessing.shared_memory",
    "multiprocessing.synchronize",
    "zmq.asyncio",
    "PySide6.QtSvg",
    "AiTawan.sdk",
    "AiTawan.sdk.images",
    "AiTawan.sdk.testing",
    # .aimodel files (AI model nodes); imported lazily, listed so both builders always ship them
    "cryptography.hazmat.primitives.ciphers.aead",
    "cryptography.exceptions",
    # AI model nodes: ONNX Runtime (onnxruntime-gpu, CUDA 12 build) - imported lazily by AiTawan.core.inference
    "onnxruntime",
]

# onnxruntime: the runtime only (onnxruntime + onnxruntime.capi with its DLLs such as
# onnxruntime_providers_cuda.dll). Its optional tool sub-packages (transformers, quantization, tools) import
# torch / onnx and are not needed to run a model, so they are not collected.
ONNXRUNTIME_PACKAGES = ["onnxruntime.capi"]
# onnxruntime-gpu PyPI builds <= 1.26 use CUDA 12.x + cuDNN 9 (1.27+ need CUDA 13); see docs\RELEASE.md section 8
ONNXRUNTIME_MAX = (1, 27)

# Not used by the app -> excluded to shrink the bundle
EXCLUDED_MODULES = [
    "tkinter",
    "tornado",
    "setuptools",
    "pytest",
    "IPython",
    "matplotlib",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtMultimedia",
    "PySide6.QtCharts",
    "PySide6.Qt3DCore",
    "torch",  # PyTorch backends use the customer's own torch; never bundled (several GB)
    "torchvision",
]

# Files removed from the finished folder (large, unused by a QGraphicsView app).
# The smoke test (tools/smoke_test.py + --self-test) verifies nothing needed is gone.
TRIM_FILES = [
    "opengl32sw.dll",  # 20 MB software-OpenGL fallback
    "Qt6VirtualKeyboard.dll",
    "qtvirtualkeyboardplugin.dll",
    "Qt6Quick.dll",
    "Qt6Qml.dll",
    "Qt6QmlModels.dll",
    "Qt6QmlMeta.dll",
    "Qt6QmlWorkerScript.dll",
    "Qt6Pdf.dll",
    "qpdf.dll",
]

# Files that MUST be inside the finished folder (checked after every build)
REQUIRED_DATA_FILES = [
    "gear.svg",  # ui/assets/icons/ui
    "app.png",  # window icon
    "check.svg",  # check mark of the check boxes
]


def read_version() -> str:
    text = (SRC_DIR / "AiTawan" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
    return match.group(1) if match else "0.0.0"


def numeric_version(version: str) -> str:
    """'1.2.3' -> '1.2.3.0' (Windows file versions need 4 numbers)."""
    parts = [int(p) for p in re.findall(r"\d+", version)[:4]]
    return ".".join(str(p) for p in (parts + [0, 0, 0, 0])[:4])


def check_build_env(tool: str) -> list[str]:
    """Problems that would make a release unusable - found BEFORE the long build."""
    problems: list[str] = []
    try:
        import onnxruntime as ort  # noqa: PLC0415

        version = tuple(int(x) for x in re.findall(r"\d+", ort.__version__)[:2])
        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" not in providers:
            problems.append(f"onnxruntime {ort.__version__} has no CUDA support (CPU package installed?) - "
                            'run: pip uninstall -y onnxruntime onnxruntime-gpu && pip install "onnxruntime-gpu>=1.21,<1.27"')
        elif version >= ONNXRUNTIME_MAX:
            problems.append(f"onnxruntime-gpu {ort.__version__} needs CUDA 13 on customer PCs - install the CUDA 12 "
                            'build: pip install "onnxruntime-gpu>=1.21,<1.27"')
    except ImportError:
        problems.append('onnxruntime-gpu is not installed: pip install "onnxruntime-gpu>=1.21,<1.27"')
    try:
        import cryptography  # noqa: F401, PLC0415
    except ImportError:
        problems.append("cryptography is not installed: pip install cryptography")
    module = "nuitka" if tool == "nuitka" else "PyInstaller"
    try:
        __import__(module)
    except ImportError:
        problems.append(f"{module} is not installed: pip install {module.lower()}")
    return problems


def run(cmd: list[str]) -> int:
    print("\n>>> " + " ".join(cmd) + "\n", flush=True)
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# PyInstaller (dev builds)
# ---------------------------------------------------------------------------


def write_pyinstaller_version_file(version: str) -> Path:
    nv = numeric_version(version)
    tup = ", ".join(nv.split("."))
    content = f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers=({tup}), prodvers=({tup}), mask=0x3f, flags=0x0,
                    OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('CompanyName', '{COMPANY_NAME}'),
      StringStruct('FileDescription', '{FILE_DESCRIPTION}'),
      StringStruct('FileVersion', '{nv}'),
      StringStruct('InternalName', '{OUTPUT_NAME}'),
      StringStruct('LegalCopyright', '{COPYRIGHT}'),
      StringStruct('OriginalFilename', '{OUTPUT_NAME}.exe'),
      StringStruct('ProductName', '{PRODUCT_NAME}'),
      StringStruct('ProductVersion', '{version}')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    path = BUILD_DIR / "version_info.txt"
    path.write_text(content, encoding="utf-8")
    return path


def build_with_pyinstaller(version: str, console: bool) -> int:
    print("=" * 70)
    print(f"Building {OUTPUT_NAME} {version} with PyInstaller (dev build)")
    print("=" * 70)
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name", OUTPUT_NAME,
        "--noconfirm", "--clean", "--onedir",
        "--distpath", str(DIST_DIR),
        "--workpath", str(BUILD_DIR / "pyinstaller"),
        "--specpath", str(BUILD_DIR),
        "--paths", str(SRC_DIR),
        "--collect-all", "AiTawan",  # all AiTawan modules incl. sdk + package data (icons)
        "--version-file", str(write_pyinstaller_version_file(version)),
    ]
    if APP_ICON.is_file():
        cmd += ["--icon", str(APP_ICON)]
    for module in HIDDEN_IMPORTS:
        cmd += ["--hidden-import", module]
    for module, dist in PLUGIN_RUNTIME.items():
        cmd += ["--collect-submodules", module, "--copy-metadata", dist]
    cmd += ["--collect-binaries", "onnxruntime"]
    for package in ONNXRUNTIME_PACKAGES:
        cmd += ["--collect-submodules", package]
    for module in EXCLUDED_MODULES:
        cmd += ["--exclude-module", module]
    cmd.append("--console" if console else "--windowed")
    cmd.append(str(ENTRY_POINT))
    return run(cmd)


# ---------------------------------------------------------------------------
# Nuitka (release builds: compiled to C)
# ---------------------------------------------------------------------------


def build_with_nuitka(version: str, console: bool) -> int:
    print("=" * 70)
    print(f"Building {OUTPUT_NAME} {version} with Nuitka (release build, compiled)")
    print("=" * 70)
    out_dir = BUILD_DIR / "nuitka"
    cmd = [
        sys.executable, "-m", "nuitka",
        "--standalone",
        "--assume-yes-for-downloads",
        f"--output-dir={out_dir}",
        f"--output-filename={OUTPUT_NAME}.exe",
        "--enable-plugin=pyside6",
        "--include-qt-plugins=sensible,imageformats,iconengines",  # SVG icons need these
        "--noinclude-qt-translations",
        "--include-package=AiTawan",  # compiled core incl. AiTawan.sdk for plugins
        "--include-package-data=AiTawan",  # node icons, ui assets
        f"--include-distribution-metadata={','.join(PLUGIN_RUNTIME.values())}",
        f"--company-name={COMPANY_NAME}",
        f"--product-name={PRODUCT_NAME}",
        f"--file-description={FILE_DESCRIPTION}",
        f"--copyright={COPYRIGHT}",
        f"--file-version={numeric_version(version)}",
        f"--product-version={numeric_version(version)}",
        "--windows-console-mode=" + ("force" if console else "disable"),
    ]
    if APP_ICON.is_file():
        cmd.append(f"--windows-icon-from-ico={APP_ICON}")
    for module in HIDDEN_IMPORTS:
        cmd.append(f"--include-module={module}")
    for module in PLUGIN_RUNTIME:
        cmd.append(f"--include-module={module}")
    for package in ONNXRUNTIME_PACKAGES:
        cmd.append(f"--include-package={package}")
    for module in EXCLUDED_MODULES:
        cmd.append(f"--nofollow-import-to={module}")
    cmd.append(str(ENTRY_POINT))

    code = run(cmd)
    if code != 0:
        return code
    produced = out_dir / f"{ENTRY_POINT.stem}.dist"
    if not produced.is_dir():
        print(f"ERROR: Nuitka output folder not found: {produced}")
        return 1
    if APP_DIR.exists():
        shutil.rmtree(APP_DIR)
    APP_DIR.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(produced), str(APP_DIR))
    return 0


# ---------------------------------------------------------------------------
# Post-build: trim, verify, build info
# ---------------------------------------------------------------------------


def trim_bundle(app_dir: Path) -> int:
    removed_bytes = 0
    for path in app_dir.rglob("*"):
        if path.is_file() and path.name in TRIM_FILES:
            removed_bytes += path.stat().st_size
            path.unlink()
            print(f"  trimmed {path.relative_to(app_dir)}")
    print(f"  -> {removed_bytes / 1_048_576:.1f} MB removed")
    return removed_bytes


def verify_bundle(app_dir: Path) -> list[str]:
    problems: list[str] = []
    exe = app_dir / f"{OUTPUT_NAME}.exe"
    if not exe.is_file():
        problems.append(f"missing {exe.name}")
    names = {p.name for p in app_dir.rglob("*") if p.is_file()}
    for required in REQUIRED_DATA_FILES:
        if required not in names:
            problems.append(f"missing data file '{required}' (package data not collected)")
    # Built-in node icons that exist in the source tree must be in the bundle too
    icons = sorted((SRC_DIR / "AiTawan" / "builtin_nodes").glob("*.svg"))
    icons += sorted((SRC_DIR / "AiTawan" / "builtin_nodes").glob("*.png"))  # Node Builder exports may be .png
    for icon in icons:
        if icon.name not in names:
            problems.append(f"missing built-in node icon '{icon.name}'")
    # Plugins must NOT be bundled
    plugin_markers = [p for p in app_dir.rglob("plugin.json")]
    if plugin_markers:
        problems.append(f"plugin files bundled by mistake: {plugin_markers[:3]}")
    return problems


def folder_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1_048_576


def write_build_info(app_dir: Path, version: str, tool: str) -> None:
    commit = ""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(PROJECT_ROOT), text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass
    info = (
        f"product={PRODUCT_NAME}\nversion={version}\ntool={tool}\n"
        f"built={datetime.datetime.now().isoformat(timespec='seconds')}\n"
        f"python={sys.version.split()[0]}\ncommit={commit or 'n/a'}\n"
    )
    (app_dir / "BUILD_INFO.txt").write_text(info, encoding="utf-8")


def write_checksum(path: Path) -> int:
    import hashlib

    if not path.is_file():
        print(f"File not found: {path}")
        return 1
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    line = f"{digest.hexdigest()}  {path.name}\n"
    path.with_name(path.name + ".sha256").write_text(line, encoding="ascii")
    print(line.strip())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AiTawan Platform build script")
    parser.add_argument("--tool", choices=["pyinstaller", "nuitka"], default="pyinstaller",
                        help="pyinstaller = fast dev build, nuitka = compiled release build")
    parser.add_argument("--console", action="store_true",
                        help="Keep a console window (debug builds)")
    parser.add_argument("--no-trim", action="store_true", help="Do not remove unused Qt files")
    parser.add_argument("--print-version", action="store_true", help="Print version and exit")
    parser.add_argument("--print-file-version", action="store_true",
                        help="Print 4-part Windows file version and exit")
    parser.add_argument("--sha256", type=Path, metavar="FILE",
                        help="Write FILE.sha256 (checksum for the download page) and exit")
    args = parser.parse_args()

    check_source()
    version = read_version()
    if args.print_version:
        print(version)
        return 0
    if args.print_file_version:
        print(numeric_version(version))
        return 0
    if args.sha256:
        return write_checksum(args.sha256)
    print(f"Source:       {PROJECT_ROOT}")
    print(f"Output:       {APP_DIR}")
    print(f"Version:      {version}")
    print("Plugins: the external plugin directory is NOT bundled (loaded at runtime).")

    problems = check_build_env(args.tool)
    if problems:
        print("\nBUILD ENVIRONMENT NOT READY:")
        for p in problems:
            print(f"  - {p}")
        return 1

    builder = build_with_nuitka if args.tool == "nuitka" else build_with_pyinstaller
    code = builder(version, args.console)
    if code != 0:
        print(f"\nBUILD FAILED (exit code {code})")
        return code

    if not args.no_trim:
        print("\nTrimming unused files...")
        trim_bundle(APP_DIR)

    print("\nVerifying bundle...")
    problems = verify_bundle(APP_DIR)
    write_build_info(APP_DIR, version, args.tool)
    for problem in problems:
        print(f"  ERROR: {problem}")
    if problems:
        return 1

    print(f"\nOK: {APP_DIR}  ({folder_size_mb(APP_DIR):.0f} MB)")
    print("Next: python tools\\smoke_test.py   (then build the installer: build.bat release)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
