"""Build script, installer script and user guide of AiTawan Platform.

    cd /d E:\\dev\\AiTawan_V2.0.0.0\\AiTawan_Installer\\platform
    python -m pytest -q tests

Needs the source code (default ..\\..\\AiTawan_Platform or %AITAWAN_PLATFORM_SRC%).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from paths import SOURCE_ROOT  # noqa: E402

sys.path.insert(0, str(SOURCE_ROOT))
sys.path.insert(0, str(SOURCE_ROOT / "src"))

import build_exe  # noqa: E402
import run_app  # noqa: E402
from AiTawan import app_config  # noqa: E402

ROOT = HERE


# ---------------------------------------------------------------------------
# Build script
# ---------------------------------------------------------------------------


def test_build_version_helpers():
    assert build_exe.read_version() == app_config.APP_VERSION
    assert build_exe.numeric_version("1.2.3") == "1.2.3.0"
    assert build_exe.numeric_version("2.0") == "2.0.0.0"


def test_build_script_never_bundles_plugins():
    source = (ROOT / "build_exe.py").read_text(encoding="utf-8")
    assert build_exe.PROJECT_ROOT == SOURCE_ROOT and build_exe.DIST_DIR == ROOT / "dist"
    assert build_exe.COMPANY_NAME == "AiTawan Solution" and build_exe.OUTPUT_NAME == "AiTawan-Platform"
    assert "--add-data" not in source
    assert "AiTawan-Plugins" not in "".join(build_exe.HIDDEN_IMPORTS)


def test_verify_and_trim_bundle(tmp_path):
    app = tmp_path / "AiTawan-Platform"
    (app / "sub").mkdir(parents=True)
    (app / "AiTawan-Platform.exe").write_bytes(b"MZ")
    (app / "sub" / "opengl32sw.dll").write_bytes(b"x" * 1000)
    assert "gear.svg" in " ".join(build_exe.verify_bundle(app))  # data missing -> reported

    for name in build_exe.REQUIRED_DATA_FILES:
        (app / "sub" / name).write_text("x")
    for icon in (build_exe.SRC_DIR / "AiTawan" / "builtin_nodes").glob("*.svg"):
        (app / "sub" / icon.name).write_text("x")
    assert build_exe.verify_bundle(app) == []

    assert build_exe.trim_bundle(app) == 1000
    assert not (app / "sub" / "opengl32sw.dll").exists()

    (app / "plugin.json").write_text("{}")
    assert any("plugin" in p for p in build_exe.verify_bundle(app))


def test_checksum(tmp_path):
    f = tmp_path / "setup.exe"
    f.write_bytes(b"abc")
    assert build_exe.write_checksum(f) == 0
    line = (tmp_path / "setup.exe.sha256").read_text()
    assert line.startswith("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


# ---------------------------------------------------------------------------
# Installer script & user docs
# ---------------------------------------------------------------------------


ISS = (ROOT / "AiTawan-Platform.iss").read_text(encoding="utf-8")


def test_installer_mutex_matches_app():
    assert f'#define MyAppMutex "{run_app.APP_MUTEX_NAME}"' in ISS


def test_installer_essentials():
    assert re.search(r"AppId=\{\{[0-9A-F-]{36}\}", ISS)
    assert "PrivilegesRequired=admin" in ISS
    assert "users-modify" in ISS  # plugin folder writable by users
    assert "--self-test" in ISS
    assert "uninsneveruninstall" in ISS  # plugins survive upgrades/uninstall
    assert r"dist\AiTawan-Platform" in ISS and "{#SrcRoot}\\examples" in ISS
    assert '#define MyAppName "AiTawan Platform"' in ISS and '#define MyAppPublisher "AiTawan Solution"' in ISS
    assert "AppId={{9C7E3F52-5B1A-4D8E-9E0B-2F4A6C1D7B3E}" in ISS        # never changes: upgrades keep working
    assert (ROOT / "assets" / "app.ico").is_file() and (ROOT / "assets" / "app.png").is_file()


def test_build_bat_finds_inno_setup():
    bat = (ROOT / "build.bat").read_text(encoding="utf-8")
    start = bat.index('set "PF86=%ProgramFiles(x86)%"')
    block = bat[bat.index('if /i "%MODE%"=="release" (', start):bat.index("rem ---- 1.")]
    assert "%ProgramFiles(x86)%" not in block  # its ")" would end the ( ) block
    assert "if defined ISCC if not exist" in block  # ISCC set by the user wins
    for place in (r"!PF86!\Inno Setup 6", r"!ProgramFiles!\Inno Setup 6", r"!LOCALAPPDATA!\Programs\Inno Setup 6"):
        assert place + r"\ISCC.exe" in block


def test_quickstart_is_utf8_with_bom_for_inno():
    raw = (ROOT / "QUICKSTART_TH.txt").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert "AiTawan Platform" in raw.decode("utf-8-sig")


def test_user_guide_exists():
    guide = ROOT / "docs" / "INSTALL_TH.md"
    text = guide.read_text(encoding="utf-8")
    for must in ("SHA256", "/VERYSILENT", "Plugin Folder", "--self-test", "Uninstall"):
        assert must in text


def test_build_env_requires_cuda12_onnxruntime_gpu(monkeypatch):
    import types

    def fake(version, providers):
        m = types.ModuleType("onnxruntime")
        m.__version__ = version
        m.get_available_providers = lambda: providers
        monkeypatch.setitem(sys.modules, "onnxruntime", m)
        return [p for p in build_exe.check_build_env("pyinstaller") if "onnxruntime" in p]

    assert fake("1.26.0", ["CUDAExecutionProvider", "CPUExecutionProvider"]) == []
    assert "CUDA 13" in fake("1.30.0", ["CUDAExecutionProvider", "CPUExecutionProvider"])[0]
    assert "no CUDA support" in fake("1.26.0", ["CPUExecutionProvider"])[0]
    assert "onnxruntime" in "".join(build_exe.HIDDEN_IMPORTS) and "torch" in build_exe.EXCLUDED_MODULES
