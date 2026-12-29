"""Build tooling of the AiTawan Trainer installer (runtime pack, model packs, media) - no network, no Windows needed.

The integration test builds a real runtime folder from fake wheels with the real ``pip install --target``
cross-platform command, so the pip flags, _pth patching, stripping, notices and manifest are exercised.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

INSTALLER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(INSTALLER / "runtime"))
sys.path.insert(0, str(INSTALLER / "models"))
sys.path.insert(0, str(INSTALLER))

from paths import SOURCE_ROOT  # noqa: E402

REPO = SOURCE_ROOT                      # source code (aitawan_setup, aitawan_trainer)
sys.path.insert(0, str(REPO))

import build_model_packs  # noqa: E402
import build_runtime as br  # noqa: E402
import build_trainer as bt  # noqa: E402

from aitawan_setup.manifest import read_manifest, verify_manifest  # noqa: E402

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def make_wheel(folder: Path, name: str, version: str, files: dict[str, bytes],
               tag: str = "cp312-cp312-win_amd64") -> Path:
    distinfo = f"{name}-{version}.dist-info"
    content = dict(files)
    content[f"{distinfo}/METADATA"] = (f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
                                       f"License: BSD-3-Clause\n\nlong description\n").encode()
    content[f"{distinfo}/WHEEL"] = f"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\nTag: {tag}\n".encode()
    content[f"{distinfo}/LICENSE"] = b"license text"
    record = []
    for path, data in content.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{path},sha256={digest},{len(data)}")
    record.append(f"{distinfo}/RECORD,,")
    content[f"{distinfo}/RECORD"] = ("\n".join(record) + "\n").encode()
    whl = folder / f"{name}-{version}-{tag}.whl"
    with zipfile.ZipFile(whl, "w") as z:
        for path, data in content.items():
            z.writestr(path, data)
    return whl


def python_with_pip() -> str | None:
    for exe in (sys.executable, shutil.which("python3"), shutil.which("python")):
        if exe and subprocess.run([exe, "-m", "pip", "--version"], capture_output=True).returncode == 0:
            return exe
    return None


@pytest.fixture
def build_env(tmp_path, monkeypatch):
    """Redirect every build folder of build_runtime / build_model_packs / build_trainer into tmp_path."""
    build = tmp_path / "build"
    cache = build / "cache"
    mapping = {"BUILD": build, "CACHE": cache, "WHEELHOUSE": cache / "wheelhouse",
               "OUT_RUNTIME": build / "runtime", "OUT_PACKS": build / "packs",
               "ISS_INC": build / "runtime-pack.iss.inc",
               "LOCK_TXT": tmp_path / "requirements.lock.txt", "LOCK_JSON": tmp_path / "runtime.lock.json"}
    for k, v in mapping.items():
        monkeypatch.setattr(br, k, v)
    monkeypatch.setattr(build_model_packs, "BUILD", build)
    monkeypatch.setattr(build_model_packs, "SOURCE", cache / "models-src")
    monkeypatch.setattr(build_model_packs, "STAGING", build / "model-staging")
    monkeypatch.setattr(build_model_packs, "OUT_PACKS", build / "packs")
    monkeypatch.setattr(build_model_packs, "ISS_INC", build / "model-packs.iss.inc")
    monkeypatch.setattr(bt, "BUILD", build)
    build.mkdir()
    return mapping


CFG = {"schema": "aitawan-runtime-config/1", "name": "trainer", "revision": 3,
       "python": {"version": "3.12.10", "embed_url": "https://example.invalid/python-3.12.10-embed-amd64.zip"},
       "cuda": "12.6", "torch_index_url": "https://example.invalid/cu126",
       "requirements": ["torch==9.9.0+cu126", "tinylib==1.0"], "strip": ["torch/lib/*.lib", "torch/include"]}


def fake_embed(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("python.exe", b"MZ python")
        z.writestr("pythonw.exe", b"MZ pythonw")
        z.writestr("python312.dll", b"dll")
        z.writestr("python312.zip", b"PK stdlib")
        z.writestr("python312._pth", "python312.zip\r\n.\r\n#import site\r\n")
    return path


# ---------------------------------------------------------------------------
# unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fname,expected", [
    ("torch-2.9.0+cu126-cp312-cp312-win_amd64.whl", ("torch", "2.9.0+cu126")),
    ("PySide6_Essentials-6.8.1-cp39-abi3-win_amd64.whl", ("pyside6-essentials", "6.8.1")),
    ("typing_extensions-4.12.2-py3-none-any.whl", ("typing-extensions", "4.12.2")),
    ("pkg-1.0-1build-py3-none-any.whl", ("pkg", "1.0")),
])
def test_parse_wheel_name(fname, expected):
    assert br.parse_wheel_name(fname) == expected


def test_parse_wheel_name_rejects_sdist():
    with pytest.raises(br.BuildError):
        br.parse_wheel_name("torch-2.9.0.tar.gz")


def test_ids_and_tags():
    assert br.py_tags("3.12.10") == ("312", "cp312")
    assert br.runtime_id("3.12.10", "2.9.0+cu126", "12.6", 2) == "py31210-torch2.9.0-cu126-r2"


def test_repo_config_pins_torch_and_refuses_unset_versions(tmp_path):
    cfg = br.load_config(br.CONFIG)                       # the shipped config: versions chosen
    reqs = " ".join(cfg["requirements"])
    assert "torch==2.14.0" in reqs and "torchvision==0.29.0" in reqs and "cu126" in cfg["torch_index_url"]
    unset = json.loads(br.CONFIG.read_text(encoding="utf-8"))
    unset["requirements"] = ["torch==SET_ME" if r.startswith("torch==") else r for r in unset["requirements"]]
    f = tmp_path / "runtime.json"
    f.write_text(json.dumps(unset), encoding="utf-8")
    with pytest.raises(br.BuildError, match="SET_ME"):
        br.load_config(f)


def test_write_lock_rules(tmp_path):
    wh = tmp_path / "w"
    wh.mkdir()
    cfg = dict(CFG)
    cpu = make_wheel(wh, "torch", "9.9.0", {"torch/__init__.py": b""})
    with pytest.raises(br.BuildError, match="not a CUDA build"):
        br.write_lock([cpu], cfg, "abc", tmp_path / "l.txt", tmp_path / "l.json")
    a = make_wheel(wh, "torch", "9.9.0+cu126", {"torch/__init__.py": b""})
    b = make_wheel(wh, "torch", "9.9.1+cu126", {"torch/__init__.py": b""})
    with pytest.raises(br.BuildError, match="more than one"):
        br.write_lock([a, b], cfg, "abc", tmp_path / "l.txt", tmp_path / "l.json")
    with pytest.raises(br.BuildError, match="torch wheel missing"):
        br.write_lock([make_wheel(wh, "tinylib", "1.0", {"tinylib.py": b""})], cfg, "abc",
                      tmp_path / "l.txt", tmp_path / "l.json")


def test_patch_pth_and_strip(tmp_path):
    (tmp_path / "python312._pth").write_text("python312.zip\n.\n#import site\n")
    br.patch_pth(tmp_path, "3.12.10")
    assert b"\r\r" not in (tmp_path / "python312._pth").read_bytes()     # no doubled CR on Windows
    assert (tmp_path / "python312._pth").read_text().splitlines() == [
        "python312.zip", ".", "Lib\\site-packages", "..\\app", "import site"]
    with pytest.raises(br.BuildError):
        br.patch_pth(tmp_path, "3.13.1")
    site = tmp_path / "sp"
    (site / "torch" / "lib").mkdir(parents=True)
    (site / "torch" / "include" / "c10").mkdir(parents=True)
    (site / "torch" / "lib" / "dnnl.lib").write_bytes(b"x" * 10)
    (site / "torch" / "lib" / "c10.dll").write_bytes(b"x" * 7)
    (site / "torch" / "include" / "c10" / "a.h").write_bytes(b"x" * 5)
    assert br.strip_runtime(site, ["torch/lib/*.lib", "torch/include"]) == 15
    assert (site / "torch" / "lib" / "c10.dll").exists()
    assert not (site / "torch" / "include").exists()


def test_seven_zip_and_iss_include():
    cmd = br.seven_zip_cmd("7z.exe", Path("out.7z"))
    assert "-ms=64m" in cmd and "-m0=lzma2" in cmd and cmd[1] == "a"
    inc = br.iss_include({"runtime_id": "r", "file": "runtime-r.7z", "sha256": "ab", "unpacked_size": 12,
                          "torch": "9", "cuda": "12.6"})
    assert '#define RuntimeUnpackedSize "12"' in inc and '#define RuntimePackSha256 "ab"' in inc


def test_pip_install_cmd_is_cross_platform_and_locked(tmp_path):
    cmd = br.pip_install_cmd("3.12.10", tmp_path / "t", tmp_path / "w", tmp_path / "l.txt")
    for flag in ("--no-index", "--require-hashes", "--no-deps", "--only-binary=:all:", "--target"):
        assert flag in cmd
    assert cmd[cmd.index("--platform") + 1] == "win_amd64"
    assert cmd[cmd.index("--python-version") + 1] == "312"


# ---------------------------------------------------------------------------
# integration: lock -> build -> pack (fake 7z) -> media
# ---------------------------------------------------------------------------


@pytest.mark.skipif(python_with_pip() is None, reason="needs a Python with pip")
def test_runtime_build_end_to_end(build_env, tmp_path, monkeypatch):
    cfg_path = tmp_path / "runtime.json"
    cfg_path.write_text(json.dumps(CFG))
    wh = build_env["WHEELHOUSE"]
    wh.mkdir(parents=True)
    wheels = [
        make_wheel(wh, "torch", "9.9.0+cu126", {
            "torch/__init__.py": b"__version__ = '9.9.0+cu126'\n",
            "torch/lib/c10.dll": b"dll" * 100, "torch/lib/dnnl.lib": b"lib" * 1000,
            "torch/include/c10/a.h": b"header"}),
        make_wheel(wh, "tinylib", "1.0", {"tinylib.py": b"X = 1\n"}, tag="py3-none-any"),
    ]
    embed = fake_embed(build_env["CACHE"] / "python-3.12.10-embed-amd64.zip")
    lock = br.write_lock(wheels, CFG, br.sha256_file(embed), build_env["LOCK_TXT"], build_env["LOCK_JSON"])
    assert lock["runtime_id"] == "py31210-torch9.9.0-cu126-r3"
    assert "--hash=sha256:" in build_env["LOCK_TXT"].read_text()

    monkeypatch.setattr(br.sys, "executable", python_with_pip())
    root = br.cmd_build(type("A", (), {"config": cfg_path})())
    site = root / "Lib" / "site-packages"
    assert (site / "torch" / "__init__.py").is_file() and (site / "tinylib.py").is_file()
    assert (site / "torch" / "lib" / "c10.dll").is_file()
    assert not (site / "torch" / "lib" / "dnnl.lib").exists()          # stripped
    assert not (site / "torch" / "include").exists()
    assert not (site / "bin").exists()
    assert "..\\app" in (root / "python312._pth").read_text()
    notices = (root / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    assert "torch 9.9.0+cu126" in notices and "BSD-3-Clause" in notices
    manifest = read_manifest(root / "runtime-manifest.json")
    assert manifest["runtime_id"] == lock["runtime_id"] and manifest["torch"] == "9.9.0+cu126"
    assert verify_manifest(root, manifest).ok

    # embedded python replaced by a different file -> build refuses
    embed.write_bytes(b"tampered")
    with pytest.raises(br.BuildError, match="SHA256 differs"):
        br.cmd_build(type("A", (), {"config": cfg_path})())
    fake_embed(embed)

    # pack with a fake 7-Zip that just zips the folder (records the command line)
    fake = tmp_path / "fake7z.py"
    fake.write_text("import sys, shutil, pathlib\n"
                    "out = pathlib.Path(sys.argv[-2])\n"
                    "pathlib.Path(str(out) + '.args').write_text(' '.join(sys.argv[1:]))\n"
                    "shutil.make_archive(str(out), 'zip', '.')\n"
                    "pathlib.Path(str(out) + '.zip').rename(out)\n")
    launcher = tmp_path / "7z"
    launcher.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{fake}' \"$@\"\n")
    launcher.chmod(launcher.stat().st_mode | stat.S_IEXEC)
    if os.name == "nt":
        pytest.skip("fake 7z launcher is a POSIX shell script")
    info = br.cmd_pack(type("A", (), {"seven_zip": str(launcher)})())
    archive = build_env["OUT_PACKS"] / info["file"]
    assert archive.is_file() and info["sha256"] == br.sha256_file(archive)
    assert info["unpacked_size"] > manifest["total_size"]
    assert f'#define RuntimeId "{lock["runtime_id"]}"' in build_env["ISS_INC"].read_text()
    assert (archive.parent / (archive.name + ".sha256")).read_text().startswith(info["sha256"])

    # media assembly: release needs the legal approval reference
    setup = tmp_path / "AiTawan-Trainer-Setup-0.1.0.exe"
    setup.write_bytes(b"MZ setup")
    vc = tmp_path / "vc_redist.x64.exe"
    vc.write_bytes(b"MZ vc")
    with pytest.raises(br.BuildError, match="nvidia-approval"):
        bt.assemble_media("0.1.0", setup, info, [], vc, release=True, approval=None,
                          out_root=tmp_path / "media", extra_docs=[])
    media = bt.assemble_media("0.1.0", setup, info, [], vc, release=False, approval=None,
                              out_root=tmp_path / "media", extra_docs=[])
    assert media.name.endswith("-INTERNAL-TEST")
    assert (media / "INTERNAL-NOT-FOR-DISTRIBUTION.txt").is_file()
    assert b"\r\r" not in (media / "SHA256SUMS.txt").read_bytes()
    sums = (media / "SHA256SUMS.txt").read_text().splitlines()
    assert any(line.endswith("*packs\\" + info["file"]) for line in sums)
    meta = json.loads((media / "media.json").read_text())
    assert meta["release"] is False and meta["nvidia_redistribution_approval"] is None
    media = bt.assemble_media("0.1.0", setup, info, [], vc, release=True, approval="LEGAL-1",
                              out_root=tmp_path / "media", extra_docs=[])
    assert json.loads((media / "media.json").read_text())["nvidia_redistribution_approval"] == "LEGAL-1"
    assert not (media / "INTERNAL-NOT-FOR-DISTRIBUTION.txt").exists()


# ---------------------------------------------------------------------------
# model packs, app staging, installer script
# ---------------------------------------------------------------------------


def test_model_packs_config():
    cfg = build_model_packs.load_config()
    order = [p["pack"] for p in build_model_packs.ordered_packs(cfg)]
    assert order[0] == "dinov2-small-base"
    for pack in cfg["packs"]:
        for e in pack["entries"]:
            assert e["url"].startswith("https://dl.fbaipublicfiles.com/dinov2/")
            assert e["license"] == "Apache-2.0" and e["license_file"]
    inc = build_model_packs.iss_include([
        {"pack": "a", "title": "A", "file": "a.7z", "sha256": "1", "unpacked_size": 5},
        {"pack": "b", "title": "B", "file": "b.7z", "sha256": "2", "unpacked_size": 6}])
    assert '#define MP1_Id "a"' in inc and '#define MP2_File "b.7z"' in inc and "ModelPackCount 2" in inc


def test_model_packs_config_needs_one_required(tmp_path):
    cfg = build_model_packs.load_config()
    for p in cfg["packs"]:
        p["required"] = True
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps(cfg))
    with pytest.raises(br.BuildError):
        build_model_packs.load_config(bad)


def test_model_packs_install_dev_store(build_env, tmp_path):
    """'install --dest': unpacked store with catalog.d, weights and licenses; packs not downloaded are skipped."""
    from aitawan_setup.models import load_catalog, verify_catalog  # noqa: PLC0415

    src = build_model_packs.SOURCE
    src.mkdir(parents=True)
    (src / "dinov2-LICENSE.txt").write_text("Apache License 2.0", encoding="utf-8")
    cfg = build_model_packs.load_config()
    for e in cfg["packs"][0]["entries"]:
        (src / e["source"]).write_bytes(e["id"].encode() * 10)
    dest = tmp_path / "store"
    build_model_packs.cmd_install(cfg, dest)
    cat = load_catalog(dest)
    assert sorted(cat.entries) == sorted(e["id"] for e in cfg["packs"][0]["entries"])
    assert verify_catalog(cat, deep=True) == []


def test_stage_app(build_env):
    staged = bt.stage_app(build_env["BUILD"] / "app", "0.1.0")
    assert "aitawan_dataset" in staged and "aitawan_setup" in staged
    assert not list((build_env["BUILD"] / "app").rglob("__pycache__"))
    inc = (build_env["BUILD"] / "app.iss.inc").read_text()
    assert '#define MyAppFileVersion "0.1.0.0"' in inc
    assert ("AppHasGui" in inc) == (REPO / "aitawan_trainer" / "gui").is_dir()


def test_version_helpers():
    assert bt.read_version().count(".") >= 2
    assert bt.numeric_version("1.2") == "1.2.0.0"
    assert bt.numeric_version("0.3.1+local") == "0.3.1.0"


def test_installer_script_essentials():
    iss = (INSTALLER / "AiTawan-Trainer.iss").read_text(encoding="utf-8")
    assert "#if VER < EncodeVer(6,5,0)" in iss
    assert "ArchiveExtraction=enhanced/nopassword" in iss
    for inc in ("app.iss.inc", "runtime-pack.iss.inc", "model-packs.iss.inc"):
        assert inc in iss
    ext = [ln for ln in iss.splitlines() if "extractarchive" in ln]
    assert len(ext) >= 2
    assert iss.count('Hash: "{#') >= 2                      # every external pack is SHA256-checked
    assert "{9C7E3F52-5B1A-4D8E-9E0B-2F4A6C1D7B3E}" not in iss  # not the platform's AppId
    assert "aitawan_setup post-install" in iss
    assert '#define MyAppName "AiTawan Trainer"' in iss and '#define MyAppPublisher "AiTawan Solution"' in iss
    assert "AppId={{375F2146-74AD-4D71-9005-04C921EE1287}" in iss        # never changes: upgrades keep working
    assert '#define BuildDir "build"' in iss and (INSTALLER / "assets" / "app.ico").is_file()
    assert b"\r\n" in (INSTALLER / "AiTawan-Trainer.iss").read_bytes()


def test_cmd_wrappers_are_crlf_ascii():
    for f in (INSTALLER / "bin").glob("*.cmd"):
        raw = f.read_bytes()
        raw.decode("ascii")
        assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    vars_cmd = (INSTALLER / "bin" / "_aitawan-vars.cmd").read_text()
    assert "HF_HUB_OFFLINE=1" in vars_cmd and "runtime\\python.exe" in vars_cmd


def test_find_iscc_env_override_and_per_user_install(tmp_path, monkeypatch):
    iscc = tmp_path / "ISCC.exe"
    iscc.write_bytes(b"")
    monkeypatch.setenv("ISCC", str(iscc))
    assert bt.find_iscc() == str(iscc)
    monkeypatch.setenv("ISCC", str(tmp_path / "missing.exe"))
    with pytest.raises(bt.BuildError, match="does not exist"):
        bt.find_iscc()
    monkeypatch.delenv("ISCC")
    if os.environ.get("LOCALAPPDATA"):  # Windows: "install for me only" location is searched too
        assert os.path.join(os.environ["LOCALAPPDATA"], "Programs", "Inno Setup 6", "ISCC.exe") in bt.ISCC_CANDIDATES
