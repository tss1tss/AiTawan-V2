import json

import pytest

from aitawan_setup import doctor
from aitawan_setup.cli import main
from aitawan_setup.manifest import build_manifest, read_manifest, verify_manifest, write_manifest
from aitawan_setup.models import build_pack_tree, load_catalog, verify_catalog


@pytest.fixture
def runtime(tmp_path):
    root = tmp_path / "runtime"
    (root / "Lib" / "site-packages" / "pkg").mkdir(parents=True)
    (root / "python.exe").write_bytes(b"MZ fake")
    (root / "Lib" / "site-packages" / "pkg" / "__init__.py").write_text("x = 1\n")
    (root / "Lib" / "site-packages" / "pkg" / "__pycache__").mkdir()
    (root / "Lib" / "site-packages" / "pkg" / "__pycache__" / "a.pyc").write_bytes(b"cache")
    manifest = build_manifest(root, {"runtime_id": "py312-test-r1", "torch": "9.9", "cuda": "12.6"},
                              exclude={"runtime-manifest.json"})
    write_manifest(root / "runtime-manifest.json", manifest)
    return root


def test_manifest_roundtrip_and_verify(runtime):
    m = read_manifest(runtime / "runtime-manifest.json")
    assert m["file_count"] == 2                       # caches ignored, manifest excluded
    assert verify_manifest(runtime, m).ok
    (runtime / "python.exe").write_bytes(b"MZ fakE")  # same size, different content
    res = verify_manifest(runtime, m, deep=False)
    assert res.ok                                     # quick mode cannot see it
    res = verify_manifest(runtime, m, deep=True)
    assert res.hash_mismatch == ["python.exe"]
    (runtime / "Lib" / "site-packages" / "pkg" / "__init__.py").unlink()
    res = verify_manifest(runtime, m)
    assert res.missing == ["Lib/site-packages/pkg/__init__.py"] and not res.ok
    assert "missing" in res.summary()


def test_manifest_rejects_other_json(tmp_path):
    (tmp_path / "x.json").write_text('{"schema": "other"}')
    with pytest.raises(ValueError):
        read_manifest(tmp_path / "x.json")


@pytest.fixture
def pack_source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "w.pth").write_bytes(b"weights" * 100)
    (src / "LICENSE-dinov2.txt").write_text("Apache License 2.0 ...")
    spec = {"pack": "dinov2-small-base", "version": "1", "entries": [
        {"id": "dinov2-vits14", "task": "backbone", "source": "w.pth",
         "file": "pretrained/dinov2/dinov2_vits14.pth", "license": "Apache-2.0",
         "license_source": "LICENSE-dinov2.txt", "license_file": "LICENSES/dinov2.txt"}]}
    return src, spec


def test_model_pack_build_and_catalog(tmp_path, pack_source):
    src, spec = pack_source
    staging = tmp_path / "models"
    frag = build_pack_tree(spec, src, staging)
    assert frag["entries"][0]["size"] == 700
    cat = load_catalog(staging)
    assert list(cat.entries) == ["dinov2-vits14"]
    assert cat.path_of("dinov2-vits14").read_bytes() == b"weights" * 100
    assert verify_catalog(cat, deep=True) == []
    cat.path_of("dinov2-vits14").write_bytes(b"x" * 700)
    assert any("SHA256" in p for p in verify_catalog(load_catalog(staging), deep=True))
    (staging / "LICENSES" / "dinov2.txt").unlink()
    assert any("license" in p for p in verify_catalog(load_catalog(staging)))


def test_model_pack_requires_license_and_safe_paths(tmp_path, pack_source):
    src, spec = pack_source
    bad = json.loads(json.dumps(spec))
    bad["entries"][0]["license_source"] = "missing.txt"
    with pytest.raises(FileNotFoundError, match="license"):
        build_pack_tree(bad, src, tmp_path / "s")
    bad = json.loads(json.dumps(spec))
    bad["entries"][0]["file"] = "../evil.pth"
    with pytest.raises(ValueError, match="unsafe"):
        build_pack_tree(bad, src, tmp_path / "s")
    bad = json.loads(json.dumps(spec))
    del bad["entries"][0]["license"]
    with pytest.raises(ValueError, match="license"):
        build_pack_tree(bad, src, tmp_path / "s")


def test_catalog_duplicate_ids_and_bad_fragments(tmp_path, pack_source):
    src, spec = pack_source
    staging = tmp_path / "models"
    build_pack_tree(spec, src, staging)
    frag = json.loads((staging / "catalog.d" / "dinov2-small-base.json").read_text())
    frag["pack"] = "other"
    (staging / "catalog.d" / "other.json").write_text(json.dumps(frag))
    (staging / "catalog.d" / "broken.json").write_text("{")
    cat = load_catalog(staging)
    assert len(cat.entries) == 1
    assert any("also in pack" in p for p in cat.problems)
    assert any("unreadable" in p for p in cat.problems)


@pytest.mark.parametrize("smi,cuda,status", [
    (None, "12.6", "fail"),
    ({"name": "RTX 3060 Ti", "driver": "560.94", "memory_mb": 8192}, "12.6", "ok"),
    ({"name": "RTX 3060 Ti", "driver": "516.01", "memory_mb": 8192}, "12.6", "fail"),
    ({"name": "RTX 3060 Ti", "driver": "560.94", "memory_mb": 8192}, "13.0", "fail"),
    ({"name": "RTX 3060 Ti", "driver": "581.15", "memory_mb": 8192}, "13.0", "ok"),
])
def test_driver_check(smi, cuda, status):
    c = doctor.check_driver(smi, cuda)
    assert c.status == status
    if status == "fail":
        assert c.fix


def test_doctor_without_gpu(runtime, tmp_path, pack_source, capsys):
    src, spec = pack_source
    models = tmp_path / "models"
    build_pack_tree(spec, src, models)
    checks, info = doctor.run_doctor(runtime, models, gpu=False)
    by_key = {c.key: c for c in checks}
    assert by_key["runtime"].status == "ok"
    assert by_key["models"].status == "ok"
    assert info["runtime_id"] == "py312-test-r1"
    text = doctor.format_checks(checks, info)
    assert "Result:" in text
    code = main(["doctor", "--runtime", str(runtime), "--models", str(models), "--no-gpu",
                 "--json", str(tmp_path / "d.json")])
    assert json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))["checks"]
    assert code in (0, 1)   # os check is only a warning off Windows


def test_doctor_reports_missing_models_and_damaged_runtime(runtime, tmp_path):
    (runtime / "python.exe").unlink()
    checks, _ = doctor.run_doctor(runtime, tmp_path / "nomodels", gpu=False)
    by_key = {c.key: c for c in checks}
    assert by_key["runtime"].status == "fail" and by_key["runtime"].fix
    assert by_key["models"].status == "fail"


def test_post_install_exit_codes(runtime, tmp_path, pack_source):
    src, spec = pack_source
    build_pack_tree(spec, src, tmp_path / "models")
    report = tmp_path / "report"
    (runtime / "python.exe").write_bytes(b"MZ fakE")   # damaged
    assert main(["post-install", "--runtime", str(runtime), "--models", str(tmp_path / "models"),
                 "--report-dir", str(report)]) == 2
    assert "modified" in (report / "install-report.txt").read_text(encoding="utf-8")


def test_models_cli(tmp_path, pack_source, capsys):
    src, spec = pack_source
    build_pack_tree(spec, src, tmp_path / "models")
    assert main(["models", "list", "--models", str(tmp_path / "models")]) == 0
    assert "dinov2-vits14" in capsys.readouterr().out
    assert main(["models", "verify", "--models", str(tmp_path / "models")]) == 0
