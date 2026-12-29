"""build_plugin.py: what goes into a compiled plugin, and the checks around it.

The real Nuitka build takes minutes; it runs only with AITAWAN_TEST_NUITKA=1 (needs nuitka + a C compiler):
    set AITAWAN_TEST_NUITKA=1 && python -m pytest -q tests\\test_build_plugin.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_plugin", HERE / "build_plugin.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)

RUNNING = f"{sys.version_info.major}.{sys.version_info.minor}"


def make_plugin(root: Path, pid: str = "demo_box") -> Path:
    folder = root / pid
    (folder / "icons").mkdir(parents=True)
    (folder / "lib" / "vendored").mkdir(parents=True)
    (folder / "tests").mkdir()
    (folder / "__pycache__").mkdir()
    (folder / "plugin.json").write_text(json.dumps({
        "id": pid, "name": "Demo", "version": "1.0.0", "sdk_version": ">=1.0,<2.0", "entry": "nodes",
        "nodes": ["DemoBoxNode"]}), encoding="utf-8")
    (folder / "nodes.py").write_text(
        "from AiTawan.sdk import BaseNode, NodeSpec\n"
        "from .helper import VALUE\n"
        "class DemoBoxNode(BaseNode):\n"
        "    @classmethod\n"
        "    def define_spec(cls):\n"
        "        return NodeSpec(node_type='DemoBoxNode', name='Demo', inputs=1, outputs=1)\n"
        "    async def process(self, msg):\n"
        "        msg.payload['v'] = VALUE\n"
        "        return msg\n", encoding="utf-8")
    (folder / "helper.py").write_text("VALUE = 42\n", encoding="utf-8")
    (folder / "icons" / "DemoBoxNode.svg").write_text("<svg/>", encoding="utf-8")
    (folder / "lib" / "vendored" / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    (folder / "tests" / "test_x.py").write_text("", encoding="utf-8")
    (folder / "__pycache__" / "nodes.cpython-312.pyc").write_bytes(b"x")
    (folder / "README.md").write_text("readme", encoding="utf-8")
    return folder


def test_modules_and_data_selection(tmp_path):
    src = make_plugin(tmp_path / "src")
    assert [p.as_posix() for p in bp._modules(src)] == ["helper.py", "nodes.py"]      # not lib/, tests/
    out = tmp_path / "out"
    bp._copy_data(src, out)
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == ["README.md", "icons/DemoBoxNode.svg", "lib/vendored/__init__.py", "plugin.json"]


def test_refuses_wrong_python_and_bad_plugins(tmp_path):
    src = make_plugin(tmp_path / "src")
    with pytest.raises(bp.BuildError, match="only loads in the version"):
        bp.build(src, tmp_path / "out", python="2.7")
    bad = make_plugin(tmp_path / "src2", "other")
    (bad / "__init__.py").write_text("print('code')\n", encoding="utf-8")
    with pytest.raises(bp.BuildError, match="__init__.py: must be empty"):
        bp.build(bad, tmp_path / "out", python=RUNNING)
    renamed = tmp_path / "src3" / "wrong_name"
    make_plugin(tmp_path / "src3", "demo_box").rename(renamed)
    with pytest.raises(bp.BuildError, match="must equal the folder name"):
        bp.build(renamed, tmp_path / "out", python=RUNNING)


def test_check_only_mode(tmp_path):
    src = make_plugin(tmp_path / "src")
    assert bp.check(src)["id"] == "demo_box"                       # follows the standard
    (src / "nodes.py").write_text("from AiTawan.core.engine import EngineScheduler\n", encoding="utf-8")
    with pytest.raises(bp.BuildError, match="(?s)does not follow the standard.*AiTawan.core.engine"):
        bp.check(src)


def test_verify_refuses_left_source(tmp_path):
    out = tmp_path / "demo_box"
    out.mkdir()
    (out / "nodes.py").write_text("", encoding="utf-8")
    with pytest.raises(bp.BuildError, match="source files left"):
        bp.verify(out, {"id": "demo_box", "nodes": []})


@pytest.mark.skipif(os.environ.get("AITAWAN_TEST_NUITKA") != "1", reason="real Nuitka build: set AITAWAN_TEST_NUITKA=1")
def test_real_nuitka_build(tmp_path):
    src = make_plugin(tmp_path / "src")
    out = bp.build(src, tmp_path / "out", python=RUNNING)          # includes the loader check in a subprocess
    assert not list(out.glob("*.py")) and len(list(out.glob("*.pyd")) + list(out.glob("*.so"))) == 2
