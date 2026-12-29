"""AiTawan plugin standard (docs/PLUGIN_STANDARD.md): the manual template and every Node Builder template follow it.

"Follow it" = loads with the platform loader, runs, passes release_problems() (compilable), and its own tests pass.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import AiTawan
from AiTawan.core.plugin_loader import release_problems
from AiTawan.messages.schemas import ParamSpec
from AiTawan.nodebuilder import TEMPLATES, NodeDesign, create_plugin, suggest_node_type, suggest_plugin_id
from AiTawan.sdk import images
from AiTawan.sdk.testing import load_plugin, make_image_message, run_node

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = REPO / "examples" / "plugin_template" / "my_box"
PLATFORM_SRC = Path(AiTawan.__file__).resolve().parents[1]


def run_pytest(path: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(PLATFORM_SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path)],
                          cwd=str(path), env=env, capture_output=True, text=True, timeout=300)


def test_template_files():
    names = {p.relative_to(TEMPLATE).as_posix() for p in TEMPLATE.rglob("*") if p.is_file()
             and "__pycache__" not in p.parts}
    assert names == {"plugin.json", "nodes.py", "processing.py", "icons/MyBoxNode.svg", "tests/test_my_box.py",
                     "README.md"}


def test_template_loads_runs_and_is_compilable(tmp_path):
    folder = shutil.copytree(TEMPLATE, tmp_path / "my_box", ignore=shutil.ignore_patterns("__pycache__"))
    assert release_problems(folder) == []
    node = load_plugin(folder)["MyBoxNode"]("t1")
    try:
        out = run_node(node, make_image_message(np.full((3, 4, 3), 220, np.uint8)))
        assert images.read(out.img).shape == (3, 4) and out.payload["my_box"]["white_ratio"] == 1.0
    finally:
        node.dispose()


def test_template_own_tests_pass(tmp_path):
    folder = shutil.copytree(TEMPLATE, tmp_path / "my_box", ignore=shutil.ignore_patterns("__pycache__"))
    result = run_pytest(folder / "tests")
    assert result.returncode == 0, result.stdout + result.stderr


def test_node_builder_boxes_follow_the_standard(tmp_path):
    for i, kind in enumerate(TEMPLATES):
        name = f"Standard Box {i + 1}"
        design = NodeDesign(template=kind, name=name, node_type=suggest_node_type(name),
                            plugin_id=suggest_plugin_id(name), category="Test", outputs=TEMPLATES[kind].outputs,
                            params=[ParamSpec(name="level", type="int", default=3, min_value=0, max_value=9)])
        folder = create_plugin(design, tmp_path)
        assert (folder / "tests" / f"test_{design.plugin_id}.py").is_file()
        assert release_problems(folder) == [], kind
        assert "Release without source code" in (folder / "README.md").read_text(encoding="utf-8")
    result = run_pytest(tmp_path)                       # every generated smoke test
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"{len(TEMPLATES)} passed" in result.stdout


def test_release_problems_finds_what_breaks_compiled_plugins(tmp_path):
    folder = tmp_path / "bad_box"
    (folder / "tests").mkdir(parents=True)
    (folder / "lib" / "third").mkdir(parents=True)
    (folder / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    (folder / "nodes.py").write_text(
        "import inspect\n"
        "from AiTawan.core.base_node import BaseNode\n"
        "HELP = __doc__\n"
        "SRC = inspect.getsource(BaseNode)\n", encoding="utf-8")
    (folder / "my-helper.py").write_text("", encoding="utf-8")
    (folder / "tests" / "test_x.py").write_text("from AiTawan.core import engine\n", encoding="utf-8")   # not shipped
    (folder / "lib" / "third" / "mod.py").write_text("x = __doc__\n", encoding="utf-8")                # not ours
    text = "\n".join(release_problems(folder))
    for part in ("__init__.py: must be empty", "nodes.py:2: imports 'AiTawan.core.base_node'", "nodes.py:3: uses __doc__",
                 "nodes.py:4: inspect.getsource", "my-helper.py: file / folder names"):
        assert part in text, part
    assert "tests" not in text and "lib" not in text


@pytest.mark.parametrize("bad", ["", "{not json"])
def test_load_plugin_reports_why(tmp_path, bad):
    folder = tmp_path / "broken"
    folder.mkdir()
    (folder / "plugin.json").write_text(bad, encoding="utf-8")
    with pytest.raises(RuntimeError, match="did not load"):
        load_plugin(folder)


def test_test_images_of_parent_and_child_process_do_not_clash():
    """Regression: the parent keeps its make_image_message block while a child (plugin tests) makes its own."""
    held = make_image_message(np.zeros((3, 4, 3), np.uint8))
    code = ("import numpy as np; from AiTawan.sdk.testing import make_image_message; from AiTawan.sdk import images; "
            "m = make_image_message(np.ones((5, 7, 3), np.uint8)); print(images.read(m.img).shape)")
    env = dict(os.environ, PYTHONPATH=str(PLATFORM_SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and "(5, 7, 3)" in result.stdout, result.stdout + result.stderr
    assert images.read(held.img).shape == (3, 4, 3)
