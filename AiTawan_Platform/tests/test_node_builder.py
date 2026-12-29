"""Node Builder: designs -> plugin folders that load and run; edit keeps user code; export as built-in."""

from __future__ import annotations

import ast
import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from AiTawan.core.node_registry import NodeRegistry
from AiTawan.core.plugin_loader import PluginLoader
from AiTawan.messages.schemas import NodeMessage, ParamSpec
from AiTawan.nodebuilder import (
    TEMPLATES,
    BuilderError,
    NodeDesign,
    create_plugin,
    export_builtin,
    load_design,
    set_plugin_enabled,
    suggest_node_type,
    suggest_param_name,
    suggest_plugin_id,
    update_plugin,
    validate_design,
)
from AiTawan.nodebuilder.codegen import BUILTIN_IMPORT_MARKER, BUILTIN_LIST_MARKER, render_builtin_module
from AiTawan.sdk.testing import make_image_message, run_node

SETTINGS = [
    ParamSpec(name="threshold", type="float", default="0.5", label="เกณฑ์ (Threshold)",
              min_value=0, max_value=1, step=0.01, description="ค่าขั้นต่ำ"),
    ParamSpec(name="mode", type="select", options=["Fast", "Accurate"], default="", label="Mode"),
    ParamSpec(name="enabled_flag", type="bool", default="on"),
    ParamSpec(name="count", type="int", default="3", min_value=1, max_value=10),
    ParamSpec(name="note", type="str", default='quote """ and \\ backslash'),
]


def design(kind: str = "image", name: str = "Edge Detect", **kw) -> NodeDesign:
    data = dict(
        template=kind, name=name, node_type=suggest_node_type(name), plugin_id=suggest_plugin_id(name),
        category="Image Processing", description="ทดสอบ", outputs=TEMPLATES[kind].outputs,
        params=[p.model_copy() for p in SETTINGS],
    )
    data.update(kw)
    return NodeDesign(**data)


def load(root: Path) -> tuple[NodeRegistry, PluginLoader]:
    registry = NodeRegistry()
    loader = PluginLoader(plugin_dir=root, registry=registry)
    loader.load_plugins()
    return registry, loader


def test_name_suggestions():
    assert suggest_node_type("Edge detect 2") == "EdgeDetect2Node"
    assert suggest_node_type("OK/NG Router Node") == "OKNGRouterNode"
    assert suggest_node_type("ตรวจรอย") == ""  # Thai only -> the user types the node type
    assert suggest_plugin_id("Edge detect 2") == "edge_detect_2"
    assert suggest_param_name("Min. score", {"min_score"}) == "min_score_2"
    assert suggest_param_name("msg", set()) == "msg_2"  # reserved by the generated code


def test_validation_messages():
    bad = design(node_type="1bad", plugin_id="Bad-Id", version="x", category=" ", outputs=0,
                 template="router",
                 params=[ParamSpec(name="class", type="int", default="a"),
                         ParamSpec(name="x", type="select", options=[]),
                         ParamSpec(name="x", type="float", default=5, min_value=0, max_value=1)])
    errors = "\n".join(validate_design(bad))
    for part in ("Node type", "Folder name", "Version", "Category", "Outputs: 2 to 8",
                 "Setting 1", "Setting 2", "Setting 3"):
        assert part in errors, part
    assert validate_design(design(), existing_node_types={"EdgeDetectNode"})
    assert validate_design(design(), existing_plugin_ids={"edge_detect"})
    assert validate_design(design()) == []


@pytest.mark.parametrize("kind", list(TEMPLATES))
def test_every_template_loads_and_runs(tmp_path, kind):
    folder = create_plugin(design(kind), tmp_path)
    assert {p.name for p in folder.iterdir()} >= {"plugin.json", "node_spec.py", "nodes.py", "icons", "README.md"}
    for py in ("node_spec.py", "nodes.py"):
        ast.parse((folder / py).read_text(encoding="utf-8"))

    registry, loader = load(tmp_path)
    status = loader.statuses["edge_detect"]
    assert status.state == "loaded", status.errors
    node = registry.create_node("EdgeDetectNode", "n1")
    assert node.spec.outputs == TEMPLATES[kind].outputs
    assert dataclasses.asdict(node.settings()) == {"threshold": 0.5, "mode": "Fast", "enabled_flag": True, "count": 3,
                               "note": 'quote """ and \\ backslash'}
    assert registry.resolve_icon("EdgeDetectNode").endswith("EdgeDetectNode.svg")

    out = run_node(node, make_image_message(np.zeros((4, 6, 3), np.uint8), {"ok": False}))
    # every template returns one entry per output (named outputs -> list)
    assert isinstance(out, list) and len(out) == TEMPLATES[kind].outputs
    if kind == "router":
        assert out[0] is None and isinstance(out[1], NodeMessage)  # "ok" False -> output 2 (NG)
    else:
        assert isinstance(out[0], NodeMessage) and out[0].payload["ok"] is False
    if kind == "image":
        assert out[0].payload["edge_detect"] == {"width": 6, "height": 4}


def test_image_template_reports_missing_image(tmp_path):
    create_plugin(design("image"), tmp_path)
    registry, _ = load(tmp_path)
    with pytest.raises(Exception, match="No image on the input"):
        run_node(registry.create_node("EdgeDetectNode", "n1"), NodeMessage())


def test_router_with_three_outputs(tmp_path):
    create_plugin(design("router", outputs=3), tmp_path)
    registry, _ = load(tmp_path)
    out = run_node(registry.create_node("EdgeDetectNode", "n1"), NodeMessage(payload={"ok": True}))
    assert len(out) == 3 and out[0] is not None and out[1] is None and out[2] is None


def test_create_never_overwrites_and_cleans_up(tmp_path):
    create_plugin(design(), tmp_path)
    with pytest.raises(BuilderError, match="already exists"):
        create_plugin(design(), tmp_path)
    with pytest.raises(BuilderError, match="Icon"):
        create_plugin(design(name="Other Box"), tmp_path, icon_source=str(tmp_path / "missing.png"))
    assert not (tmp_path / "other_box").exists()  # no half-written plugin


def test_custom_icon_is_copied(tmp_path):
    icon = tmp_path / "my.png"
    icon.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    folder = create_plugin(design(), tmp_path / "plugins", icon_source=str(icon))
    assert (folder / "icons" / "EdgeDetectNode.png").read_bytes() == icon.read_bytes()
    assert load_design(folder).icon == "EdgeDetectNode.png"


def test_edit_rewrites_spec_and_keeps_user_code(tmp_path):
    folder = create_plugin(design("data"), tmp_path)
    nodes_py = folder / "nodes.py"
    nodes_py.write_text(nodes_py.read_text(encoding="utf-8").replace(
        '{"keys_seen": sorted(msg.payload)}', '{"mine": s.count * 2}'), encoding="utf-8")
    set_plugin_enabled(folder, False)  # a hand change in plugin.json must survive the edit

    edited = load_design(folder)
    edited.name = "Edge Detect v2"
    edited.outputs = 2
    edited.params[3].default = 7
    edited.params.append(ParamSpec(name="extra", type="str", default="hi"))
    update_plugin(folder, edited)

    manifest = json.loads((folder / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "Edge Detect v2" and manifest["enabled"] is False
    assert '"mine"' in nodes_py.read_text(encoding="utf-8")

    set_plugin_enabled(folder, True)
    registry, loader = load(tmp_path)
    assert loader.statuses["edge_detect"].state == "loaded"
    node = registry.create_node("EdgeDetectNode", "n1")
    assert node.spec.name == "Edge Detect v2" and node.spec.outputs == 2
    assert node.settings().extra == "hi"
    out = run_node(node, NodeMessage())
    # nodes.py was written for 1 output: it names only "result"; the new output 2 gets nothing
    assert out[0].payload["edge_detect"] == {"mine": 14} and out[1] is None


def test_edit_refuses_identity_changes_and_hand_written_plugins(tmp_path):
    folder = create_plugin(design(), tmp_path)
    changed = load_design(folder)
    changed.node_type = "OtherNode"
    with pytest.raises(BuilderError, match="cannot change"):
        update_plugin(folder, changed)
    manifest = json.loads((folder / "plugin.json").read_text(encoding="utf-8"))
    del manifest["builder"]
    (folder / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert load_design(folder) is None
    with pytest.raises(BuilderError, match="not made with the Node Builder"):
        update_plugin(folder, design())


def test_disabled_plugin_is_not_loaded(tmp_path):
    folder = create_plugin(design(), tmp_path)
    set_plugin_enabled(folder, False)
    registry, loader = load(tmp_path)
    assert loader.statuses["edge_detect"].state == "disabled"
    assert registry.get_class("EdgeDetectNode") is None


def _fake_builtin_dir(tmp_path: Path) -> Path:
    pkg = tmp_path / "builtin_nodes"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from AiTawan.builtin_nodes.debug_node import DebugNode\n\n"
        f"{BUILTIN_IMPORT_MARKER}\n\nBUILTIN_NODES = [\n    DebugNode,\n{BUILTIN_LIST_MARKER}\n]\n",
        encoding="utf-8",
    )
    return pkg


@pytest.mark.parametrize("kind", list(TEMPLATES))
def test_export_as_builtin(tmp_path, kind):
    folder = create_plugin(design(kind), tmp_path / "plugins")
    pkg = _fake_builtin_dir(tmp_path)
    module = export_builtin(folder, pkg)

    text = module.read_text(encoding="utf-8")
    assert "from .node_spec" not in text and text.count("from __future__ import annotations") == 1
    init = (pkg / "__init__.py").read_text(encoding="utf-8")
    assert "from AiTawan.builtin_nodes.edge_detect import EdgeDetectNode" in init
    assert "    EdgeDetectNode,\n" + BUILTIN_LIST_MARKER in init
    assert (pkg / "EdgeDetectNode.svg").is_file()

    # The exported module works on its own (imported like a built-in module)
    import sys
    import types

    mod = types.ModuleType(f"exported_builtin_{kind}")
    sys.modules[mod.__name__] = mod  # like a real import (dataclasses need the module)
    try:
        exec(compile(text, str(module), "exec"), mod.__dict__)
    finally:
        sys.modules.pop(mod.__name__, None)
    node = mod.EdgeDetectNode("n1")
    out = run_node(node, make_image_message(np.zeros((2, 2, 3), np.uint8), {"ok": True}))
    assert out is not None

    with pytest.raises(BuilderError, match="already"):
        export_builtin(folder, pkg)


def test_export_refuses_without_markers_or_builder(tmp_path):
    folder = create_plugin(design(), tmp_path / "plugins")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("BUILTIN_NODES = []\n", encoding="utf-8")
    with pytest.raises(BuilderError, match="markers"):
        export_builtin(folder, pkg)
    shutil.copy(folder / "plugin.json", folder / "plugin.bak")
    data = json.loads((folder / "plugin.json").read_text(encoding="utf-8"))
    data.pop("builder")
    (folder / "plugin.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(BuilderError, match="Only boxes made"):
        export_builtin(folder, _fake_builtin_dir(tmp_path))


def test_render_builtin_needs_the_spec_import(tmp_path):
    folder = create_plugin(design(), tmp_path)
    (folder / "nodes.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(BuilderError, match="does not import"):
        render_builtin_module(folder, load_design(folder))


def test_real_builtin_package_has_the_export_markers():
    import AiTawan.builtin_nodes as pkg

    text = Path(pkg.__file__).read_text(encoding="utf-8")
    assert BUILTIN_IMPORT_MARKER in text and BUILTIN_LIST_MARKER in text
    assert len(pkg.BUILTIN_NODES) == len(set(pkg.BUILTIN_NODES))


# ---------------------------------------------------------------------------
# Reload plugins without restarting (Engine side)
# ---------------------------------------------------------------------------


def test_loader_reload_sees_new_changed_disabled_and_deleted(tmp_path):
    registry = NodeRegistry()
    loader = PluginLoader(plugin_dir=tmp_path, registry=registry)
    first = create_plugin(design("data", name="First Box"), tmp_path)
    loader.load_plugins()
    assert registry.get_class("FirstBoxNode") is not None

    create_plugin(design("router", name="Second Box"), tmp_path)  # new
    edited = load_design(first)
    edited.name = "First Box v2"
    update_plugin(first, edited)  # changed
    summary = loader.reload()
    assert summary["loaded"] == 2 and "FirstBoxNode" in summary["removed_node_types"]
    assert registry.get_spec("FirstBoxNode").name == "First Box v2"
    assert registry.get_class("SecondBoxNode") is not None

    set_plugin_enabled(first, False)  # disabled
    shutil.rmtree(tmp_path / "second_box")  # deleted
    summary = loader.reload()
    assert summary == {**summary, "loaded": 0, "disabled": 1}
    assert registry.get_class("FirstBoxNode") is None and registry.get_class("SecondBoxNode") is None
    assert set(registry.plugin_statuses) == {"first_box"}
    assert registry.get_class("DebugNode") is not None  # built-ins untouched


async def test_reload_command_refuses_while_flow_is_on(tmp_path):
    from AiTawan.core.engine import EngineScheduler
    from AiTawan.core.zmq_server import ZmqServer

    engine = EngineScheduler()
    server = ZmqServer(engine=engine)
    assert (await server._dispatch_command({"command": "ReloadPlugins"}))["status"] == "error"

    registry = NodeRegistry()
    server.plugin_loader = PluginLoader(plugin_dir=tmp_path, registry=registry)
    create_plugin(design("blank"), tmp_path)
    engine.add_node(registry.create_node("DebugNode", "d1"))
    await engine.start()
    try:
        resp = await server._dispatch_command({"command": "ReloadPlugins"})
        assert resp["status"] == "error" and "Off" in resp["error"]
    finally:
        await engine.stop()
    resp = await server._dispatch_command({"command": "ReloadPlugins"})
    assert resp["status"] == "ok" and resp["loaded"] == 1
    assert engine.nodes == {}  # the deployed flow is dropped; the UI deploys again
    assert registry.get_class("EdgeDetectNode") is not None


# ---------------------------------------------------------------------------
# Named ports, settings as variables, code typed in the Code tab
# ---------------------------------------------------------------------------


def test_image_box_with_original_and_result_outputs(tmp_path):
    from AiTawan.nodebuilder import PortDesign

    d = design("image", outputs=2, output_ports=[
        PortDesign(key="original", label="Original", description="ภาพต้นฉบับ", content="original"),
        PortDesign(key="result", label="Result", description="ภาพที่ปรับแล้ว"),
    ])
    create_plugin(d, tmp_path)
    registry, _ = load(tmp_path)
    node = registry.create_node("EdgeDetectNode", "n1")
    spec = node.spec
    assert [p["label"] for p in spec.outputs_info] == ["Original", "Result"]
    assert spec.outputs_info[0]["description"] == "ภาพต้นฉบับ" and spec.inputs_info[0]["key"] == "input"

    msg = make_image_message(np.full((4, 6, 3), 7, np.uint8))
    original_block = msg.img
    out = run_node(node, msg)
    assert out[0].img == original_block  # output 1: the image as it arrived
    assert out[1].img != original_block and "edge_detect" in out[1].payload  # output 2: processed


def test_port_names_are_checked():
    from AiTawan.nodebuilder import PortDesign

    bad = design("router", output_ports=[PortDesign(key="class"), PortDesign(key="class")])
    errors = "\n".join(validate_design(bad))
    assert "Output 1" in errors and "Output 2" in errors
    dup = design("router", output_ports=[PortDesign(key="ok"), PortDesign(key="ok")])
    assert "used twice" in "\n".join(validate_design(dup))
    # missing ports are filled with defaults (router: ok / ng, extra outputs: out_3 ...)
    assert [p.key for p in design("router", outputs=3).fitted_outputs()] == ["ok", "ng", "out_3"]
    assert [p.key for p in design("image").fitted_inputs()] == ["input"]


def test_pack_outputs_rejects_unknown_names(tmp_path):
    folder = create_plugin(design("router"), tmp_path)
    nodes_py = folder / "nodes.py"
    text = nodes_py.read_text(encoding="utf-8")
    nodes_py.write_text(text.replace("return 'ok' if msg.payload", "return 'okay' if msg.payload"),
                        encoding="utf-8")
    registry, _ = load(tmp_path)
    with pytest.raises(Exception, match="okay"):
        run_node(registry.create_node("EdgeDetectNode", "n1"), NodeMessage(payload={"ok": True}))


def test_settings_variables_are_typed(tmp_path):
    folder = create_plugin(design("data"), tmp_path)
    registry, _ = load(tmp_path)
    node = registry.create_node("EdgeDetectNode", "n1", params={"count": "8", "threshold": 1})
    s = node.settings()
    assert s.count == 8 and isinstance(s.count, int)
    assert s.threshold == 1.0 and isinstance(s.threshold, float)
    assert s.enabled_flag is True and s.mode == "Fast"
    assert "s.threshold" in (folder / "nodes.py").read_text(encoding="utf-8")  # listed for the user


def test_code_typed_in_the_code_tab(tmp_path):
    from AiTawan.nodebuilder import check_user_code
    from AiTawan.nodebuilder.codegen import render_nodes_module
    from AiTawan.nodebuilder.design import normalized

    assert check_user_code("x = 1\n") is None
    assert "line 2" in check_user_code("x = 1\ndef f(:\n")

    with pytest.raises(BuilderError, match="Code: nodes.py line"):
        create_plugin(design("data"), tmp_path, nodes_text="def broken(:\n")
    assert not (tmp_path / "edge_detect").exists()

    code = render_nodes_module(normalized(design("data"))).replace(
        '{"keys_seen": sorted(msg.payload)}', '{"typed": True}')
    folder = create_plugin(design("data"), tmp_path, nodes_text=code)
    assert '"typed"' in (folder / "nodes.py").read_text(encoding="utf-8")

    # Edit: new code replaces nodes.py (old one kept as nodes.py.bak) ...
    loaded_at = (folder / "nodes.py").stat().st_mtime_ns
    update_plugin(folder, load_design(folder), nodes_text=code.replace('"typed"', '"v2"'),
                  nodes_mtime_ns=loaded_at)
    assert '"v2"' in (folder / "nodes.py").read_text(encoding="utf-8")
    assert '"typed"' in (folder / "nodes.py.bak").read_text(encoding="utf-8")
    # ... unless nodes.py was changed in another program meanwhile (nothing is written)
    with pytest.raises(BuilderError, match="another program"):
        update_plugin(folder, load_design(folder), nodes_text=code, nodes_mtime_ns=loaded_at - 1)
    assert '"v2"' in (folder / "nodes.py").read_text(encoding="utf-8")
    with pytest.raises(BuilderError, match="Code:"):
        update_plugin(folder, load_design(folder), nodes_text="if True\n")


def test_builtin_export_problem_explains_itself(monkeypatch, tmp_path):
    import AiTawan
    from AiTawan.nodebuilder import builtin_export_problem

    assert builtin_export_problem() is None  # running from this source checkout
    fake = tmp_path / "AiTawan"
    (fake / "builtin_nodes").mkdir(parents=True)
    monkeypatch.setattr(AiTawan, "__file__", str(fake / "__init__.py"))
    assert "source code" in builtin_export_problem()  # installed program: no .py files
    (fake / "builtin_nodes" / "__init__.py").write_text("BUILTIN_NODES = []\n", encoding="utf-8")
    assert "markers" in builtin_export_problem()  # an older copy of the package


def test_builtin_module_can_be_imported_first():
    """Regression: importing a built-in module first must not break the registry (circular import)."""
    import os
    import subprocess
    import sys

    code = ("from AiTawan.builtin_nodes.ai_models import ClassificationModelNode\n"
            "from AiTawan.core.node_registry import global_node_registry as r\n"
            "assert r.get_class('ClassificationModelNode') is ClassificationModelNode\n"
            "assert r.get_class('DebugNode') is not None\n")
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("first", ["import AiTawan.sdk", "from AiTawan.sdk import BaseNode, images",
                                   "import AiTawan.sdk.testing", "import AiTawan.core"])
def test_every_builtin_loads_whatever_is_imported_first(first):
    """Regression (--self-test): importing AiTawan.sdk first made the exported built-in 'Gray' fail with a
    circular import ("cannot import name 'NodeMessage' from partially initialized module 'AiTawan.sdk')."""
    import os
    import subprocess
    import sys

    code = (f"{first}\n"
            "from AiTawan.core.node_registry import global_node_registry as r\n"
            "import AiTawan.builtin_nodes as b\n"
            "missing = [c.__name__ for c in b.BUILTIN_NODES if not r.is_registered(c.define_spec().node_type)]\n"
            "assert not missing, missing\n")
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert "could not be imported" not in result.stderr, result.stderr


def test_builtin_imports_rewrites_sdk_names():
    from AiTawan.nodebuilder.codegen import BuilderError, builtin_imports

    text = ("from AiTawan.sdk import BaseNode, NodeMessage, NodeSpec, NodeUserError, ParamSpec, images\n"
            "def f():\n"
            "    from AiTawan.sdk import (NodeSpec as S,\n"
            "                            images)\n"
            "    return S, images\n")
    out = builtin_imports(text)
    assert "from AiTawan.core.base_node import BaseNode, NodeUserError" in out
    assert "from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec" in out
    assert "from AiTawan.sdk import images" in out
    assert "    from AiTawan.messages.schemas import NodeSpec as S\n    from AiTawan.sdk import images\n" in out
    assert "import NodeMessage" not in out.replace("schemas import NodeMessage", "")
    compile(out, "x.py", "exec")
    with pytest.raises(BuilderError):
        builtin_imports("from AiTawan.sdk import testing\n")


def test_real_builtins_do_not_import_names_from_the_sdk_package():
    """Built-in modules may use 'from AiTawan.sdk import images' only (see builtin_imports)."""
    import AiTawan.builtin_nodes as pkg

    for path in Path(pkg.__file__).resolve().parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module == "AiTawan.sdk":
                assert [a.name for a in node.names] == ["images"], f"{path.name}: line {node.lineno}"
