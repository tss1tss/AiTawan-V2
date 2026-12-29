"""Plugin Architecture Phase 1: SDK, plugin.json manifest, validating loader,
the example "RGB to Grayscale" plugin, and the no-self-loop wiring rule."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from AiTawan.core.engine import EngineScheduler
from AiTawan.core.node_registry import NodeRegistry
from AiTawan.core.plugin_loader import PluginLoader
from AiTawan.messages.plugin_manifest import PluginManifest, version_satisfies
from AiTawan.messages.schemas import NodeMessage
from AiTawan.sdk import SDK_VERSION, BaseNode, NodeUserError, images

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PLUGIN = REPO_ROOT / "examples" / "plugins" / "rgb_to_grayscale"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

NODE_TEMPLATE = '''
from AiTawan.sdk import BaseNode, NodeMessage, NodeSpec

class {cls}(BaseNode):
    @classmethod
    def define_spec(cls):
        return NodeSpec(node_type="{node_type}", name="{node_type}", inputs=1, outputs=1)

    async def process(self, msg: NodeMessage):
        msg.payload["{node_type}"] = True
        return msg
'''


def make_plugin(root: Path, pid: str, nodes=("DemoNode",), manifest_extra=None,
                code: str | None = None, entry: str = "nodes") -> Path:
    folder = root / pid
    folder.mkdir(parents=True)
    manifest = {
        "id": pid,
        "name": pid.replace("_", " ").title(),
        "version": "1.0.0",
        "sdk_version": ">=1.0,<2.0",
        "entry": entry,
        "nodes": list(nodes),
    }
    manifest.update(manifest_extra or {})
    (folder / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    if code is None:
        code = "\n".join(NODE_TEMPLATE.format(cls=n, node_type=n) for n in nodes)
    (folder / f"{entry}.py").write_text(code, encoding="utf-8")
    return folder


def load(root: Path):
    registry = NodeRegistry()
    loader = PluginLoader(plugin_dir=root, registry=registry)
    loader.load_plugins()
    return registry, loader


def bgr(h=4, w=6, b=0, g=0, r=0):
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = (b, g, r)
    return frame


# ---------------------------------------------------------------------------
# Manifest / versions
# ---------------------------------------------------------------------------


def test_version_specifiers():
    assert version_satisfies("1.0.0", ">=1.0,<2.0")
    assert not version_satisfies("2.0.0", ">=1.0,<2.0")
    assert version_satisfies("3.12.4", ">=3.11")
    assert version_satisfies("1.4.2", "~=1.4")
    assert not version_satisfies("2.0", "~=1.4")
    assert version_satisfies("5.0", "")
    with pytest.raises(ValueError):
        version_satisfies("1.0", "=>1.0")


def test_manifest_validation_messages():
    ok = PluginManifest(id="my_plugin", name="X", version="1.0.0",
                        sdk_version=">=1.0,<2.0", nodes=["MyNode"])
    assert ok.entry == "nodes" and ok.isolation == "in_process" and ok.enabled
    for bad in (
        {"id": "Bad-Id"},
        {"nodes": []},
        {"nodes": ["Bad Node"]},
        {"sdk_version": "=>1"},
        {"entry": "../evil"},
        {"unknown_field": 1},
    ):
        data = dict(id="my_plugin", name="X", version="1.0.0",
                    sdk_version=">=1.0,<2.0", nodes=["MyNode"])
        data.update(bad)
        with pytest.raises((ValueError, TypeError)):  # pydantic ValidationError is a ValueError
            PluginManifest(**data)


# ---------------------------------------------------------------------------
# Example plugin: RGB to Grayscale
# ---------------------------------------------------------------------------


@pytest.fixture
def example_root(tmp_path):
    shutil.copytree(EXAMPLE_PLUGIN, tmp_path / "rgb_to_grayscale")
    return tmp_path


def test_example_plugin_structure():
    assert (EXAMPLE_PLUGIN / "plugin.json").is_file()
    assert (EXAMPLE_PLUGIN / "nodes.py").is_file()
    assert (EXAMPLE_PLUGIN / "icons" / "RgbToGrayscaleNode.svg").is_file()
    manifest = PluginManifest(**json.loads((EXAMPLE_PLUGIN / "plugin.json").read_text("utf-8")))
    assert manifest.id == EXAMPLE_PLUGIN.name
    assert version_satisfies(SDK_VERSION, manifest.sdk_version)


def test_example_plugin_loads_with_icon_and_category(example_root):
    registry, loader = load(example_root)
    status = loader.statuses["rgb_to_grayscale"]
    assert status.state == "loaded", status.errors
    assert status.nodes == ["RgbToGrayscaleNode"]
    assert status.warnings == []  # uses AiTawan.sdk only

    described = {d["node_type"]: d for d in registry.describe_all()}
    info = described["RgbToGrayscaleNode"]
    assert info["origin"] == "plugin"
    assert info["plugin_id"] == "rgb_to_grayscale"
    assert info["plugin_version"] == "1.0.0"
    assert info["category"] == "Image Processing"
    assert info["icon"].endswith("RgbToGrayscaleNode.svg")


@pytest.mark.parametrize(
    "color,expected",
    [((255, 0, 0), 29), ((0, 255, 0), 150), ((0, 0, 255), 76), ((255, 255, 255), 255)],
)
def test_grayscale_bt601_values(example_root, color, expected):
    registry, _ = load(example_root)
    node = registry.create_node("RgbToGrayscaleNode", "gray1")
    try:
        msg = NodeMessage(img=images.write(bgr(b=color[0], g=color[1], r=color[2]),
                                           name=images.block_name_for("test_in", str(color))))
        out = asyncio.run(node.process_wrapper(msg))
        gray = images.read(out.img)
        assert gray.shape == (4, 6) and gray.dtype == np.uint8
        assert int(gray[0, 0]) == expected
        assert out.payload["grayscale"]["channels"] == 1
        assert "timestamp" in out.payload
    finally:
        node.dispose()


def test_grayscale_options_and_shapes(example_root):
    registry, _ = load(example_root)
    node = registry.create_node(
        "RgbToGrayscaleNode", "gray2",
        params={"keep_3_channels": True, "channel_order": "RGB", "method": "Average"},
    )
    try:
        rgb_frame = np.zeros((2, 3, 4), dtype=np.uint8)  # RGBA
        rgb_frame[:, :] = (90, 60, 30, 255)
        msg = NodeMessage(img=images.write(rgb_frame, name=images.block_name_for("t", "rgba")))
        out = asyncio.run(node.process(msg))
        gray = images.read(out.img)
        assert gray.shape == (2, 3, 3)
        assert int(gray[0, 0, 0]) == 60 and np.all(gray[..., 0] == gray[..., 2])
    finally:
        node.dispose()


def test_grayscale_without_image_is_user_error(example_root):
    registry, _ = load(example_root)
    node = registry.create_node("RgbToGrayscaleNode", "gray3")
    with pytest.raises(NodeUserError, match="No image"):
        asyncio.run(node.process(NodeMessage()))


def test_grayscale_reuses_one_shm_block_and_frees_it(example_root):
    from AiTawan.core.shm_manager import SharedMemoryError, SharedMemoryManager

    registry, _ = load(example_root)
    node = registry.create_node("RgbToGrayscaleNode", "gray4")
    names = set()
    for i in range(5):
        msg = NodeMessage(img=images.write(bgr(r=i * 40), name=images.block_name_for("s", "in")))
        names.add(asyncio.run(node.process(msg)).img)
    assert len(names) == 1  # streaming never allocates new blocks
    block = names.pop()
    node.dispose()
    with pytest.raises((SharedMemoryError, FileNotFoundError)):
        SharedMemoryManager.read(block)


@pytest.mark.asyncio
async def test_example_plugin_in_engine_pipeline(example_root):
    from AiTawan.builtin_nodes.debug_node import DebugNode
    from AiTawan.builtin_nodes.trigger import TriggerNode

    registry, _ = load(example_root)
    engine = EngineScheduler()
    trig, gray, dbg = TriggerNode("t"), registry.create_node("RgbToGrayscaleNode", "g"), DebugNode("d")
    for n in (trig, gray, dbg):
        engine.add_node(n)
    engine.add_edge("t", "g")
    engine.add_edge("g", "d")
    engine.activate()
    try:
        img = images.write(bgr(r=255), name=images.block_name_for("pipe", "in"))
        engine.trigger_node("t", NodeMessage(img=img))
        for _ in range(100):
            if dbg.last_img:
                break
            await asyncio.sleep(0.01)
        assert dbg.last_img and dbg.last_img != img
        assert int(images.read(dbg.last_img)[0, 0]) == 76
    finally:
        await engine.stop()
        engine.clear()


# ---------------------------------------------------------------------------
# Validation failures (never crash, never half-load)
# ---------------------------------------------------------------------------


def test_bad_json_manifest(tmp_path):
    folder = make_plugin(tmp_path, "broken_json")
    (folder / "plugin.json").write_text("{ not json", encoding="utf-8")
    registry, loader = load(tmp_path)
    st = loader.statuses["broken_json"]
    assert st.state == "failed" and "invalid JSON" in st.errors[0]


def test_id_must_match_folder(tmp_path):
    make_plugin(tmp_path, "folder_name", manifest_extra={"id": "other_name"})
    _, loader = load(tmp_path)
    assert "must equal the folder name" in loader.statuses["folder_name"].errors[0]


def test_declared_nodes_must_match_code(tmp_path):
    make_plugin(tmp_path, "mismatch", nodes=("RealNode",),
                manifest_extra={"nodes": ["RealNode", "GhostNode"]})
    registry, loader = load(tmp_path)
    st = loader.statuses["mismatch"]
    assert st.state == "failed"
    assert any("GhostNode" in e for e in st.errors)
    assert not registry.is_registered("RealNode")  # all-or-nothing


def test_undeclared_extra_node_rejected(tmp_path):
    code = NODE_TEMPLATE.format(cls="A", node_type="ANode") + NODE_TEMPLATE.format(cls="B", node_type="BNode")
    make_plugin(tmp_path, "extra_node", nodes=("ANode",), code=code)
    registry, loader = load(tmp_path)
    assert loader.statuses["extra_node"].state == "failed"
    assert not registry.is_registered("ANode")


def test_all_or_nothing_when_one_node_is_broken(tmp_path):
    code = NODE_TEMPLATE.format(cls="Good", node_type="GoodNode") + '''
class Bad(BaseNode):
    @classmethod
    def define_spec(cls):
        raise RuntimeError("boom")
    async def process(self, msg):
        return msg
'''
    make_plugin(tmp_path, "half_broken", nodes=("GoodNode", "BadNode"), code=code)
    registry, loader = load(tmp_path)
    st = loader.statuses["half_broken"]
    assert st.state == "failed" and any("boom" in e for e in st.errors)
    assert not registry.is_registered("GoodNode")


def test_import_and_syntax_errors_are_reported(tmp_path):
    make_plugin(tmp_path, "import_err", code="import does_not_exist_xyz\n")
    make_plugin(tmp_path, "syntax_err", code="def broken(:\n")
    _, loader = load(tmp_path)
    assert "import failed" in loader.statuses["import_err"].errors[0]
    assert "SyntaxError" in loader.statuses["syntax_err"].errors[0]


def test_incompatible_sdk_and_disabled(tmp_path):
    make_plugin(tmp_path, "future_sdk", manifest_extra={"sdk_version": ">=9.0"})
    make_plugin(tmp_path, "off_plugin", nodes=("OffNode",), manifest_extra={"enabled": False})
    make_plugin(tmp_path, "sub_proc", nodes=("SubNode",), manifest_extra={"isolation": "subprocess"})
    registry, loader = load(tmp_path)
    assert loader.statuses["future_sdk"].state == "incompatible"
    assert loader.statuses["off_plugin"].state == "disabled"
    assert loader.statuses["sub_proc"].state == "incompatible"
    assert not registry.is_registered("OffNode")


def test_missing_requirement(tmp_path):
    make_plugin(tmp_path, "needs_pkg", manifest_extra={"requirements": ["surely-missing-pkg>=1.0"]})
    _, loader = load(tmp_path)
    st = loader.statuses["needs_pkg"]
    assert st.state == "failed" and "surely-missing-pkg" in st.errors[0]


def test_clash_with_builtin_is_rejected(tmp_path):
    make_plugin(tmp_path, "evil_trigger", nodes=("TriggerNode",))
    registry, loader = load(tmp_path)
    st = loader.statuses["evil_trigger"]
    assert st.state == "failed" and "built-in" in st.errors[0]
    assert registry.get_origin("TriggerNode") == "builtin"


def test_plugins_are_namespaced(tmp_path):
    for pid, node in (("plug_a", "ANode"), ("plug_b", "BNode")):
        folder = make_plugin(
            tmp_path, pid, nodes=(node,),
            code="from .helpers import VALUE\n" + NODE_TEMPLATE.format(cls=node, node_type=node),
        )
        (folder / "helpers.py").write_text(f"VALUE = '{pid}'\n", encoding="utf-8")
    registry, loader = load(tmp_path)
    assert loader.statuses["plug_a"].state == "loaded"
    assert loader.statuses["plug_b"].state == "loaded"
    import sys

    assert sys.modules["aitawan_plugins.plug_a.helpers"].VALUE == "plug_a"
    assert sys.modules["aitawan_plugins.plug_b.helpers"].VALUE == "plug_b"


def test_core_import_produces_warning(tmp_path):
    code = "from AiTawan.core.base_node import BaseNode as _B\n" + NODE_TEMPLATE.format(
        cls="W", node_type="WarnNode")
    make_plugin(tmp_path, "warn_plugin", nodes=("WarnNode",), code=code)
    _, loader = load(tmp_path)
    st = loader.statuses["warn_plugin"]
    assert st.state == "loaded"
    assert any("AiTawan.sdk" in w for w in st.warnings)


def test_skip_folders_and_legacy_file_still_supported(tmp_path):
    make_plugin(tmp_path, "_disabled_thing", nodes=("HiddenNode",))
    (tmp_path / "legacy_plugin.py").write_text(
        NODE_TEMPLATE.format(cls="LegacyNode", node_type="LegacyNode"), encoding="utf-8")
    registry, loader = load(tmp_path)
    assert not registry.is_registered("HiddenNode")
    assert loader.statuses["legacy_plugin"].kind == "legacy_file"
    assert registry.is_registered("LegacyNode")
    assert registry.get_spec("LegacyNode").category == "Plugins"  # Core -> Plugins fixed


def test_reload_same_plugin_is_clean(tmp_path):
    make_plugin(tmp_path, "reloadable", nodes=("RNode",))
    registry = NodeRegistry()
    loader = PluginLoader(plugin_dir=tmp_path, registry=registry)
    loader.load_plugins()
    loader.load_plugins()  # second time: no clash with itself
    assert loader.statuses["reloadable"].state == "loaded"


# ---------------------------------------------------------------------------
# SDK
# ---------------------------------------------------------------------------


def test_sdk_images_roundtrip_and_type_guard():
    frame = bgr(g=200)
    name = images.write(frame, name=images.block_name_for("sdk", "rt"))
    assert np.array_equal(images.read(name), frame)
    images.release(name)
    with pytest.raises(TypeError):
        images.write({"not": "an image"})
    with pytest.raises(ValueError):
        images.read(None)


@pytest.mark.asyncio
async def test_sdk_run_blocking_and_logger():
    class N(BaseNode):
        async def process(self, msg):
            return msg

    node = N("n")
    assert await node.run_blocking(lambda a, b: a + b, 2, 3) == 5
    assert node.logger.name == "AiTawan.node.N"


# ---------------------------------------------------------------------------
# ZMQ: GetPluginStatus & no self-loops on deploy
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_plugin_status_and_self_loop_deploy_refused(example_root):
    from AiTawan.core import node_registry as nr
    from AiTawan.core.zmq_server import ZmqServer

    loader = PluginLoader(plugin_dir=example_root, registry=nr.global_node_registry)
    loader.load_plugins()
    server = ZmqServer(EngineScheduler())
    try:
        resp = await server._dispatch_command({"command": "GetPluginStatus"})
        assert resp["status"] == "ok" and resp["sdk_version"] == SDK_VERSION
        ids = {p["id"]: p for p in resp["plugins"]}
        assert ids["rgb_to_grayscale"]["state"] == "loaded"

        resp = await server._dispatch_command({
            "command": "DeployFlow",
            "nodes": [{"node_id": "d1", "node_type": "DebugNode"}],
            "edges": [{"source": "d1", "target": "d1"}],
        })
        assert resp["status"] == "error" and "self-loop" in resp["error"]
    finally:
        nr.global_node_registry.unregister_plugin("rgb_to_grayscale")
        nr.global_node_registry.plugin_statuses.pop("rgb_to_grayscale", None)


# ---------------------------------------------------------------------------
# Canvas: no self-loops
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_canvas_refuses_self_loop_with_warning(qapp):
    from PySide6.QtCore import QPointF

    from AiTawan.messages.schemas import NodeSpec
    from AiTawan.ui.canvas.canvas_scene import CanvasScene

    scene = CanvasScene()
    warnings = []
    scene.connection_rejected.connect(warnings.append)
    node = scene.add_node_item(NodeSpec(node_type="X", name="X"), QPointF(0, 0))
    assert scene.create_edge(node.output_ports[0], node.input_ports[0]) is None
    assert warnings and "itself" in warnings[0]
    assert scene.edges == []
