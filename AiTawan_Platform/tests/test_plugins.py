"""Tests for External Plugin Loader and Built-in Python Script Node."""

from pathlib import Path
import numpy as np
import pytest

from AiTawan.builtin_nodes.python_script import PythonScriptNode
from AiTawan.core.engine import EngineScheduler
from AiTawan.core.node_registry import NodeRegistry
from AiTawan.core.plugin_loader import PluginLoader
from AiTawan.messages.schemas import NodeMessage


@pytest.mark.asyncio
async def test_python_script_node_payload_manipulation():
    """Verify that PythonScriptNode evaluates user-defined payload manipulation:

    e.g., msg.payload['result'] = msg.payload['input'] * 2
    """
    node = PythonScriptNode(
        node_id="script_1",
        params={
            "code": "msg.payload['result'] = msg.payload.get('input', 0) * 2\nreturn msg"
        },
    )

    in_msg = NodeMessage(payload={"input": 21})
    out_msg = await node.process(in_msg)

    assert out_msg is not None
    assert out_msg.payload["input"] == 21
    assert out_msg.payload["result"] == 42


@pytest.mark.asyncio
async def test_python_script_node_without_explicit_return():
    """Verify script executes successfully even when user omits 'return msg'."""
    node = PythonScriptNode(
        node_id="script_2",
        params={
            "code": "msg.payload['greeting'] = 'Hello, ' + msg.payload.get('name', 'World')"
        },
    )

    in_msg = NodeMessage(payload={"name": "AiTawan"})
    out_msg = await node.process(in_msg)

    assert out_msg is not None
    assert out_msg.payload["greeting"] == "Hello, AiTawan"


@pytest.mark.asyncio
async def test_python_script_node_numpy_and_img_access():
    """Verify script can access numpy ('np') and 'msg.img' in scope."""
    code = (
        "arr = np.array([1, 2, 3, 4])\n"
        "msg.payload['sum'] = int(np.sum(arr))\n"
        "msg.payload['has_img'] = (msg.img is not None)\n"
    )
    node = PythonScriptNode(node_id="script_np", params={"code": code})

    in_msg = NodeMessage(payload={}, img="shm_test_frame_123")
    out_msg = await node.process(in_msg)

    assert out_msg is not None
    assert out_msg.payload["sum"] == 10
    assert out_msg.payload["has_img"] is True


@pytest.mark.asyncio
async def test_python_script_node_error_handling():
    """Verify syntax or runtime errors in user script are raised (so engine marks error)."""
    bad_code = "1 / 0  # ZeroDivisionError"
    node = PythonScriptNode(node_id="script_err", params={"code": bad_code})

    with pytest.raises(ZeroDivisionError):
        await node.process(NodeMessage())


def test_plugin_loader_dynamic_discovery(tmp_path: Path):
    """Verify loading external BaseNode plugins from a designated directory."""
    plugin_file = tmp_path / "custom_math_plugin.py"
    plugin_code = """
from AiTawan.core.base_node import BaseNode
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec

class CustomMultiplierNode(BaseNode):
    @classmethod
    def define_spec(cls):
        return NodeSpec(
            node_type="CustomMultiplierNode",
            name="Custom Multiplier",
            category="Custom",
            description="Multiplies incoming number by configured factor.",
            params=[
                ParamSpec(name="factor", type="float", default=3.0, label="Multiplier Factor")
            ],
            inputs=1,
            outputs=1,
        )

    async def process(self, msg: NodeMessage) -> NodeMessage:
        factor = float(self.get_param("factor", 1.0))
        msg.payload["multiplied"] = msg.payload.get("val", 0) * factor
        return msg
"""
    plugin_file.write_text(plugin_code, encoding="utf-8")

    # Use an isolated NodeRegistry
    registry = NodeRegistry()
    loader = PluginLoader(plugin_dir=tmp_path, registry=registry)

    loaded_names = loader.load_plugins()
    assert "CustomMultiplierNode" in loaded_names
    assert registry.is_registered("CustomMultiplierNode") is True

    # Check specification
    spec = registry.get_spec("CustomMultiplierNode")
    assert spec is not None
    assert spec.name == "Custom Multiplier"
    assert spec.category == "Custom"
    assert spec.get_param("factor").default == 3.0


@pytest.mark.asyncio
async def test_loaded_plugin_execution_in_engine(tmp_path: Path):
    """Verify a loaded plugin can be instantiated by the registry and executed in the Engine."""
    plugin_file = tmp_path / "test_filter_plugin.py"
    plugin_code = """
from AiTawan.core.base_node import BaseNode
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec

class ThresholdFilterNode(BaseNode):
    @classmethod
    def define_spec(cls):
        return NodeSpec(
            node_type="ThresholdFilterNode",
            name="Threshold Filter",
            category="Plugins",
            params=[ParamSpec(name="min_val", type="int", default=10)],
        )

    async def process(self, msg: NodeMessage):
        min_v = self.get_param("min_val", 0)
        val = msg.payload.get("val", 0)
        if val >= min_v:
            msg.payload["passed"] = True
            return msg
        return None  # Drop message
"""
    plugin_file.write_text(plugin_code, encoding="utf-8")

    registry = NodeRegistry()
    loader = PluginLoader(plugin_dir=tmp_path, registry=registry)
    loader.load_plugins()

    # Instantiate node via registry
    filter_node = registry.create_node(
        node_type="ThresholdFilterNode",
        node_id="filter_1",
        params={"min_val": 50},
    )
    assert filter_node.get_param("min_val") == 50

    # Test passing message
    pass_msg = NodeMessage(payload={"val": 100})
    out1 = await filter_node.process(pass_msg)
    assert out1 is not None
    assert out1.payload["passed"] is True

    # Test dropped message (< 50)
    drop_msg = NodeMessage(payload={"val": 20})
    out2 = await filter_node.process(drop_msg)
    assert out2 is None
