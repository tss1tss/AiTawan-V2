"""Tests for Save and Load flow functionality (.aiflow serialization)."""

import json
import os
import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from AiTawan.core.base_node import BaseNode
from AiTawan.core.engine import EngineScheduler
from AiTawan.core.node_registry import NodeRegistry
from AiTawan.core.zmq_server import ZmqServer
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec
from AiTawan.ui.canvas.canvas_scene import CanvasScene
from AiTawan.ui.main_window import MainWindow
from AiTawan.ui.zmq_client import ZmqClient


@pytest.fixture(scope="session")
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    yield app


def test_canvas_scene_to_dict_and_load_dict(qapp, tmp_path):
    """Verify full canvas workflow serialization to dictionary/JSON and deserialization."""
    scene = CanvasScene()

    spec_a = NodeSpec(
        node_type="PythonScriptNode",
        name="Source Script",
        category="Core",
        params=[ParamSpec(name="code", type="code", default="msg.payload['val'] = 100")],
        inputs=0,
        outputs=1,
    )
    spec_b = NodeSpec(
        node_type="PythonScriptNode",
        name="Processor Script",
        category="Core",
        params=[ParamSpec(name="code", type="code", default="msg.payload['val'] += 50")],
        inputs=1,
        outputs=1,
    )

    node_a = scene.add_node_item(spec_a, pos=QPointF(50.0, 100.0), node_id="node_a")
    node_b = scene.add_node_item(spec_b, pos=QPointF(350.0, 100.0), node_id="node_b")

    # Connect single-wire edge: node_a -> node_b
    edge = scene.create_edge(node_a.output_ports[0], node_b.input_ports[0])
    assert edge is not None

    # 1. Serialize
    flow_data = scene.to_dict()
    assert flow_data["version"] == "1.0.0"
    assert len(flow_data["nodes"]) == 2
    assert len(flow_data["edges"]) == 1
    assert flow_data["edges"][0]["source"] == "node_a"
    assert flow_data["edges"][0]["target"] == "node_b"

    # Save to disk as .aiflow
    save_file = tmp_path / "test_flow.aiflow"
    with open(save_file, "w", encoding="utf-8") as f:
        json.dump(flow_data, f, indent=2)

    # 2. Deserialize into a clean new scene
    new_scene = CanvasScene()
    with open(save_file, "r", encoding="utf-8") as f:
        loaded_data = json.load(f)

    new_scene.load_dict(loaded_data)

    assert len(new_scene.nodes) == 2
    assert "node_a" in new_scene.nodes
    assert "node_b" in new_scene.nodes
    assert new_scene.nodes["node_a"].pos().x() == 50.0
    assert new_scene.nodes["node_a"].pos().y() == 100.0
    assert new_scene.nodes["node_b"].pos().x() == 350.0

    assert len(new_scene.edges) == 1
    reconstructed_edge = new_scene.edges[0]
    assert reconstructed_edge.source_port.node.node_id == "node_a"
    assert reconstructed_edge.target_port.node.node_id == "node_b"


@pytest.mark.asyncio
async def test_save_load_deploy_end_to_end(qapp, tmp_path):
    """End-to-end: Save canvas flow, load it, deploy to Engine over ZMQ, and execute pipeline."""
    import asyncio
    import socket

    def _free_port():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    rep_p = _free_port()
    pub_p = _free_port()

    engine = EngineScheduler()
    server = ZmqServer(
        engine=engine,
        rep_endpoint=f"tcp://127.0.0.1:{rep_p}",
        pub_endpoint=f"tcp://127.0.0.1:{pub_p}",
    )
    await server.start()

    window = MainWindow(
        rep_endpoint=f"tcp://127.0.0.1:{rep_p}",
        pub_endpoint=f"tcp://127.0.0.1:{pub_p}",
    )

    try:
        # Build 2-node flow on canvas
        spec_n1 = NodeSpec(
            node_type="PythonScriptNode",
            name="Node 1",
            params=[ParamSpec(name="code", type="code", default="msg.payload['val'] = 10\nreturn msg")],
            inputs=0,
            outputs=1,
        )
        spec_n2 = NodeSpec(
            node_type="PythonScriptNode",
            name="Node 2",
            params=[ParamSpec(name="code", type="code", default="msg.payload['val'] = msg.payload['val'] * 5\nreturn msg")],
            inputs=1,
            outputs=1,
        )

        n1 = window.scene.add_node_item(spec_n1, pos=QPointF(0, 0), node_id="node_1")
        n2 = window.scene.add_node_item(spec_n2, pos=QPointF(200, 0), node_id="node_2")
        window.scene.create_edge(n1.output_ports[0], n2.input_ports[0])

        flow_path = str(tmp_path / "flow_exec.aiflow")
        saved = window.save_flow(flow_path)
        assert saved is not None
        assert os.path.exists(flow_path)

        # Clear canvas
        window.scene.clear_canvas()
        assert len(window.scene.nodes) == 0

        # Load flow from file in worker thread to let asyncio REP loop respond
        loaded = await asyncio.to_thread(window.load_flow, flow_path)
        assert loaded is not None
        assert len(window.scene.nodes) == 2

        # Verify engine received and deployed the nodes and edges!
        assert len(engine.nodes) == 2
        assert "node_1" in engine.nodes
        assert "node_2" in engine.nodes
        assert "node_2" in engine.get_downstream("node_1")

        # Now execute the flow in the engine!
        await engine.start()
        engine.inject_message("node_1", NodeMessage(payload={}))

        # Wait for message to propagate node_1 -> node_2
        for _ in range(30):
            await asyncio.sleep(0.02)
            n2_instance = engine.nodes.get("node_2")
            if n2_instance and n2_instance.status == "idle":
                break

        await engine.stop()
    finally:
        window.close()
        await server.stop()
