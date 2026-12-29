"""Tests for Essential Built-in Nodes: AutoTrigger, Trigger, Debug, and Delay."""

import asyncio
import datetime
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from AiTawan.builtin_nodes.auto_trigger import AutoTriggerNode
from AiTawan.builtin_nodes.debug_node import DebugNode
from AiTawan.builtin_nodes.delay_node import DelayNode
from AiTawan.builtin_nodes.python_script import PythonScriptNode
from AiTawan.builtin_nodes.trigger import TriggerNode
from AiTawan.core.engine import EngineScheduler
from AiTawan.core.node_registry import global_node_registry
from AiTawan.core.shm_manager import SharedMemoryManager
from AiTawan.messages.schemas import NodeMessage
from AiTawan.ui.canvas.canvas_scene import CanvasScene
from AiTawan.ui.canvas.node_item import NodeGraphicsItem


@pytest.fixture(scope="session")
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    yield app


def test_builtin_nodes_registered_in_global_registry():
    """Verify all built-in nodes are registered in global_node_registry."""
    expected_types = [
        "AutoTriggerNode",
        "CameraInputNode",
        "TriggerNode",
        "DebugNode",
        "DelayNode",
        "PythonScriptNode",
        "ClassificationModelNode",
        "ObjectDetectionModelNode",
        "ImageSlideNode",
    ]
    for ntype in expected_types:
        assert global_node_registry.is_registered(ntype), f"{ntype} should be registered"
        spec = global_node_registry.get_spec(ntype)
        assert spec is not None
        assert spec.node_type == ntype


@pytest.mark.asyncio
async def test_trigger_to_debug_timestamp_injection():
    """Verify Trigger node injects a valid ISO timestamp and passes it to Debug node."""
    trigger_node = TriggerNode("trigger_unit_1")
    debug_node = DebugNode("debug_unit_1")

    # 1. Simulate manual user trigger click
    triggered_msg = await trigger_node.process(NodeMessage())

    # 2. Assert 'timestamp' exists and is a valid ISO format string
    assert "timestamp" in triggered_msg.payload
    assert isinstance(triggered_msg.payload["timestamp"], str)

    parsed_dt = datetime.datetime.fromisoformat(triggered_msg.payload["timestamp"])
    assert parsed_dt is not None
    assert triggered_msg.payload["source"] == "ManualTrigger"

    # 3. Pass message into Debug node
    debug_out = await debug_node.process(triggered_msg)

    # 4. Assert debug node captures and forwards timestamp
    assert debug_out is not None
    assert debug_out.payload["timestamp"] == triggered_msg.payload["timestamp"]
    assert debug_node.last_payload["timestamp"] == triggered_msg.payload["timestamp"]


@pytest.mark.asyncio
async def test_auto_trigger_to_debug_timestamp_injection():
    """Verify AutoTrigger node injects a valid ISO timestamp and passes it to Debug node."""
    auto_node = AutoTriggerNode("auto_unit_1")
    debug_node = DebugNode("debug_unit_2")

    # 1. Simulate auto trigger kickoff
    auto_msg = await auto_node.process(NodeMessage())

    # 2. Assert 'timestamp' exists and is a valid ISO format string
    assert "timestamp" in auto_msg.payload
    assert isinstance(auto_msg.payload["timestamp"], str)

    parsed_dt = datetime.datetime.fromisoformat(auto_msg.payload["timestamp"])
    assert parsed_dt is not None
    assert auto_msg.payload["source"] == "AutoTrigger"

    # 3. Pass message into Debug node
    debug_out = await debug_node.process(auto_msg)
    assert debug_out is not None
    assert debug_out.payload["timestamp"] == auto_msg.payload["timestamp"]
    assert debug_node.last_payload["timestamp"] == auto_msg.payload["timestamp"]


@pytest.mark.asyncio
async def test_auto_trigger_node_lifecycle_and_engine_auto_start():
    """Verify AutoTriggerNode triggers automatically when Engine starts."""
    engine = EngineScheduler()
    auto_node = AutoTriggerNode("auto_1")
    debug_node = DebugNode("debug_1")

    engine.add_node(auto_node)
    engine.add_node(debug_node)
    engine.add_edge("auto_1", "debug_1")

    assert auto_node.spec.inputs == 1  # accepts incoming wires (loops)
    assert auto_node.spec.outputs == 1

    # Start engine - should automatically kick off auto_1
    await engine.start()
    try:
        # Wait for auto_1 -> debug_1 propagation
        for _ in range(30):
            if debug_node.last_payload.get("triggered"):
                break
            await asyncio.sleep(0.01)

        assert debug_node.last_payload.get("triggered") is True
        assert debug_node.last_payload.get("source") == "AutoTrigger"
        assert "timestamp" in debug_node.last_payload
        datetime.datetime.fromisoformat(debug_node.last_payload["timestamp"])
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_manual_trigger_node_execution():
    """Verify TriggerNode only executes upon manual trigger and NOT upon engine start."""
    engine = EngineScheduler()
    trigger_node = TriggerNode("trig_1")
    debug_node = DebugNode("debug_2")

    engine.add_node(trigger_node)
    engine.add_node(debug_node)
    engine.add_edge("trig_1", "debug_2")

    # One input port: lets an output be looped back to re-fire the Trigger
    assert trigger_node.spec.inputs == 1
    assert trigger_node.spec.outputs == 1

    await engine.start()
    try:
        # Give engine a moment - trigger_node should NOT run automatically
        await asyncio.sleep(0.05)
        assert debug_node.last_payload == {}

        # Now manually trigger
        engine.inject_message("trig_1", NodeMessage())

        for _ in range(30):
            if debug_node.last_payload.get("triggered"):
                break
            await asyncio.sleep(0.01)

        assert debug_node.last_payload.get("triggered") is True
        assert debug_node.last_payload.get("source") == "ManualTrigger"
        assert "timestamp" in debug_node.last_payload
        datetime.datetime.fromisoformat(debug_node.last_payload["timestamp"])
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_delay_node_timing():
    """Verify DelayNode delays message flow by configured delay_ms."""
    engine = EngineScheduler()
    delay_node = DelayNode("delay_1", params={"delay_ms": 100})
    debug_node = DebugNode("debug_3")

    engine.add_node(delay_node)
    engine.add_node(debug_node)
    engine.add_edge("delay_1", "debug_3")

    assert delay_node.spec.inputs == 1
    assert delay_node.spec.outputs == 1
    assert delay_node.get_param("delay_ms") == 100

    await engine.start()
    try:
        t0 = time.time()
        engine.inject_message("delay_1", NodeMessage(payload={"data": "test_delay"}))

        for _ in range(50):
            if debug_node.last_payload.get("data") == "test_delay":
                break
            await asyncio.sleep(0.01)

        elapsed = time.time() - t0
        assert debug_node.last_payload.get("data") == "test_delay"
        assert elapsed >= 0.08, f"Elapsed time should be at least ~100ms, got {elapsed:.3f}s"
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_debug_node_pass_through_and_status_event():
    """Verify DebugNode passes message through and emits status with data."""
    debug_node = DebugNode("debug_test")
    status_events = []

    def _listener(nid, status, err, data=None):
        status_events.append((nid, status, err, data))

    debug_node.add_status_listener(_listener)

    in_msg = NodeMessage(
        payload={"temperature": 24.5, "unit": "C"},
        img="test_shm_frame_999",
    )

    out_msg = await debug_node.process(in_msg)
    assert out_msg is in_msg
    assert out_msg.payload["temperature"] == 24.5
    assert out_msg.img == "test_shm_frame_999"

    # Status event verification
    assert len(status_events) >= 1
    nid, status, err, data = status_events[-1]
    assert nid == "debug_test"
    assert status == "debug"
    assert data is not None
    assert data["payload"]["temperature"] == 24.5
    assert data["img"] == "test_shm_frame_999"


def test_trigger_node_ui_play_button(qapp):
    """Verify TriggerNode has Play button (▶) on canvas that calls inject_message."""
    mock_client = MagicMock()
    spec = TriggerNode.define_spec()

    item = NodeGraphicsItem(node_id="trig_ui", spec=spec, client=mock_client)
    assert item.spec.node_type == "TriggerNode"
    assert item.play_rect.isValid()

    # Trigger execution
    item.trigger_execution()
    mock_client.inject_message.assert_called_once_with("trig_ui")


def test_debug_node_ui_image_and_payload_rendering(qapp):
    """Verify DebugNode renders JSON payload and converts shared memory image to QPixmap."""
    spec = DebugNode.define_spec()
    item = NodeGraphicsItem(node_id="debug_ui", spec=spec)

    # Initial state
    assert item.width == NodeGraphicsItem.DEBUG_WIDTH
    assert item.height == NodeGraphicsItem.DEBUG_HEIGHT
    assert item.debug_pixmap is None

    # Write a test image into Shared Memory
    test_img = np.random.randint(0, 256, (100, 120, 3), dtype=np.uint8)
    shm_name = SharedMemoryManager.write(test_img)

    try:
        # Simulate receiving status event with debug data
        debug_data = {
            "payload": {"status": "ACTIVE", "fps": 30.0},
            "img": shm_name,
        }
        item.set_status(status="debug", error=None, data=debug_data)

        assert item.debug_payload == {"status": "ACTIVE", "fps": 30.0}
        assert "ACTIVE" in item.debug_json_text
        assert item.debug_pixmap is not None
        assert not item.debug_pixmap.isNull()
        assert item.debug_pixmap.width() == 120
        assert item.debug_pixmap.height() == 100
    finally:
        SharedMemoryManager.release(shm_name)


def test_model_node_header_shows_user_title(qapp):
    """Model nodes show the name the user typed (param "title"), other nodes their type name."""
    from AiTawan.builtin_nodes.ai_models import ObjectDetectionModelNode

    spec = ObjectDetectionModelNode.define_spec()
    item = NodeGraphicsItem(node_id="det_ui", spec=spec)
    assert item.display_title() == "Object Detection"
    item._on_params_applied({"title": "Station 3 - scratch"})
    assert item.display_title() == "Station 3 - scratch"
    item._on_params_applied({"title": "  "})
    assert item.display_title() == "Object Detection Model"
    assert NodeGraphicsItem(node_id="d2", spec=DebugNode.define_spec()).display_title() == "Debug"


def test_debug_node_interactive_resizing(qapp):
    """Verify DebugNode interactive resizing and handle calculation."""
    spec = DebugNode.define_spec()
    item = NodeGraphicsItem(node_id="debug_resize", spec=spec)

    initial_w = item.width
    initial_h = item.height
    handle_rect = item.resize_handle_rect()
    assert handle_rect.isValid()

    # Resize node box
    item.set_size(350.0, 300.0)
    assert item.width == 350.0
    assert item.height == 300.0

    # Minimum size clamping
    item.set_size(50.0, 50.0)
    assert item.width >= 180.0
    assert item.height >= 130.0


def test_debug_node_passive_monitor_ui_elements(qapp):
    """Verify DebugNode acts as a pure passive display monitor:

    1. No ON/OFF toggle switch (disabled/hidden).
    2. No status indicator badge or color light (disabled/hidden).
    3. No Play/Stop buttons.
    4. Essential elements present: Header Name, Single-Wire input port, Payload/Image area, and resize handle.
    """
    spec = DebugNode.define_spec()
    item = NodeGraphicsItem(node_id="debug_passive", spec=spec)

    # 1. No toggle switch
    assert not item.toggle_rect().isValid(), "Debug node must NOT have a toggle switch"

    # 2. No status indicator badge
    assert not item.status_indicator_rect().isValid(), "Debug node must NOT have a status indicator badge"

    # 3. No play button
    assert not item.play_rect.isValid(), "Debug node must NOT have a play button"

    # 4. No cluttering class icon
    assert not item.node_icon_rect().isValid(), "Debug node must NOT have an active icon"

    # 5. Essential elements present
    assert len(item.input_ports) == 1, "Debug node must have Single-Wire input port"
    assert item.resize_handle_rect().isValid(), "Debug node must have resize handle in bottom-right corner"
    assert item.width == NodeGraphicsItem.DEBUG_WIDTH
    assert item.height == NodeGraphicsItem.DEBUG_HEIGHT


def test_debug_node_tabbed_interface(qapp):
    """Verify DebugNode tabbed interface (QTabWidget embedded via QGraphicsProxyWidget)."""
    spec = DebugNode.define_spec()
    item = NodeGraphicsItem(node_id="debug_tab_test", spec=spec)

    # 1. Tab Widget Structure
    assert item._debug_proxy is not None
    assert item._debug_tab_widget is not None
    assert item._debug_tab_widget.count() == 2
    assert item._debug_tab_widget.tabText(0) == "Payload"
    assert item._debug_tab_widget.tabText(1) == "Image"

    # 2. Tab 1: Payload Editor
    assert item._debug_payload_edit is not None
    assert item._debug_payload_edit.isReadOnly() is True

    # 3. Tab 2: Image Viewer
    assert item._debug_img_label is not None

    # 4. Test Data Updates
    test_img = np.random.randint(0, 256, (80, 100, 3), dtype=np.uint8)
    shm_name = SharedMemoryManager.write(test_img)
    try:
        item.update_debug_data(payload={"temp": 98.6, "unit": "F"}, img_name=shm_name)
        assert "98.6" in item._debug_payload_edit.toPlainText()
        assert item._debug_img_label.pixmap() is not None
        assert not item._debug_img_label.pixmap().isNull()
    finally:
        SharedMemoryManager.release(shm_name)

    # 5. Responsive Resizing of Embedded Tab Widget
    initial_proxy_size = item._debug_proxy.size()
    item.set_size(400.0, 350.0)
    resized_proxy_size = item._debug_proxy.size()

    assert resized_proxy_size.width() > initial_proxy_size.width()
    assert resized_proxy_size.height() > initial_proxy_size.height()


def test_test_trigger_aiflow_file_loads_and_connects(qapp, tmp_path):
    """A saved Trigger -> Debug .aiflow file reconstructs the flow correctly.

    The file is written by the test itself (it used to be a loose file in the old workspace root,
    which no longer exists - the test then depended on the folder pytest was started from).
    """
    src = CanvasScene()
    trig = src.add_node_item(global_node_registry.get_spec("TriggerNode"), pos=QPointF(0, 0), node_id="t1")
    dbg = src.add_node_item(global_node_registry.get_spec("DebugNode"), pos=QPointF(300, 0), node_id="d1")
    assert src.create_edge(trig.output_ports[0], dbg.input_ports[0]) is not None
    flow_file = Path(tmp_path) / "test_trigger.aiflow"
    flow_file.write_text(json.dumps(src.to_dict()), encoding="utf-8")

    with open(flow_file, "r", encoding="utf-8") as f:
        flow_data = json.load(f)

    assert flow_data["version"] == "1.0.0"
    assert len(flow_data["nodes"]) == 2
    assert len(flow_data["edges"]) == 1

    scene = CanvasScene()
    scene.load_dict(flow_data)

    assert len(scene.nodes) == 2
    assert len(scene.edges) == 1

    trigger_item = next(n for n in scene.nodes.values() if n.spec.node_type == "TriggerNode")
    debug_item = next(n for n in scene.nodes.values() if n.spec.node_type == "DebugNode")

    edge = scene.edges[0]
    assert edge.source_port.node == trigger_item
    assert edge.target_port.node == debug_item
