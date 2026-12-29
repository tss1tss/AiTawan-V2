"""Tests for PySide6 UI components and schema-driven settings."""

import os
import sys
from typing import Any

import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
)

from AiTawan.messages.schemas import NodeSpec, ParamSpec
from AiTawan.ui.canvas.canvas_scene import CanvasScene
from AiTawan.ui.canvas.canvas_view import CanvasView
from AiTawan.ui.canvas.edge_item import EdgeGraphicsItem
from AiTawan.ui.canvas.node_item import NodeGraphicsItem
from AiTawan.ui.canvas.port_item import PortItem
from AiTawan.ui.main_window import MainWindow, NodeLibraryTree
from AiTawan.ui.settings.settings_dialog import SettingsDialog


@pytest.fixture(scope="session")
def qapp():
    """Ensure QApplication instance is initialized for GUI tests."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    yield app


def test_schema_driven_settings_dialog_widgets(qapp):
    """Verify that SettingsDialog dynamically creates the correct Qt widgets from ParamSpec."""
    spec = NodeSpec(
        node_type="FullParamNode",
        name="Full Param Node",
        category="Test",
        params=[
            ParamSpec(name="int_param", type="int", default=10, min_value=0, max_value=100, step=5),
            ParamSpec(name="float_param", type="float", default=3.14, min_value=0.0, max_value=10.0, step=0.1),
            ParamSpec(name="bool_param", type="bool", default=True),
            ParamSpec(name="select_param", type="select", options=["Option 1", "Option 2"], default="Option 1"),
            ParamSpec(name="code_param", type="code", widget="code_editor", default="x = 1"),
            ParamSpec(name="str_param", type="str", default="hello world"),
            ParamSpec(name="file_param", type="file", widget="filebrowser", default="/path/to/file"),
        ],
    )

    dialog = SettingsDialog(node_id="node_test_1", spec=spec)

    # 1. Non-modal requirement
    assert not dialog.isModal(), "SettingsDialog must be non-modal"

    # 2. Check generated widgets
    assert isinstance(dialog._field_widgets["int_param"], QSpinBox)
    assert dialog._field_widgets["int_param"].value() == 10

    assert isinstance(dialog._field_widgets["float_param"], QDoubleSpinBox)
    assert abs(dialog._field_widgets["float_param"].value() - 3.14) < 1e-4

    assert isinstance(dialog._field_widgets["bool_param"], QCheckBox)
    assert dialog._field_widgets["bool_param"].isChecked() is True

    assert isinstance(dialog._field_widgets["select_param"], QComboBox)
    assert dialog._field_widgets["select_param"].currentText() == "Option 1"

    assert isinstance(dialog._field_widgets["code_param"], QPlainTextEdit)
    assert dialog._field_widgets["code_param"].toPlainText() == "x = 1"

    assert isinstance(dialog._field_widgets["str_param"], QLineEdit)
    assert dialog._field_widgets["str_param"].text() == "hello world"

    # 3. Modify values and apply
    dialog._field_widgets["int_param"].setValue(42)
    dialog._field_widgets["str_param"].setText("updated text")

    applied_values = dialog.apply_changes()
    assert applied_values["int_param"] == 42
    assert applied_values["str_param"] == "updated text"

    # Spec should be updated
    assert spec.get_param("int_param").value == 42
    assert spec.get_param("str_param").value == "updated text"

    dialog.close()


def test_settings_dialog_open_for_node_singleton(qapp):
    """Verify that open_for_node brings an existing dialog to front instead of creating duplicate."""
    spec = NodeSpec(node_type="N1", name="N1", params=[ParamSpec(name="p", type="int", default=1)])

    d1 = SettingsDialog.open_for_node("node_singleton", spec)
    d2 = SettingsDialog.open_for_node("node_singleton", spec)

    assert d1 is d2
    d1.close()


def test_node_graphics_item_anatomy_and_status(qapp):
    """Verify NodeGraphicsItem visual components: gear icon rect, ports, and status updates."""
    spec = NodeSpec(
        node_type="VisionNode",
        name="Vision Node",
        category="AI Vision",
        inputs=1,
        outputs=1,
    )
    node_item = NodeGraphicsItem(node_id="vision_1", spec=spec)

    assert len(node_item.input_ports) == 1
    assert len(node_item.output_ports) == 1
    assert node_item.gear_rect.isValid()
    assert node_item.status == "idle"

    # Update status
    node_item.set_status("processing")
    assert node_item.status == "processing"

    node_item.set_status("error", error="Image decode fail")
    assert node_item.status == "error"
    assert node_item.error == "Image decode fail"

    # Open settings dialog via node
    dialog = node_item.open_settings()
    assert dialog is not None
    dialog.close()


def test_node_ui_exact_layout_and_states(qapp):
    """Verify exact layout requirements:

    1. Header Name
    2. Toggle switch (ON/OFF)
    3. Status indicator with 3 states (Ready/Yellow, Error/Red, Working/Blinking)
    4. Node class icon in lower left/center
    5. Settings gear icon in lower right corner
    """
    spec = NodeSpec(
        node_type="PythonScriptNode",
        name="Custom Script",
        category="Core",
        inputs=1,
        outputs=1,
    )
    node_item = NodeGraphicsItem(node_id="py_1", spec=spec)

    # 1. Toggle switch hit-box and toggling
    t_rect = node_item.toggle_rect()
    assert t_rect.isValid()
    assert node_item.enabled is True  # default ON
    node_item.set_enabled(False)
    assert node_item.enabled is False
    node_item.set_enabled(True)
    assert node_item.enabled is True

    # 2. Status Indicator 3 dynamic states
    s_rect = node_item.status_indicator_rect()
    assert s_rect.isValid()

    # State A: Ready / Default (Solid Yellow)
    assert node_item.is_ready() is True
    assert node_item.is_error() is False
    assert node_item.is_processing() is False
    assert not node_item._blink_timer.isActive()

    # State B: Working/Processing (Blinking Green & Yellow with QTimer)
    node_item.set_status("processing")
    assert node_item.is_processing() is True
    assert node_item.is_ready() is False
    assert node_item._blink_timer.isActive() is True
    # Test blink tick
    initial_phase = node_item._blink_phase
    node_item._on_blink_tick()
    assert node_item._blink_phase != initial_phase

    # State C: Error (Solid Red)
    node_item.set_status("error", error="Fatal script error")
    assert node_item.is_error() is True
    assert node_item.is_processing() is False
    assert not node_item._blink_timer.isActive()

    # 3. Node Icon centered in the body (below the header), never covering the toggle / status / gear
    icon_rect = node_item.node_icon_rect()
    assert icon_rect.isValid()
    assert icon_rect.left() >= 0 and icon_rect.right() <= node_item.width
    assert icon_rect.top() >= node_item.HEADER_HEIGHT and icon_rect.bottom() <= node_item.height
    for other in (t_rect, s_rect, node_item.settings_rect()):
        assert not icon_rect.intersects(other)

    # 4. Settings Gear icon in lower right corner
    set_rect = node_item.settings_rect()
    assert set_rect.isValid()
    assert set_rect.right() <= node_item.width
    assert set_rect.bottom() <= node_item.height


def test_single_wire_edge_connection(qapp):
    """Verify single-wire edge linking output port to input port."""
    spec1 = NodeSpec(node_type="Source", name="Source", inputs=0, outputs=1)
    spec2 = NodeSpec(node_type="Target", name="Target", inputs=1, outputs=0)

    scene = CanvasScene()
    src_node = scene.add_node_item(spec1, pos=QPointF(0, 0), node_id="src")
    tgt_node = scene.add_node_item(spec2, pos=QPointF(300, 0), node_id="tgt")

    src_port = src_node.output_ports[0]
    tgt_port = tgt_node.input_ports[0]

    edge = scene.create_edge(src_port, tgt_port)
    assert edge is not None
    assert edge in scene.edges
    assert edge in src_port.connected_edges
    assert edge in tgt_port.connected_edges

    # Move source node; path should update without error
    src_node.setPos(QPointF(50, 50))
    edge.update_path()
    assert not edge.path().isEmpty()

    # Remove edge
    scene.remove_edge_item(edge)
    assert edge not in scene.edges
    assert edge not in src_port.connected_edges


def test_canvas_scene_and_view(qapp):
    """Verify CanvasScene and CanvasView operations."""
    scene = CanvasScene()
    view = CanvasView(scene)

    spec = NodeSpec(node_type="TestNode", name="Test Node")
    node = scene.add_node_item(spec, pos=QPointF(100, 100), node_id="node_a")

    assert "node_a" in scene.nodes
    scene.update_node_status("node_a", "running")
    assert node.status == "running"

    scene.remove_node_item(node)
    assert "node_a" not in scene.nodes


def test_main_window_components(qapp):
    """Verify MainWindow layout, Left Panel node library, toolbar, and status bar."""
    win = MainWindow()

    # Left Panel
    assert isinstance(win.library_tree, NodeLibraryTree)
    # The library has no list of its own: it shows what the Engine reports
    assert win.library_tree.node_count() == 0

    # Toolbar actions: ONE Start/Stop toggle (no separate Stop / Clear buttons)
    assert win.action_start.text() == "On"
    assert win.action_start.isCheckable()
    assert not hasattr(win, "action_stop")
    assert not hasattr(win, "action_clear")

    # Status Bar
    assert win.lbl_status.text() == "Ready"

    win.close()


def test_architectural_rule_no_core_imports_in_ui():
    """STRICT AGENTS.md RULE 2: UI MUST NOT import anything from AiTawan.core."""
    import importlib
    import pkgutil
    import AiTawan.ui

    # Recursively check all modules in AiTawan.ui
    for _, modname, _ in pkgutil.walk_packages(AiTawan.ui.__path__, prefix="AiTawan.ui."):
        mod = importlib.import_module(modname)
        # Check source or sys.modules imports
        for attr_name, attr_val in vars(mod).items():
            if hasattr(attr_val, "__module__") and attr_val.__module__:
                assert "AiTawan.core" not in attr_val.__module__, (
                    f"Architectural Rule 2 Violation: {modname}.{attr_name} imports from {attr_val.__module__}"
                )


@pytest.mark.asyncio
async def test_settings_dialog_zmq_update_engine(qapp):
    """End-to-End: Applying settings dialog sends UpdateParams via ZMQ and updates Engine node."""
    import asyncio
    import socket
    from AiTawan.core.base_node import BaseNode
    from AiTawan.core.engine import EngineScheduler
    from AiTawan.core.zmq_server import ZmqServer
    from AiTawan.ui.zmq_client import ZmqClient

    def _free_port():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    rep_p = _free_port()
    pub_p = _free_port()

    class EngineTestNode(BaseNode):
        async def process(self, msg):
            return msg

    spec = NodeSpec(
        node_type="EngineTestNode",
        name="Engine Test Node",
        params=[ParamSpec(name="threshold", type="float", default=0.1)],
    )

    engine_node = EngineTestNode("node_e2e", spec=spec)
    engine = EngineScheduler()
    engine.add_node(engine_node)

    server = ZmqServer(
        engine=engine,
        rep_endpoint=f"tcp://127.0.0.1:{rep_p}",
        pub_endpoint=f"tcp://127.0.0.1:{pub_p}",
    )
    await server.start()

    client = ZmqClient(
        rep_endpoint=f"tcp://127.0.0.1:{rep_p}",
        pub_endpoint=f"tcp://127.0.0.1:{pub_p}",
    )
    client.start()

    try:
        dialog = SettingsDialog(
            node_id="node_e2e",
            spec=spec.model_copy(deep=True),
            client=client,
        )

        # Modify the double spin box
        spin_widget = dialog._field_widgets["threshold"]
        spin_widget.setValue(0.85)

        # Run apply in a worker thread so the asyncio event loop can service the REP socket
        await asyncio.to_thread(dialog.apply_changes)

        # Engine node's params should be updated over ZMQ!
        assert abs(engine_node.get_param("threshold") - 0.85) < 1e-4
        dialog.close()
    finally:
        client.stop()
        await server.stop()
