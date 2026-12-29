"""Regression tests for the stability & UI fixes.

Covers:
1. Node icon system (header icon lookup / fallback / rendering).
2. Zombie engine prevention (strict shutdown sequence, LINGER=0 port release).
3. Centered Play button for Trigger / AutoTrigger nodes.
4/5. Global timestamp injection for ALL nodes.
6. Reply-first StartFlow / StopFlow without cancelling the ZMQ loops.
"""

import asyncio
import datetime
import os
import socket
from typing import Optional
from unittest.mock import MagicMock

import pytest
import zmq
import zmq.asyncio

from AiTawan.core.base_node import BaseNode
from AiTawan.core.engine import EngineScheduler
from AiTawan.core.zmq_server import ZmqServer
from AiTawan.messages.schemas import NodeMessage, NodeSpec


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class PlainNode(BaseNode):
    """A node that does NOT set any timestamp itself."""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(node_type="PlainNode", name="Plain")

    def __init__(self, node_id: str, **kwargs) -> None:
        super().__init__(node_id, **kwargs)
        self.received: list[dict] = []

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        self.received.append(dict(msg.payload))
        msg.payload["seen_by"] = self.node_id
        return msg


class SlowNode(BaseNode):
    """Node that blocks (asynchronously) for a while - used for epoch tests."""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(node_type="SlowNode", name="Slow")

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        await asyncio.sleep(0.3)
        return msg


# ---------------------------------------------------------------------------
# 4/5. Global timestamp injection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_process_wrapper_injects_timestamp():
    node = PlainNode("p")
    out = await node.process_wrapper(NodeMessage(payload={"x": 1}))
    assert out is not None
    assert out.payload["x"] == 1
    datetime.datetime.fromisoformat(out.payload["timestamp"])


@pytest.mark.asyncio
async def test_process_wrapper_none_passthrough():
    class HaltNode(PlainNode):
        async def process(self, msg):
            return None

    assert await HaltNode("h").process_wrapper(NodeMessage()) is None


@pytest.mark.asyncio
async def test_engine_injects_timestamp_for_every_node():
    engine = EngineScheduler()
    a, b = PlainNode("a"), PlainNode("b")
    engine.add_node(a)
    engine.add_node(b)
    engine.add_edge("a", "b")

    await engine.start()
    try:
        engine.inject_message("a", NodeMessage(payload={"v": 42}))
        for _ in range(100):
            if b.received:
                break
            await asyncio.sleep(0.01)
        assert b.received, "downstream node never executed"
        # 'a' is a plain node that never sets a timestamp -> engine must have added it
        assert "timestamp" in b.received[0]
        datetime.datetime.fromisoformat(b.received[0]["timestamp"])
        assert b.received[0]["v"] == 42
    finally:
        await engine.stop()


# ---------------------------------------------------------------------------
# 6. Start / Stop flow stability
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_activate_and_halt_are_synchronous():
    engine = EngineScheduler()
    engine.add_node(PlainNode("n"))
    engine.activate()
    assert engine.is_running is True
    engine.inject_message("n")
    engine.halt()
    assert engine.is_running is False
    assert engine._queue.empty()
    await engine.stop()


@pytest.mark.asyncio
async def test_stale_inflight_result_dropped_after_restart():
    engine = EngineScheduler()
    slow, sink = SlowNode("slow"), PlainNode("sink")
    engine.add_node(slow)
    engine.add_node(sink)
    engine.add_edge("slow", "sink")

    engine.activate()
    try:
        engine.inject_message("slow")
        await asyncio.sleep(0.05)  # slow node is now in-flight
        engine.halt()
        engine.activate()  # quick restart while slow node still running
        await asyncio.sleep(0.5)
        assert sink.received == [], "stale in-flight output leaked into new run"
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_start_stop_reply_first_and_rep_loop_survives():
    rep_port, pub_port = _free_port(), _free_port()
    engine = EngineScheduler()
    engine.add_node(PlainNode("n"))
    server = ZmqServer(
        engine=engine,
        rep_endpoint=f"tcp://127.0.0.1:{rep_port}",
        pub_endpoint=f"tcp://127.0.0.1:{pub_port}",
    )
    await server.start()

    ctx = zmq.asyncio.Context()
    req = ctx.socket(zmq.REQ)
    req.setsockopt(zmq.LINGER, 0)
    req.connect(f"tcp://127.0.0.1:{rep_port}")
    try:
        for _ in range(20):
            await req.send_json({"command": "StartFlow"})
            resp = await asyncio.wait_for(req.recv_json(), timeout=2.0)
            assert resp["status"] == "ok"
            await asyncio.sleep(0)  # let the deferred action run
            assert engine.is_running is True

            await req.send_json({"command": "StopFlow"})
            resp = await asyncio.wait_for(req.recv_json(), timeout=2.0)
            assert resp["status"] == "ok"
            await asyncio.sleep(0)
            assert engine.is_running is False
            # StopFlow must never cancel the ZMQ listening loops
            assert server._rep_task is not None and not server._rep_task.done()
            assert server._pub_task is not None and not server._pub_task.done()

        # Server still responsive afterwards
        await req.send_json({"command": "GetStatus"})
        resp = await asyncio.wait_for(req.recv_json(), timeout=2.0)
        assert resp["status"] == "ok"
    finally:
        req.close()
        ctx.term()
        await server.stop()


@pytest.mark.asyncio
async def test_start_flow_reply_sent_before_state_change():
    """The reply must go out before engine.activate() runs."""
    rep_port, pub_port = _free_port(), _free_port()
    engine = EngineScheduler()
    order: list[str] = []
    real_activate = engine.activate

    def spy_activate():
        order.append("activate")
        real_activate()

    engine.activate = spy_activate  # type: ignore[method-assign]

    class _SpySock:
        """Delegating wrapper that records when the reply is sent."""

        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        async def send(self, data, *a, **kw):
            order.append("reply")
            return await self._inner.send(data, *a, **kw)

    class SpyServer(ZmqServer):
        def _create_rep_socket(self):
            return _SpySock(super()._create_rep_socket())

    server = SpyServer(
        engine=engine,
        rep_endpoint=f"tcp://127.0.0.1:{rep_port}",
        pub_endpoint=f"tcp://127.0.0.1:{pub_port}",
    )
    await server.start()

    ctx = zmq.asyncio.Context()
    req = ctx.socket(zmq.REQ)
    req.setsockopt(zmq.LINGER, 0)
    req.connect(f"tcp://127.0.0.1:{rep_port}")
    try:
        await req.send_json({"command": "StartFlow"})
        await asyncio.wait_for(req.recv_json(), timeout=2.0)
        await asyncio.sleep(0.01)
        assert order == ["reply", "activate"]
    finally:
        req.close()
        ctx.term()
        await server.stop()


@pytest.mark.asyncio
async def test_non_serializable_status_data_is_published():
    """numpy/datetime values in debug data must not silently drop the event."""
    import numpy as np

    engine = EngineScheduler()
    server = ZmqServer(
        engine=engine,
        rep_endpoint=f"tcp://127.0.0.1:{_free_port()}",
        pub_endpoint=f"tcp://127.0.0.1:{_free_port()}",
    )
    await server.start()
    try:
        server._on_node_status("n", "debug", None, {"payload": {"v": np.float32(1.5)}})
        assert server._pub_queue.qsize() >= 1
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# 2. Zombie engine / port release
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_zmq_stop_releases_port_immediately():
    rep_port, pub_port = _free_port(), _free_port()
    ep_rep, ep_pub = f"tcp://127.0.0.1:{rep_port}", f"tcp://127.0.0.1:{pub_port}"

    s1 = ZmqServer(EngineScheduler(), rep_endpoint=ep_rep, pub_endpoint=ep_pub)
    await s1.start()
    await s1.stop()

    # Re-binding the exact same ports right away must succeed (no "Address in use")
    s2 = ZmqServer(EngineScheduler(), rep_endpoint=ep_rep, pub_endpoint=ep_pub)
    await s2.start()
    await s2.stop()


@pytest.mark.asyncio
async def test_zmq_start_bind_failure_cleans_up():
    rep_port, pub_port = _free_port(), _free_port()
    ep_rep, ep_pub = f"tcp://127.0.0.1:{rep_port}", f"tcp://127.0.0.1:{pub_port}"
    s1 = ZmqServer(EngineScheduler(), rep_endpoint=ep_rep, pub_endpoint=ep_pub)
    await s1.start()
    try:
        s2 = ZmqServer(EngineScheduler(), rep_endpoint=ep_rep, pub_endpoint=ep_pub)
        with pytest.raises(zmq.ZMQError):
            await s2.start()
        assert s2._running is False
        assert s2._ctx is None and s2._rep_sock is None and s2._pub_sock is None
    finally:
        await s1.stop()


def test_shutdown_engine_process_escalates_to_kill():
    import run_app

    proc = MagicMock()
    # alive after graceful join, alive after terminate, dead after kill
    proc.is_alive.side_effect = [True, True, False]
    stop_event = MagicMock()

    run_app.shutdown_engine_process(proc, stop_event, graceful_timeout=0.01)

    stop_event.set.assert_called_once()
    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()
    proc.join.assert_any_call(timeout=2)


def test_shutdown_engine_process_graceful_path():
    import run_app

    proc = MagicMock()
    proc.is_alive.return_value = False
    run_app.shutdown_engine_process(proc, MagicMock(), graceful_timeout=0.01)
    proc.terminate.assert_not_called()
    proc.kill.assert_not_called()


# ---------------------------------------------------------------------------
# UI: 1. Node icons  &  3. Centered play button
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("node_type", ["TriggerNode", "AutoTriggerNode"])
def test_play_button_centered(qapp, node_type):
    from AiTawan.ui.canvas.node_item import NodeGraphicsItem

    spec = NodeSpec(node_type=node_type, name=node_type, inputs=0, outputs=1)
    item = NodeGraphicsItem("n1", spec)
    r = item.play_rect
    assert r.isValid()
    header = item.HEADER_HEIGHT
    assert r.x() == pytest.approx((item.width - r.width()) / 2)
    assert r.y() == pytest.approx(header + (item.height - header - r.height()) / 2)
    # Stays centered after resize
    item.set_size(260, 160)
    r = item.play_rect
    assert r.center().x() == pytest.approx(item.width / 2)
    assert r.center().y() == pytest.approx(header + (item.height - header) / 2)


def test_auto_trigger_play_button_injects(qapp):
    from AiTawan.ui.canvas.node_item import NodeGraphicsItem

    client = MagicMock()
    spec = NodeSpec(node_type="AutoTriggerNode", name="Auto", inputs=0, outputs=1)
    item = NodeGraphicsItem("auto1", spec, client=client)
    item.trigger_execution()
    client.inject_message.assert_called_once_with("auto1")


def test_node_icon_lookup_and_render(qapp, tmp_path, monkeypatch):
    from PySide6.QtGui import QColor, QImage, QPainter, QPixmap

    from AiTawan.ui.canvas import node_item as ni

    from AiTawan.ui.icon_registry import icon_registry

    monkeypatch.setattr(icon_registry, "node_dirs", [tmp_path])
    monkeypatch.setattr(icon_registry, "_explicit", {})
    ni.clear_node_icon_cache()

    # No file -> fallback (None)
    assert ni.find_node_icon_path("DelayNode") is None
    assert ni.get_node_icon("DelayNode") is None

    # PNG present -> QPixmap
    pix = QPixmap(32, 32)
    pix.fill(QColor("#FF0000"))
    assert pix.save(str(tmp_path / "DelayNode.png"))
    ni.clear_node_icon_cache()
    icon = ni.get_node_icon("DelayNode")
    assert isinstance(icon, QPixmap) and not icon.isNull()

    # SVG present -> vector renderer (or pixmap fallback if QtSvg missing)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24">'
        '<circle cx="12" cy="12" r="10" fill="#0f0"/></svg>'
    )
    (tmp_path / "DebugNode.svg").write_text(svg, encoding="utf-8")
    assert ni.get_node_icon("DebugNode") is not None

    # Trigger / AutoTrigger never show an icon, even if a file exists
    (tmp_path / "TriggerNode.svg").write_text(svg, encoding="utf-8")
    (tmp_path / "AutoTriggerNode.svg").write_text(svg, encoding="utf-8")
    assert ni.get_node_icon("TriggerNode") is None
    assert ni.get_node_icon("AutoTriggerNode") is None

    # Painting with and without icons must not raise
    for ntype in ("DelayNode", "TriggerNode", "DebugNode", "PythonScriptNode"):
        spec = NodeSpec(node_type=ntype, name=ntype)
        item = ni.NodeGraphicsItem(f"id_{ntype}", spec)
        img = QImage(400, 300, QImage.Format_ARGB32)
        img.fill(0)
        p = QPainter(img)
        item.paint(p, None)
        p.end()

    ni.clear_node_icon_cache()


def test_node_icon_is_centered_in_body_and_absent_for_triggers(qapp):
    from AiTawan.ui.canvas.node_item import NodeGraphicsItem

    item = NodeGraphicsItem("x", NodeSpec(node_type="PlainNode", name="Plain"))
    r = item.node_icon_rect()
    header = item.HEADER_HEIGHT
    assert r.center().x() == pytest.approx(item.width / 2)
    assert r.center().y() == pytest.approx(header + (item.height - header) / 2)
    item.set_size(300, 200)
    r = item.node_icon_rect()
    assert r.center().x() == pytest.approx(150)
    assert r.center().y() == pytest.approx(header + (200 - header) / 2)

    for ntype in ("TriggerNode", "AutoTriggerNode"):
        trig = NodeGraphicsItem("t", NodeSpec(node_type=ntype, name=ntype, inputs=1))
        assert not trig.node_icon_rect().isValid()


# ---------------------------------------------------------------------------
# ARCHITECTURE RULE: Start/Stop Flow = authorization only.
# Execution is initiated ONLY by Trigger (button) / AutoTrigger nodes.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_start_flow_does_not_start_data_flow():
    from AiTawan.builtin_nodes.trigger import TriggerNode

    engine = EngineScheduler()
    trig, plain = TriggerNode("trig"), PlainNode("plain")
    engine.add_node(trig)
    engine.add_node(plain)
    engine.add_edge("trig", "plain")

    engine.activate()
    try:
        assert engine.is_running is True
        await asyncio.sleep(0.1)
        assert plain.received == [], "Start Flow must not execute any node"
        assert trig.status == "idle"

        # Only the Trigger node initiates execution
        engine.trigger_node("trig")
        for _ in range(100):
            if plain.received:
                break
            await asyncio.sleep(0.01)
        assert plain.received and plain.received[0]["source"] == "ManualTrigger"
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_trigger_node_rejections():
    from AiTawan.builtin_nodes.trigger import TriggerNode
    from AiTawan.core.engine import TriggerRejected

    engine = EngineScheduler()
    engine.add_node(TriggerNode("trig"))
    engine.add_node(PlainNode("plain"))

    with pytest.raises(TriggerRejected, match="not authorized"):
        engine.trigger_node("trig")  # Stop state
    engine.activate()
    try:
        with pytest.raises(TriggerRejected, match="not a Trigger node"):
            engine.trigger_node("plain")
        with pytest.raises(TriggerRejected, match="not found"):
            engine.trigger_node("ghost")
        engine.trigger_node("trig")  # allowed
    finally:
        await engine.stop()


async def _wait_for(pred, timeout=1.0):
    for _ in range(int(timeout / 0.01)):
        if pred():
            return True
        await asyncio.sleep(0.01)
    return pred()


@pytest.mark.asyncio
async def test_auto_trigger_fires_once_per_platform_session():
    from AiTawan.builtin_nodes.auto_trigger import AutoTriggerNode

    engine = EngineScheduler()
    auto, sink = AutoTriggerNode("auto"), PlainNode("sink")
    engine.add_node(auto)
    engine.add_node(sink)
    engine.add_edge("auto", "sink")

    # Not authorized yet -> AutoTrigger stays armed, nothing runs
    await asyncio.sleep(0.05)
    assert sink.received == []

    engine.activate()  # authorization -> AutoTrigger self-initiates
    assert await _wait_for(lambda: len(sink.received) == 1)
    assert sink.received[0]["source"] == "AutoTrigger"

    # Stop -> Start in the same session: NO automatic re-fire
    engine.halt()
    engine.activate()
    await asyncio.sleep(0.15)
    assert len(sink.received) == 1

    # ...but its Play button (trigger_node) still works
    engine.trigger_node("auto")
    assert await _wait_for(lambda: len(sink.received) == 2)
    await engine.stop()


@pytest.mark.asyncio
async def test_auto_trigger_deployed_into_authorized_flow_fires():
    from AiTawan.builtin_nodes.auto_trigger import AutoTriggerNode

    engine = EngineScheduler()
    sink = PlainNode("sink")
    engine.add_node(sink)
    engine.activate()
    try:
        engine.add_node(AutoTriggerNode("late_auto"))
        engine.add_edge("late_auto", "sink")
        assert await _wait_for(lambda: len(sink.received) == 1)
    finally:
        await engine.stop()


def test_ui_rejected_trigger_does_not_blink(qapp):
    from AiTawan.ui.canvas.node_item import NodeGraphicsItem

    client = MagicMock()
    client.inject_message.return_value = {
        "status": "error",
        "error": "Flow is not authorized. Press 'Start Flow' before triggering.",
    }
    spec = NodeSpec(node_type="TriggerNode", name="Trigger", inputs=0, outputs=1)
    item = NodeGraphicsItem("t1", spec, client=client)
    item.trigger_execution()
    assert item.status != "processing"
    assert not item._blink_timer.isActive()
    assert "not authorized" in item.toolTip()

    client.inject_message.return_value = {"status": "ok", "node_id": "t1"}
    item.trigger_execution()
    assert item.status == "processing"
    item.set_status("idle")


# ---------------------------------------------------------------------------
# Canvas -> Engine auto-sync ("Node '...' not found in engine" fix)
# ---------------------------------------------------------------------------


def test_trigger_click_syncs_canvas_before_inject(qapp):
    from PySide6.QtCore import QPointF

    from AiTawan.ui.canvas.canvas_scene import CanvasScene

    client = MagicMock()
    client.inject_message.return_value = {"status": "ok"}
    scene = CanvasScene(client=client)
    calls = []

    def sync(force=False):
        calls.append(("sync", force))
        return True

    scene.before_trigger = sync
    spec = NodeSpec(node_type="TriggerNode", name="Trigger", inputs=0, outputs=1)
    item = scene.add_node_item(spec, QPointF(0, 0))

    item.trigger_execution()
    assert calls == [("sync", False)]
    client.inject_message.assert_called_once_with(item.node_id)
    item.set_status("idle")


def test_trigger_not_found_forces_redeploy_and_retries(qapp):
    from PySide6.QtCore import QPointF

    from AiTawan.ui.canvas.canvas_scene import CanvasScene

    client = MagicMock()
    client.inject_message.side_effect = [
        {"status": "error", "error": "Node 'x' not found in engine."},
        {"status": "ok"},
    ]
    scene = CanvasScene(client=client)
    forced = []
    scene.before_trigger = lambda force=False: forced.append(force) or True
    spec = NodeSpec(node_type="TriggerNode", name="Trigger", inputs=0, outputs=1)
    item = scene.add_node_item(spec, QPointF(0, 0))

    item.trigger_execution()
    assert forced == [False, True]
    assert client.inject_message.call_count == 2
    assert item.status == "processing"
    item.set_status("idle")


def test_main_window_start_flow_deploys_changed_canvas(qapp):
    from PySide6.QtCore import QPointF

    from AiTawan.ui.main_window import MainWindow

    win = MainWindow()
    real_client = win.client
    try:
        win.client = MagicMock()
        win.client.deploy_flow.return_value = {"status": "ok"}
        win.client.start_flow.return_value = {"status": "ok"}

        spec = NodeSpec(node_type="TriggerNode", name="Trigger", inputs=0, outputs=1)
        win.scene.add_node_item(spec, QPointF(0, 0))

        win._start_flow()
        assert win.client.deploy_flow.call_count == 1
        win.client.start_flow.assert_called_once()

        # Unchanged canvas -> no redeploy on the next sync
        assert win.sync_flow_to_engine() is True
        assert win.client.deploy_flow.call_count == 1

        # Canvas changed -> redeploy
        win.scene.add_node_item(
            NodeSpec(node_type="DebugNode", name="Debug"), QPointF(200, 0)
        )
        assert win.sync_flow_to_engine() is True
        assert win.client.deploy_flow.call_count == 2
    finally:
        win.close()
        real_client.stop()


# ---------------------------------------------------------------------------
# Python Script: friendly errors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_python_script_syntax_error_reports_user_line():
    from AiTawan.builtin_nodes.python_script import PythonScriptNode
    from AiTawan.core.base_node import NodeUserError, is_user_error

    node = PythonScriptNode("py", params={"code": "x = 1\n\nmsg.payload['result'] ="})
    with pytest.raises(NodeUserError, match=r"line 3") as info:
        await node.process(NodeMessage())
    assert is_user_error(info.value)

    # Fixing the code (UpdateParams) recompiles and runs
    node.update_params({"code": "msg.payload['result'] = 7\nreturn msg"})
    out = await node.process(NodeMessage())
    assert out.payload["result"] == 7


@pytest.mark.asyncio
async def test_python_script_runtime_error_keeps_type_and_line():
    from AiTawan.builtin_nodes.python_script import PythonScriptNode
    from AiTawan.core.base_node import is_user_error

    node = PythonScriptNode("py", params={"code": "a = 1\nb = a / 0"})
    with pytest.raises(ZeroDivisionError, match=r"line 2") as info:
        await node.process(NodeMessage())
    assert is_user_error(info.value)


# ---------------------------------------------------------------------------
# Settings dialog can be reopened after OK
# ---------------------------------------------------------------------------


def test_settings_dialog_reopens_after_ok(qapp):
    from AiTawan.messages.schemas import ParamSpec
    from AiTawan.ui.settings.settings_dialog import SettingsDialog

    spec = NodeSpec(
        node_type="PythonScriptNode",
        name="Py",
        params=[ParamSpec(name="code", type="code", default="x = 1")],
    )
    d1 = SettingsDialog.open_for_node("py_reopen", spec)
    d1._field_widgets["code"].setPlainText("msg.payload['v'] = 2")
    d1._on_ok_clicked()  # accept() hides the dialog
    assert "py_reopen" not in SettingsDialog._open_dialogs

    d2 = SettingsDialog.open_for_node("py_reopen", spec)
    assert d2 is not d1
    assert d2.isVisible()
    assert d2._field_widgets["code"].toPlainText() == "msg.payload['v'] = 2"
    d2.close()


def test_settings_dialog_blocks_invalid_code(qapp):
    from AiTawan.messages.schemas import ParamSpec
    from AiTawan.ui.settings.settings_dialog import SettingsDialog

    client = MagicMock()
    spec = NodeSpec(
        node_type="PythonScriptNode",
        name="Py",
        params=[ParamSpec(name="code", type="code", default="x = 1")],
    )
    d = SettingsDialog.open_for_node("py_invalid", spec, client=client)
    d._field_widgets["code"].setPlainText("a = 1\nmsg.payload['result'] =")
    assert d.apply_changes() is None
    client.update_params.assert_not_called()
    assert "Line 2" in d.lbl_error.text()
    assert spec.get_param("code").value == "x = 1"  # nothing applied
    d.close()


# ---------------------------------------------------------------------------
# Webcam streaming loop: Trigger -> Camera -> Debug, Camera -> Trigger
# ---------------------------------------------------------------------------


class _FakeCapture:
    def __init__(self, *a, **k):
        import numpy as np

        self.released = False
        self.frames = 0
        self._np = np

    def isOpened(self):
        return not self.released

    def set(self, *a):
        return True

    def read(self):
        self.frames += 1
        return True, self._np.full((48, 64, 3), self.frames % 255, dtype=self._np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def fake_cv2(monkeypatch):
    import sys
    import types

    fake = types.SimpleNamespace(
        CAP_DSHOW=700, CAP_ANY=0, CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4, CAP_PROP_BUFFERSIZE=38,
        captures=[],
    )

    def _video_capture(*a, **k):
        cap = _FakeCapture()
        fake.captures.append(cap)
        return cap

    fake.VideoCapture = _video_capture
    monkeypatch.setitem(sys.modules, "cv2", fake)
    return fake


@pytest.mark.asyncio
async def test_camera_node_needs_input_and_outputs_shm_frame(fake_cv2):
    from AiTawan.builtin_nodes.camera_input import CameraInputNode
    from AiTawan.core.shm_manager import SharedMemoryManager

    cam = CameraInputNode("cam")
    assert cam.spec.inputs == 1 and cam.spec.outputs == 1
    try:
        out = await cam.process(NodeMessage(payload={"timestamp": "t"}))
        assert out.img == cam.shm_name
        assert out.payload["camera"]["frame_id"] == 1
        frame = SharedMemoryManager.read(out.img)
        assert frame.shape == (48, 64, 3)
    finally:
        cam.dispose()
    assert fake_cv2.captures[0].released


@pytest.mark.asyncio
async def test_trigger_camera_loop_streams_until_stop(fake_cv2):
    from AiTawan.builtin_nodes.camera_input import CameraInputNode
    from AiTawan.builtin_nodes.debug_node import DebugNode
    from AiTawan.builtin_nodes.trigger import TriggerNode

    engine = EngineScheduler()
    trig, cam, dbg = TriggerNode("trig"), CameraInputNode("cam"), DebugNode("dbg")
    for n in (trig, cam, dbg):
        engine.add_node(n)
    engine.add_edge("trig", "cam")
    engine.add_edge("cam", "dbg")
    engine.add_edge("cam", "trig")  # loop back -> continuous stream

    engine.activate()
    await asyncio.sleep(0.05)
    assert dbg.last_img is None, "Start Flow alone must not stream"

    engine.trigger_node("trig")  # one button press
    assert await _wait_for(lambda: cam._frame_id >= 10, timeout=3.0)
    assert dbg.last_img == cam.shm_name

    engine.halt()  # Stop Flow breaks the loop and releases the camera
    frames_at_stop = cam._frame_id
    await asyncio.sleep(0.2)
    assert cam._frame_id <= frames_at_stop + 1
    assert fake_cv2.captures[-1].released
    await engine.stop()
    engine.clear()


# ===========================================================================
# UI/UX refinements: toolbar, library tabs, deploy alert, start/stop toggle,
# port limits, loop wires, copy/paste/delete, icon registry, node origins
# ===========================================================================


def _scene_with(qapp, *specs):
    from PySide6.QtCore import QPointF

    from AiTawan.ui.canvas.canvas_scene import CanvasScene

    scene = CanvasScene()
    items = [
        scene.add_node_item(spec, QPointF(x, y))
        for spec, (x, y) in specs
    ]
    return scene, items


def _spec(ntype, inputs=1, outputs=1, name=None):
    return NodeSpec(node_type=ntype, name=name or ntype, inputs=inputs, outputs=outputs)


def test_input_port_accepts_only_one_wire(qapp):
    scene, (a, b, c) = _scene_with(
        qapp,
        (_spec("A"), (0, 0)),
        (_spec("B"), (0, 200)),
        (_spec("C"), (400, 0)),
    )
    rejected = []
    scene.connection_rejected.connect(rejected.append)

    e1 = scene.create_edge(a.output_ports[0], c.input_ports[0])
    assert e1 is not None
    e2 = scene.create_edge(b.output_ports[0], c.input_ports[0])
    assert e2 is None, "second wire into the same input must be refused"
    assert rejected and "only one" in rejected[0]
    assert len(c.input_ports[0].connected_edges) == 1

    # Outputs may fan out
    from PySide6.QtCore import QPointF

    d = scene.add_node_item(_spec("D"), QPointF(400, 200))
    assert scene.create_edge(a.output_ports[0], d.input_ports[0]) is not None
    assert len(a.output_ports[0].connected_edges) == 2


def test_loop_wires_are_routed_below_and_do_not_overlap(qapp):
    scene, (trig, cam, dbg) = _scene_with(
        qapp,
        (_spec("TriggerNode"), (0, 0)),
        (_spec("CameraInputNode"), (300, 0)),
        (_spec("DebugNode"), (600, 0)),
    )
    fwd = scene.create_edge(trig.output_ports[0], cam.input_ports[0])
    scene.create_edge(cam.output_ports[0], dbg.input_ports[0])
    loop1 = scene.create_edge(cam.output_ports[0], trig.input_ports[0])
    assert fwd is not None and loop1 is not None
    assert not fwd.is_loop and loop1.is_loop

    lowest_node_bottom = max(n.scenePos().y() + n.height for n in (trig, cam))
    assert loop1.path().boundingRect().bottom() > lowest_node_bottom + 10

    # A second loop gets its own lane (lower), so the two never overlap
    from PySide6.QtCore import QPointF

    other = scene.add_node_item(_spec("X"), QPointF(0, 0))
    loop2 = scene.create_edge(dbg.output_ports[0], other.input_ports[0])
    assert loop2 is not None and loop2.is_loop
    assert scene.loop_lane_of(loop1) != scene.loop_lane_of(loop2)
    assert abs(loop1.path().boundingRect().bottom() - loop2.path().boundingRect().bottom()) >= 10


def test_delete_copy_paste_duplicate(qapp):
    scene, (a, b) = _scene_with(qapp, (_spec("A"), (0, 0)), (_spec("B"), (300, 0)))
    scene.create_edge(a.output_ports[0], b.input_ports[0])

    a.setSelected(True)
    b.setSelected(True)
    assert scene.copy_selected() == 2
    pasted = scene.paste()
    assert len(pasted) == 2
    assert len(scene.nodes) == 4
    assert {n.node_id for n in pasted}.isdisjoint({a.node_id, b.node_id})
    assert len(scene.edges) == 2  # wire between the copies was recreated
    # QGraphicsScene.selectedItems() has no fixed order, so the pasted list may start with either copy
    copy_a = next(n for n in pasted if n.spec.name == a.spec.name)
    assert copy_a.pos().x() == pytest.approx(a.pos().x() + scene.PASTE_OFFSET)

    dup = scene.duplicate_selected()  # the pasted pair is selected
    assert len(dup) == 2 and len(scene.nodes) == 6

    # Delete selected wire only
    for it in scene.selectedItems():
        it.setSelected(False)
    scene.edges[0].setSelected(True)
    assert scene.delete_selected() == 1
    assert len(scene.edges) == 2

    # Delete a node removes its wires as well
    for it in scene.selectedItems():
        it.setSelected(False)
    dup[0].setSelected(True)
    scene.delete_selected()
    assert dup[0].node_id not in scene.nodes
    assert all(e.source_port.node is not dup[0] for e in scene.edges)


def test_canvas_changed_signal_fires_on_topology_changes(qapp):
    scene, (a, b) = _scene_with(qapp, (_spec("A"), (0, 0)), (_spec("B"), (300, 0)))
    fired = []
    scene.canvas_changed.connect(lambda: fired.append(1))
    e = scene.create_edge(a.output_ports[0], b.input_ports[0])
    scene.remove_edge_item(e)
    scene.remove_node_item(b)
    assert len(fired) == 3


def test_main_window_layout_toggle_and_deploy_alert(qapp):
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QDockWidget

    from AiTawan.ui.main_window import MainWindow

    win = MainWindow()
    real_client = win.client
    try:
        win.client = MagicMock()
        win.client.deploy_flow.return_value = {"status": "ok"}
        win.client.start_flow.return_value = {"status": "ok"}
        win.client.stop_flow.return_value = {"status": "ok"}

        # 1. Text-only menu bar / toolbar (no emoji icons in action texts)
        for act in win.toolbar.actions() + win.menuBar().actions():
            assert all(ord(ch) < 0x2190 for ch in act.text()), act.text()

        # 2. Library pinned + toggle
        assert win.library_dock.features() == QDockWidget.NoDockWidgetFeatures
        win.show()
        win.action_toggle_library.setChecked(False)
        assert not win.library_dock.isVisible()
        win.action_toggle_library.setChecked(True)
        assert win.library_dock.isVisible()

        # 3. Tabs
        assert [win.library_tabs.tabText(i).split(" ")[0] for i in range(2)] == [
            "Original",
            "Plugins",
        ]

        # 4. Deploy alert blinks when un-deployed changes exist
        assert not win.deploy_alert_active
        win.scene.add_node_item(_spec("TriggerNode", inputs=1), QPointF(0, 0))
        assert win.deploy_alert_active
        win.deploy_flow()
        assert not win.deploy_alert_active

        # 5. Start/Stop is ONE toggle
        win.action_start.trigger()
        assert win.action_start.text() == "Off" and win.action_start.isChecked()
        win.action_start.trigger()
        assert win.action_start.text() == "On" and not win.action_start.isChecked()
        win.client.stop_flow.assert_called_once()

        # Failed start keeps "On"
        win.client.start_flow.return_value = {"status": "error", "error": "x"}
        win.action_start.trigger()
        assert win.action_start.text() == "On" and not win.action_start.isChecked()
    finally:
        win.close()
        real_client.stop()


def test_library_tabs_split_builtin_and_plugins(qapp):
    from AiTawan.ui.main_window import MainWindow

    win = MainWindow()
    real_client = win.client
    try:
        win.client = MagicMock()
        win.client.get_available_nodes.return_value = {
            "status": "ok",
            "nodes": [
                {"node_type": "TriggerNode", "name": "Trigger", "origin": "builtin", "inputs": 1},
                {"node_type": "MyPluginNode", "name": "My Plugin", "category": "Plugins",
                 "origin": "plugin"},
            ],
        }
        assert win.plugin_tree.node_count() == 0
        win.refresh_library_from_engine()
        assert win.plugin_tree.node_count() == 1
        assert win.library_tabs.tabText(1) == "Plugins (1)"
        assert win.library_tree.node_count() == 1  # built-ins come from the Engine too

        # The library is rebuilt, not merged: a plugin the Engine no longer reports disappears
        win.client.get_available_nodes.return_value = {
            "status": "ok",
            "nodes": [{"node_type": "TriggerNode", "name": "Trigger", "origin": "builtin", "inputs": 1}],
        }
        win.refresh_library_from_engine()
        assert win.plugin_tree.node_count() == 0 and win.library_tree.node_count() == 1
    finally:
        win.close()
        real_client.stop()


def test_icon_registry_lookup_order(qapp, tmp_path):
    from PySide6.QtGui import QColor, QPixmap

    from AiTawan.ui.icon_registry import IconRegistry

    builtin_dir, plugin_dir = tmp_path / "builtin", tmp_path / "plugins"
    builtin_dir.mkdir()
    plugin_dir.mkdir()
    reg = IconRegistry()
    reg.node_dirs = [builtin_dir]

    pix = QPixmap(8, 8)
    pix.fill(QColor("red"))
    pix.save(str(builtin_dir / "SameNode.png"))
    pix.save(str(plugin_dir / "SameNode.png"))
    pix.save(str(tmp_path / "explicit.png"))

    assert reg.find_node_icon_path("SameNode") == builtin_dir / "SameNode.png"
    reg.add_node_icon_dir(plugin_dir)  # plugin folder wins over built-in
    assert reg.find_node_icon_path("SameNode") == plugin_dir / "SameNode.png"
    reg.set_explicit_icon("SameNode", str(tmp_path / "explicit.png"))
    assert reg.find_node_icon_path("SameNode") == tmp_path / "explicit.png"
    assert reg.find_node_icon_path("Unknown") is None
    # The display name is NOT used
    assert reg.find_node_icon_path("Same Node") is None


def test_gear_icon_ships_with_app(qapp):
    from AiTawan.ui.icon_registry import icon_registry

    assert icon_registry.find_ui_icon_path("gear") is not None


def test_registry_reports_origin_and_plugin_icon(tmp_path):
    from AiTawan.core.node_registry import NodeRegistry

    class PluginNode(BaseNode):
        @classmethod
        def define_spec(cls):
            return NodeSpec(node_type="PluginNodeX", name="Plugin X", icon="icons/custom.svg")

        async def process(self, msg):
            return msg

    (tmp_path / "icons").mkdir()
    (tmp_path / "icons" / "custom.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")

    reg = NodeRegistry()
    reg.register(PluginNode, origin="plugin", source_dir=tmp_path)
    described = {d["node_type"]: d for d in reg.describe_all()}
    assert described["TriggerNode"]["origin"] == "builtin"
    assert described["PluginNodeX"]["origin"] == "plugin"
    assert described["PluginNodeX"]["icon"].endswith("custom.svg")



# ===========================================================================
# Round 6: node display, On/Off, 75% bars, double-click, contextual Ctrl+C,
# Debug node ports & image fit, AutoTrigger input, icons next to node code
# ===========================================================================


def test_auto_trigger_accepts_input_and_passes_through():
    import asyncio as _a

    from AiTawan.builtin_nodes.auto_trigger import AutoTriggerNode

    node = AutoTriggerNode("a")
    assert node.spec.inputs == 1
    out = _a.run(node.process(NodeMessage(payload={"camera": 1}, img="shm_x")))
    assert out.img == "shm_x" and out.payload["camera"] == 1
    assert out.payload["source"] == "AutoTrigger"


def test_top_bars_are_75_percent(qapp):
    from AiTawan.ui.main_window import MainWindow

    win = MainWindow()
    real_client = win.client
    try:
        floors = {"menu": 18, "toolbar": 20}
        for key, (natural, compact) in win._top_bar_heights.items():
            assert compact == max(floors[key], round(natural * 0.75))
        assert win.menuBar().maximumHeight() == win._top_bar_heights["menu"][1]
        assert win.toolbar.maximumHeight() == win._top_bar_heights["toolbar"][1]
        assert win.action_start.text() == "On"
    finally:
        win.close()
        real_client.stop()


def test_debug_ports_stay_at_top_on_resize(qapp):
    from AiTawan.ui.canvas.node_item import NodeGraphicsItem

    dbg = NodeGraphicsItem("d", NodeSpec(node_type="DebugNode", name="Debug"))
    y_in, y_out = dbg.input_ports[0].pos().y(), dbg.output_ports[0].pos().y()
    assert y_in == pytest.approx(dbg.DEBUG_PORT_Y) and y_out == pytest.approx(dbg.DEBUG_PORT_Y)
    dbg.set_size(500, 480)
    assert dbg.input_ports[0].pos().y() == pytest.approx(y_in)
    assert dbg.output_ports[0].pos().y() == pytest.approx(y_out)
    assert dbg.output_ports[0].pos().x() == pytest.approx(500)


def test_debug_large_image_is_scaled_to_fit(qapp):
    from PySide6.QtGui import QColor, QPixmap
    from PySide6.QtWidgets import QGraphicsItem

    from AiTawan.ui.canvas.node_item import NodeGraphicsItem

    dbg = NodeGraphicsItem("d", NodeSpec(node_type="DebugNode", name="Debug"))
    big = QPixmap(1920, 1080)
    big.fill(QColor("blue"))
    dbg.debug_pixmap = big
    dbg._update_debug_image_display()
    shown = dbg._debug_img_label.pixmap()
    w, h = dbg._debug_image_area()
    assert shown.width() <= w and shown.height() <= h
    assert shown.width() < dbg.width and shown.height() < dbg.height
    assert dbg.flags() & QGraphicsItem.ItemClipsChildrenToShape


def test_double_click_node_opens_settings(qapp):
    from unittest.mock import patch

    from PySide6.QtCore import QPointF

    scene, (node,) = _scene_with(qapp, (_spec("PlainNode"), (0, 0)))
    event = MagicMock()
    event.button.return_value = __import__("PySide6.QtCore", fromlist=["Qt"]).Qt.LeftButton
    event.scenePos.return_value = QPointF(90, 14)  # header
    with patch.object(type(node), "open_settings") as opened:
        scene.mouseDoubleClickEvent(event)
        opened.assert_called_once()


def test_ctrl_c_is_contextual(qapp):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QGuiApplication

    from AiTawan.ui.main_window import MainWindow

    win = MainWindow()
    real_client = win.client
    try:
        win.show()
        node = win.scene.add_node_item(_spec("PlainNode"), QPointF(0, 0))
        node.setSelected(True)

        # Canvas focused -> copies nodes
        win.view.setFocus()
        qapp.processEvents()
        win._copy()
        mime = QGuiApplication.clipboard().mimeData()
        assert mime.hasFormat(win.scene.CLIPBOARD_MIME)

        # A text field focused -> copies TEXT, not nodes
        from PySide6.QtWidgets import QLineEdit

        edit = QLineEdit("hello world", win)
        edit.show()
        edit.setFocus()
        edit.selectAll()
        qapp.processEvents()
        if QApplication_focus() is edit:
            win._copy()
            assert QGuiApplication.clipboard().text() == "hello world"
            assert not QGuiApplication.clipboard().mimeData().hasFormat(win.scene.CLIPBOARD_MIME)
    finally:
        win.close()
        real_client.stop()


def QApplication_focus():
    from PySide6.QtWidgets import QApplication

    return QApplication.focusWidget()


def test_builtin_icons_resolve_from_builtin_nodes_folder(tmp_path, monkeypatch):
    from AiTawan.core.node_registry import NodeRegistry

    import AiTawan.builtin_nodes as pkg
    from pathlib import Path

    reg = NodeRegistry()
    icon = Path(pkg.__file__).resolve().parent / "DelayNode.svg"
    created = not icon.exists()
    if created:
        icon.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
    try:
        described = {d["node_type"]: d for d in reg.describe_all()}
        assert described["DelayNode"]["icon"] == str(icon)
        assert "icon" not in described["TriggerNode"] or not described["TriggerNode"]["icon"]
    finally:
        if created:
            icon.unlink()
