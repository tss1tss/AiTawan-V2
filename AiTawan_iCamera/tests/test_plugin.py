"""The iCamera box (plugin/icamera) inside AiTawan Platform's SDK, talking to a FrameService in this process.

Needs the platform source (AiTawan): ../AiTawan_Platform/src or AITAWAN_PLATFORM_SRC; skipped otherwise.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import os
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import ROOT, mono_frame

PLATFORM_SRC = Path(os.environ.get("AITAWAN_PLATFORM_SRC", ROOT.parent / "AiTawan_Platform" / "src"))
PLUGIN_DIR = ROOT / "plugin" / "icamera"


def fake_sdk_dir(monkeypatch):
    import tempfile

    return Path(tempfile.mkdtemp())


@pytest.fixture
def plugin(fake_sdk, monkeypatch):
    if not (PLATFORM_SRC / "AiTawan").is_dir():
        pytest.skip(f"AiTawan Platform source not found at {PLATFORM_SRC}")
    pytest.importorskip("cv2")
    if str(PLATFORM_SRC) not in sys.path:
        sys.path.insert(0, str(PLATFORM_SRC))
    name = "aitawan_plugins_test_icamera"
    spec = importlib.util.spec_from_loader(name, loader=None, is_package=True)
    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(PLUGIN_DIR)]
    monkeypatch.setitem(sys.modules, name, pkg)
    nodes = importlib.import_module(f"{name}.nodes")
    link = importlib.import_module(f"{name}.link")

    from icamera.manager import CameraManager
    from icamera.server import FrameService

    hik, sdk = fake_sdk
    sdk.MvCamera.devices = [(1, "SN1", "MV-CA013")]
    holder = {}
    from icamera.camera_ids import CameraIds

    ids = CameraIds(fake_sdk_dir(monkeypatch) / "camera_ids.json")
    ids.set("SN1", "CAM1")
    service = FrameService(lambda: holder["m"].sessions(), ids)
    manager = CameraManager(on_closed=service.drop_camera)
    holder["m"] = manager
    manager.enumerate()

    def fake_request(self, req, timeout_ms):          # in-process transport instead of ZMQ
        if getattr(self, "dead", False):
            raise link.LinkError("no answer from iCamera")
        return service.handle(req)

    monkeypatch.setattr(link.ICameraClient, "request", fake_request)
    yield nodes, manager, service, sdk
    manager.close_all()
    service.close()
    for m in [k for k in sys.modules if k.startswith(name)]:
        sys.modules.pop(m, None)


def test_box_spec_and_manifest(plugin):
    import json

    nodes, *_ = plugin
    spec = nodes.ICameraNode.define_spec()
    assert spec.node_type == "ICameraNode" and [p.name for p in spec.params] == ["camera", "timeout_ms", "port"]
    manifest = json.loads((PLUGIN_DIR / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["nodes"] == ["ICameraNode"] and (PLUGIN_DIR / "icons" / "ICameraNode.svg").is_file()


def test_box_gets_one_frame_per_message(plugin):
    from AiTawan.sdk import NodeMessage, NodeUserError, images

    nodes, manager, _service, sdk = plugin
    node = nodes.ICameraNode("cam1")
    try:
        with pytest.raises(NodeUserError, match="no camera is open in iCamera"):
            asyncio.run(node.process(NodeMessage()))
        manager.open("SN1").set_trigger("Software")
        sdk.MvCamera.trigger_frame = mono_frame(sdk, 5, 4, 77)
        node.update_params({"camera": "cam1"})                 # our camera ID (any case)
        out = asyncio.run(node.process(NodeMessage()))
        frame = images.read(out.img)
        assert frame.shape == (4, 5, 3) and int(frame[0, 0, 0]) == 77
        assert out.payload["camera"]["serial"] == "SN1" and out.payload["camera"]["id"] == "CAM1"
        assert out.payload["camera"]["seq"] == 1
        node.update_params({"camera": "SN1"})                  # the serial works too
        out = asyncio.run(node.process(NodeMessage()))
        assert out.payload["camera"]["seq"] == 2
        sdk.MvCamera.trigger_frame = None                       # trigger lost: timeout error
        node.update_params({"timeout_ms": 150})
        t0 = time.monotonic()
        with pytest.raises(NodeUserError, match="no frame from camera SN1 within 150 ms"):
            asyncio.run(node.process(NodeMessage()))
        assert time.monotonic() - t0 < 1.0
        node._get_client(5590).dead = True
        with pytest.raises(NodeUserError, match="iCamera is not running on port 5590"):
            asyncio.run(node.process(NodeMessage()))
    finally:
        node.dispose()


def test_box_hardware_trigger_waits_until_stop_flow(plugin):
    from AiTawan.sdk import NodeMessage

    nodes, manager, _service, _sdk = plugin
    manager.open("SN1").set_trigger("Line0")
    node = nodes.ICameraNode("cam2")
    node.update_params({"timeout_ms": 0})
    try:
        threading.Timer(0.3, node.on_flow_halted).start()
        t0 = time.monotonic()
        assert asyncio.run(node.process(NodeMessage())) is None
        assert 0.25 < time.monotonic() - t0 < 1.5
    finally:
        node.dispose()


def test_box_loop_gets_frames_taken_while_busy(plugin):
    """Free-run loop: the second message gets the frame that came meanwhile at once (camera frame rate)."""
    from AiTawan.sdk import NodeMessage, images

    nodes, manager, _service, sdk = plugin
    session = manager.open("SN1")
    node = nodes.ICameraNode("cam3")
    node.update_params({"camera": "CAM1"})
    try:
        threading.Timer(0.05, lambda: sdk.MvCamera.frames.append(mono_frame(sdk, 5, 4, 1))).start()
        out = asyncio.run(node.process(NodeMessage()))                 # first: the next frame
        assert out.payload["camera"]["seq"] == 1
        sdk.MvCamera.frames.append(mono_frame(sdk, 5, 4, 2))          # arrives while the flow is busy
        end = time.monotonic() + 1
        while session.latest()[0] < 2 and time.monotonic() < end:
            time.sleep(0.005)
        t0 = time.monotonic()
        out = asyncio.run(node.process(NodeMessage()))
        assert out.payload["camera"]["seq"] == 2 and time.monotonic() - t0 < 0.1
        assert int(images.read(out.img)[0, 0, 0]) == 2
        node.on_flow_halted()                                          # after Stop Flow: next frame again
        node.update_params({"timeout_ms": 100})
        with pytest.raises(Exception, match="no frame"):
            asyncio.run(node.process(NodeMessage()))
    finally:
        node.dispose()
