"""Platform link: frame ring (writer) <-> plugin reader, FrameService requests, ZMQ server + client."""

from __future__ import annotations

import importlib.util
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import ROOT, mono_frame

PLUGIN_DIR = ROOT / "plugin" / "icamera"


def load_link():
    """The plugin's link.py on its own (it imports nothing from the platform)."""
    spec = importlib.util.spec_from_file_location("icamera_plugin_link", PLUGIN_DIR / "link.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_layout_is_the_same_in_icamera_and_plugin():
    from icamera import frame_ring as fr

    link = load_link()
    for name in ("MAGIC", "LAYOUT", "HEADER_SIZE", "SEQ_OFFSET"):
        assert getattr(fr, name) == getattr(link, name), name
    assert fr.HEADER.format == link.HEADER.format


def test_ring_roundtrip_seqlock_and_resize():
    from icamera.frame_ring import FrameRing

    link = load_link()
    ring = FrameRing("SN-ring", slots=2)
    client = link.ICameraClient(free_port())
    try:
        img = (np.arange(4 * 5 * 3) % 251).astype(np.uint8).reshape(4, 5, 3)
        r1 = ring.write(1, img)
        assert r1["shape"] == [4, 5, 3] and r1["seq"] == 1
        got = client.read_frame(r1)
        assert got is not None and (got == img).all()
        r2 = ring.write(2, img)
        ring.write(3, img + 1)                                  # slot of r1 re-used
        assert client.read_frame(r1) is None                    # detected, caller asks again
        assert (client.read_frame(r2) == img).all()
        big = np.zeros((40, 50, 3), np.uint8)
        r4 = ring.write(4, big)                                 # bigger: a new block with a new name
        assert r4["shm"] != r2["shm"] and client.read_frame(r4).shape == (40, 50, 3)
        assert client.read_frame({"shm": "aitawan_icam_gone_0_1", "seq": 1}) is None
    finally:
        client.close()
        ring.close()


def _service(fake_sdk, serials=("SN1",), ids=None):
    from icamera.manager import CameraManager
    from icamera.server import FrameService

    hik, sdk = fake_sdk
    sdk.MvCamera.devices = [(1, s, "MV-CA013") for s in serials]
    holder = {}
    service = FrameService(lambda: holder["m"].sessions(), ids)
    m = CameraManager(on_closed=service.drop_camera)
    holder["m"] = m
    m.enumerate()
    return service, m, sdk


def test_service_requests(fake_sdk, tmp_path):
    pytest.importorskip("cv2")
    from icamera.camera_ids import CameraIds

    link = load_link()
    ids = CameraIds(tmp_path / "ids.json")
    ids.set("SN1", "CAM1")
    service, m, sdk = _service(fake_sdk, ("SN1", "SN2"), ids)
    client = link.ICameraClient(free_port())
    try:
        assert service.handle({"cmd": "hello"})["protocol"] == 1
        assert service.handle({"cmd": "nope"})["code"] == "bad_request"
        assert service.handle([1])["code"] == "bad_request"
        assert service.handle({"cmd": "grab", "serial": "SN1", "wait_ms": "x"})["code"] == "bad_request"
        r = service.handle({"cmd": "grab", "camera": "CAM1"})
        assert r["code"] == "not_open" and "CAM1 (serial SN1) is not open in iCamera" in r["error"]
        s1 = m.open("SN1")
        r = service.handle({"cmd": "list"})
        cam = r["cameras"][0]
        assert (cam["id"], cam["serial"], cam["trigger"]) == ("CAM1", "SN1", "Off")
        s1.set_trigger("Software")
        sdk.MvCamera.trigger_frame = mono_frame(sdk, 6, 2, 42)
        r = service.handle({"cmd": "grab", "serial": "", "wait_ms": 1000})   # "" = the only open camera
        assert r["ok"] and r["info"]["serial"] == "SN1" and r["info"]["id"] == "CAM1"
        img = client.read_frame(r)
        assert img.shape == (2, 6, 3) and int(img[0, 0, 0]) == 42
        s1.set_trigger("Line0")
        r = service.handle({"cmd": "grab", "camera": "cam1", "wait_ms": 20})      # ID, any case
        assert r == {"ok": False, "code": "waiting", "after": 1}
        sdk.MvCamera.frames.append(mono_frame(sdk, 6, 2, 43))               # the pulse
        r = service.handle({"cmd": "grab", "serial": "SN1", "wait_ms": 1000, "after": r["after"]})
        assert r["ok"] and int(client.read_frame(r)[0, 0, 0]) == 43
        m.open("SN2")
        assert service.handle({"cmd": "grab", "serial": ""})["code"] == "not_open"   # two open: serial needed
        s1.stop()
        r = service.handle({"cmd": "grab", "camera": "SN1"})                       # serial still works
        assert r["code"] == "stopped" and "press Start" in r["error"]
        m.close("SN1")
        assert "SN1" not in service._rings                                          # shared memory freed
    finally:
        client.close()
        m.close_all()
        service.close()


def test_zmq_server_and_client(fake_sdk):
    pytest.importorskip("zmq")
    pytest.importorskip("cv2")
    from icamera.server import FrameServer, ServerError

    link = load_link()
    service, m, sdk = _service(fake_sdk)
    port = free_port()
    server = FrameServer(service, port=port)
    server.start()
    client = link.ICameraClient(port)
    try:
        with pytest.raises(ServerError, match="already running"):
            FrameServer(service, port=port).start()
        assert client.request({"cmd": "hello"}, 2000)["app"] == "iCamera"
        m.open("SN1").set_trigger("Line0")
        # a box waiting for a hardware pulse must not block the other requests
        results = {}
        t = threading.Thread(target=lambda: results.setdefault(
            "wait", link.ICameraClient(port).request({"cmd": "grab", "serial": "SN1", "wait_ms": 600}, 3000)))
        t.start()
        time.sleep(0.05)
        t0 = time.monotonic()
        assert client.request({"cmd": "list"}, 2000)["ok"]
        assert time.monotonic() - t0 < 0.4
        t.join()
        assert results["wait"]["code"] == "waiting"
    finally:
        client.close()
        server.stop()
        m.close_all()
        service.close()
    dead = link.ICameraClient(free_port())
    with pytest.raises(link.LinkError, match="no answer"):
        dead.request({"cmd": "hello"}, 200)
    dead.close()
