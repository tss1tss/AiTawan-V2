"""CameraSession / CameraManager: grab thread, platform waits, triggers, disconnect."""

from __future__ import annotations

import threading
import time

import pytest
from conftest import mono_frame

pytest.importorskip("cv2")


def _manager(hik, sdk):
    from icamera.manager import CameraManager

    sdk.MvCamera.devices = [(1, "SN1", "MV-CA013")]
    m = CameraManager()
    m.enumerate()
    return m


def _wait(cond, seconds=2.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


def test_live_frames_and_transform(fake_sdk):
    hik, sdk = fake_sdk
    m = _manager(hik, sdk)
    s = m.open("SN1")
    try:
        assert s.grabbing and m.open("SN1") is s                          # opening twice = same session
        s.transform.flip_h = True
        frame = (2, 1, sdk.px.PixelType_Gvsp_Mono8, bytes([1, 2]))
        sdk.MvCamera.frames.append(frame)
        assert _wait(lambda: s.latest()[0] == 1)
        seq, img, info = s.latest()
        assert img[0, :, 0].tolist() == [2, 1] and info["serial"] == "SN1"   # flipped
    finally:
        m.close_all()
    assert not s.grabbing and ("DestroyHandle",) in sdk.MvCamera.calls


def test_wait_new_free_run_returns_a_later_frame(fake_sdk):
    hik, sdk = fake_sdk
    m = _manager(hik, sdk)
    s = m.open("SN1")
    try:
        sdk.MvCamera.frames.append(mono_frame(sdk, value=1))
        assert _wait(lambda: s.latest()[0] == 1)
        status, after, img, _ = s.wait_new(None, 30)                     # old frame 1 is not returned
        assert status == "waiting" and after == 1
        threading.Timer(0.05, lambda: sdk.MvCamera.frames.append(mono_frame(sdk, value=2))).start()
        status, seq, img, _ = s.wait_new(after, 1000)
        assert status == "ok" and seq == 2 and int(img[0, 0, 0]) == 2
    finally:
        m.close_all()


def test_wait_new_software_trigger(fake_sdk):
    hik, sdk = fake_sdk
    m = _manager(hik, sdk)
    s = m.open("SN1")
    try:
        s.set_trigger("Software")
        assert s.trigger == "Software"
        sdk.MvCamera.trigger_frame = mono_frame(sdk, value=7)
        status, seq, img, _ = s.wait_new(None, 1000)
        assert status == "ok" and int(img[0, 0, 0]) == 7
        assert sdk.MvCamera.calls.count(("Command", "TriggerSoftware")) == 1
        s.set_trigger("Line0")
        status, after, _img, _ = s.wait_new(None, 30)                    # hardware: no pulse -> waiting
        assert status == "waiting" and sdk.MvCamera.calls.count(("Command", "TriggerSoftware")) == 1
        with pytest.raises(hik.CameraError):
            s.set_trigger("Line9")
        assert s.trigger == "Line0"                                      # read back after a refused value
    finally:
        m.close_all()


def test_stop_disconnect_and_restart(fake_sdk):
    hik, sdk = fake_sdk
    closed = []
    m = _manager(hik, sdk)
    m.on_closed = closed.append
    s = m.open("SN1")
    s.restart_after(s.camera.set_enum, "PixelFormat", "BayerRG8")
    calls = sdk.MvCamera.calls
    i = calls.index(("SetEnum", "PixelFormat", "BayerRG8"))
    assert ("StopGrabbing",) in calls[:i] and ("StartGrabbing",) in calls[i:] and s.grabbing
    s.stop()
    assert s.wait_new(None, 10)[0] == "stopped"
    s.start()
    sdk.MvCamera.connected = False                                       # cable unplugged
    assert _wait(lambda: not s.grabbing)
    assert "disconnected" in s.error and s.wait_new(None, 10)[0] == "stopped"
    m.close("SN1")
    assert closed == ["SN1"] and m.get("SN1") is None


def test_open_unknown_camera(fake_sdk):
    hik, sdk = fake_sdk
    m = _manager(hik, sdk)
    with pytest.raises(hik.CameraError, match="SN9 not found"):
        m.open("SN9")


def test_wait_new_with_last_delivers_frames_taken_meanwhile(fake_sdk):
    """A looping box: a frame that came while the box was busy is returned at once (no extra frame wait)."""
    hik, sdk = fake_sdk
    m = _manager(hik, sdk)
    s = m.open("SN1")
    try:
        sdk.MvCamera.frames.extend([mono_frame(sdk, value=1), mono_frame(sdk, value=2)])
        assert _wait(lambda: s.latest()[0] == 2)
        t0 = time.monotonic()
        status, seq, img, _ = s.wait_new(None, 1000, last=1)          # box got frame 1, frame 2 is new
        assert status == "ok" and seq == 2 and time.monotonic() - t0 < 0.05
        status, after, _img, _ = s.wait_new(None, 30, last=2)         # nothing newer yet
        assert status == "waiting" and after == 2
        status, after, _img, _ = s.wait_new(None, 30, last=99)        # iCamera restarted: next frame
        assert status == "waiting" and after == 2
        s.set_trigger("Software")                                     # software: always a new triggered frame
        sdk.MvCamera.trigger_frame = mono_frame(sdk, value=9)
        status, seq, img, _ = s.wait_new(None, 1000, last=0)
        assert status == "ok" and int(img[0, 0, 0]) == 9
    finally:
        m.close_all()
