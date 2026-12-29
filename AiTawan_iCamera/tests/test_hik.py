"""icamera.hik with the fake MvImport (conftest.py)."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import mono_frame

cv2 = pytest.importorskip("cv2")


def test_load_sdk_not_found(tmp_path, monkeypatch):
    from icamera import hik

    monkeypatch.setattr(hik, "_SDK", None)
    monkeypatch.delenv("AITAWAN_MVIMPORT", raising=False)
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "pf86"))     # never find the real MVS of this PC
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "pf"))
    monkeypatch.setattr("sys.argv", [str(tmp_path / "app.py")])
    with pytest.raises(hik.CameraError, match="MvImport.*not found"):
        hik.load_sdk(str(tmp_path / "nothing"))


def test_load_sdk_initialises_once(fake_sdk):
    hik, sdk = fake_sdk
    assert hik.load_sdk() is sdk                                         # cached


def _mosaic(pattern: str, bgr: tuple[int, int, int], size: int = 8) -> np.ndarray:
    """Bayer mosaic (GenICam naming: first two letters = row 0, columns 0 and 1) of a flat colour."""
    b, g, r = bgr
    value = {"R": r, "G": g, "B": b}
    rows = [pattern[0:2], pattern[2:4]]
    img = np.zeros((size, size), np.uint8)
    for y in range(size):
        for x in range(size):
            img[y, x] = value[rows[y % 2][x % 2]]
    return img


@pytest.mark.parametrize("name,pattern", [("BayerRG8", "RGGB"), ("BayerGR8", "GRBG"), ("BayerGB8", "GBRG"),
                                          ("BayerBG8", "BGGR")])
def test_bayer_colours(fake_sdk, name, pattern):
    """A red scene stays red (BGR order) for every Bayer pattern."""
    hik, sdk = fake_sdk
    raw = _mosaic(pattern, (10, 20, 200))
    out = hik.to_bgr(sdk, raw.ravel(), 8, 8, getattr(sdk.px, f"PixelType_Gvsp_{name}"))
    b, g, r = out[4, 4].tolist()
    assert r > 150 and b < 50 and g < 50, (name, out[4, 4])


def test_to_bgr_formats(fake_sdk):
    hik, sdk = fake_sdk
    px = sdk.px
    mono = np.arange(12, dtype=np.uint8)
    out = hik.to_bgr(sdk, mono, 4, 3, px.PixelType_Gvsp_Mono8)
    assert out.shape == (3, 4, 3) and (out[..., 2] == mono.reshape(3, 4)).all()
    rgb = np.array([10, 20, 30], np.uint8)
    assert hik.to_bgr(sdk, rgb, 1, 1, px.PixelType_Gvsp_RGB8_Packed)[0, 0].tolist() == [30, 20, 10]
    bgr = hik.to_bgr(sdk, rgb, 1, 1, px.PixelType_Gvsp_BGR8_Packed)
    assert bgr[0, 0].tolist() == [10, 20, 30] and not np.shares_memory(bgr, rgb)      # always a copy
    with pytest.raises(hik.CameraError, match="not supported"):
        hik.to_bgr(sdk, mono, 4, 3, 0x01100003)                           # Mono10
    with pytest.raises(hik.CameraError, match="too short"):
        hik.to_bgr(sdk, mono[:5], 4, 3, px.PixelType_Gvsp_Mono8)


def _open(hik, sdk, layer=4, serial="SN2"):
    sdk.MvCamera.devices = [(1, "SN1", "MV-CA013"), (4, "SN2", "MV-CS050")]
    dev = next(d for d in hik.enumerate_devices(sdk) if d.serial == serial)
    cam = hik.HikCamera(sdk, dev)
    cam.open()
    return cam


def test_enumerate_open_params(fake_sdk):
    hik, sdk = fake_sdk
    sdk.MvCamera.devices = [(1, "SN1", "MV-CA013"), (4, "SN2", "MV-CS050")]
    devs = hik.enumerate_devices(sdk)
    assert [(d.serial, d.model, d.interface) for d in devs] == [("SN1", "MV-CA013", "GigE"),
                                                                ("SN2", "MV-CS050", "USB3")]
    sdk.MvCamera.devices = []
    hik.enumerate_devices(sdk)                         # the SDK list changes; our copies must not
    assert devs[1].serial == "SN2"
    cam = hik.HikCamera(sdk, devs[0])
    cam.open()
    calls = sdk.MvCamera.calls
    assert ("SetInt", "GevSCPSPacketSize", 1500) in calls and ("GrabStrategy", 1) in calls
    p = cam.read_params()
    assert p["pixel_formats"] == ["Mono8", "BayerRG8", "RGB8Packed"] and p["pixel_format"] == "Mono8"
    assert p["TriggerMode"] == "Off" and p["Width"][0] == 640 and p["ExposureTime"][0] == 10000.0
    assert cam.set_roi(13, 0, 1001, 600) == (8, 0, 1000, 600)              # aligned to the 8-pixel step
    cam.set_trigger("Line1")
    assert sdk.MvCamera.state["TriggerMode"] == "On" and sdk.MvCamera.state["TriggerSource"] == "Line1"
    cam.set_trigger("Off")
    assert sdk.MvCamera.state["TriggerMode"] == "Off"
    with pytest.raises(hik.CameraError, match="unknown trigger"):
        cam.set_trigger("Line9")
    with pytest.raises(hik.CameraError, match="set PixelFormat = Mono12"):
        cam.set_enum("PixelFormat", "Mono12")
    cam.save_user_set()
    assert ("Command", "UserSetSave") in calls and sdk.MvCamera.state["UserSetDefault"] == "UserSet1"
    cam.close()
    assert ("CloseDevice",) in calls and ("DestroyHandle",) in calls


def test_open_failure_releases_handle(fake_sdk):
    hik, sdk = fake_sdk
    sdk.MvCamera.open_ret = sdk.e.MV_E_ACCESS_DENIED
    with pytest.raises(hik.CameraError, match="another program"):
        _open(hik, sdk)
    assert ("DestroyHandle",) in sdk.MvCamera.calls


def test_read_frame(fake_sdk):
    hik, sdk = fake_sdk
    cam = _open(hik, sdk)
    cam.start()
    assert cam.read_frame(5) is None                                       # no frame yet
    sdk.MvCamera.frames = [mono_frame(sdk, 4, 3, 9), (2, 2, 0x01100003, bytes(8))]
    img, info = cam.read_frame(5)
    assert img.shape == (3, 4, 3) and int(img[0, 0, 0]) == 9 and info["serial"] == "SN2"
    frees = sdk.MvCamera.calls.count(("FreeImageBuffer",))
    with pytest.raises(hik.CameraError, match="not supported"):
        cam.read_frame(5)
    assert sdk.MvCamera.calls.count(("FreeImageBuffer",)) == frees + 1     # buffer returned even on error
    sdk.MvCamera.connected = False
    with pytest.raises(hik.CameraError, match="disconnected"):
        cam.read_frame(5)
    cam.close()
