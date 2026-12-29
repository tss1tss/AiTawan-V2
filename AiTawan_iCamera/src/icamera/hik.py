"""Hikrobot cameras through the MVS SDK Python wrapper ("MvImport") - checked, thread-friendly layer.

What comes from Hikrobot (NOT part of iCamera, installed on the PC by the MVS / MVS Runtime installer):
    MvCameraControl.dll   the camera runtime          (C:\\Program Files (x86)\\Common Files\\MVS\\Runtime\\Win64_x64)
    MvImport\\*.py         the Python wrapper           (MVS: Development\\Samples\\Python\\MvImport)

``load_sdk`` finds the wrapper (see ``mvimport_candidates``), never edits it, and calls ``MV_CC_Initialize`` once
(required by SDK 4.x). The DLL is found by Windows through PATH, which the MVS installer sets; iCamera only adds the
runtime folder of ``MVCAM_COMMON_RUNENV`` (also set by the installer) in front of PATH when that folder exists.

Images leave this module as BGR ``numpy.ndarray`` COPIES (OpenCV / AiTawan Platform convention); the SDK buffer is
always given back with ``MV_CC_FreeImageBuffer`` in a ``finally``.
"""

from __future__ import annotations

import importlib
import os
import sys
import threading
from ctypes import POINTER, c_ubyte, cast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

WRAPPER_FILE = "MvCameraControl_class.py"
TRIGGER_SOURCES = ("Software", "Line0", "Line1", "Line2")
SUPPORTED_PIXELS = ("Mono8", "BayerGR8", "BayerRG8", "BayerGB8", "BayerBG8", "RGB8_Packed", "BGR8_Packed")


class CameraError(Exception):
    """Readable error for the user."""


def hex_code(ret: int) -> str:
    return f"0x{int(ret) & 0xFFFFFFFF:08X}"


# --------------------------------------------------------------------------------------------------------------
# SDK loading
# --------------------------------------------------------------------------------------------------------------
_SDK: Optional[SimpleNamespace] = None
_SDK_LOCK = threading.Lock()


def mvimport_candidates(explicit: str = "") -> list[Path]:
    """Folders searched for the MVS Python wrapper, in order."""
    out: list[Path] = []
    for raw in (explicit, os.environ.get("AITAWAN_MVIMPORT", "")):
        if raw:
            out.append(Path(raw))
    app_dir = Path(sys.executable if getattr(sys, "frozen", False) else sys.argv[0] or ".").resolve().parent
    out.append(app_dir / "MvImport")
    for env in ("ProgramFiles(x86)", "ProgramFiles"):
        base = os.environ.get(env)
        if base:
            out.append(Path(base) / "MVS" / "Development" / "Samples" / "Python" / "MvImport")
    return out


def _add_runtime_to_path() -> None:
    root = os.environ.get("MVCAM_COMMON_RUNENV", "")
    if not root or sys.platform != "win32":
        return
    runtime = Path(root) / ("Win64_x64" if sys.maxsize > 2**32 else "Win32_i86")
    if runtime.is_dir() and str(runtime) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(runtime) + os.pathsep + os.environ.get("PATH", "")


def load_sdk(mvimport_dir: str = "") -> SimpleNamespace:
    """Import the MVS wrapper once per process and initialise the SDK."""
    global _SDK
    with _SDK_LOCK:
        if _SDK is not None:
            return _SDK
        folder = next((p for p in mvimport_candidates(mvimport_dir) if (p / WRAPPER_FILE).is_file()), None)
        if folder is None:
            tried = "\n  ".join(str(p) for p in mvimport_candidates(mvimport_dir))
            raise CameraError("Hikrobot MVS Python wrapper (MvImport) not found. Install Hikrobot MVS, or set "
                              f"AITAWAN_MVIMPORT to its MvImport folder. Searched:\n  {tried}")
        _add_runtime_to_path()
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))        # the wrapper imports its own files by plain name
        try:
            ctrl = importlib.import_module("MvCameraControl_class")
            params = importlib.import_module("CameraParams_header")
            consts = importlib.import_module("CameraParams_const")
            errors = importlib.import_module("MvErrorDefine_const")
            pixels = importlib.import_module("PixelType_header")
        except OSError as exc:                     # MvCameraControl.dll could not be loaded
            raise CameraError("MvCameraControl.dll could not be loaded - install the Hikrobot MVS Runtime "
                              f"(64-bit) on this PC ({exc})") from None
        sdk = SimpleNamespace(MvCamera=ctrl.MvCamera, p=params, c=consts, e=errors, px=pixels, folder=str(folder))
        init = getattr(ctrl.MvCamera, "MV_CC_Initialize", None)
        if init is not None:
            ret = init()
            if ret != errors.MV_OK:
                raise CameraError(f"MV_CC_Initialize failed ({hex_code(ret)})")
        _SDK = sdk
        return sdk


def _text(raw) -> str:
    return bytes(raw).split(b"\x00", 1)[0].decode("utf-8", "replace").strip()


@dataclass
class DeviceInfo:
    serial: str
    model: str
    interface: str            # "GigE" | "USB3"
    info: object              # MV_CC_DEVICE_INFO

    @property
    def display_name(self) -> str:
        return f"Hikrobot {self.model} - {self.serial} ({self.interface})"


def enumerate_devices(sdk: SimpleNamespace) -> list[DeviceInfo]:
    dev_list = sdk.p.MV_CC_DEVICE_INFO_LIST()
    ret = sdk.MvCamera.MV_CC_EnumDevices(sdk.c.MV_GIGE_DEVICE | sdk.c.MV_USB_DEVICE, dev_list)
    if ret != sdk.e.MV_OK:
        raise CameraError(f"MV_CC_EnumDevices failed ({hex_code(ret)})")
    out = []
    for i in range(dev_list.nDeviceNum):
        # own copy: the list memory belongs to the SDK and may change at the next enumeration
        dev = sdk.p.MV_CC_DEVICE_INFO.from_buffer_copy(cast(dev_list.pDeviceInfo[i],
                                                            POINTER(sdk.p.MV_CC_DEVICE_INFO)).contents)
        if dev.nTLayerType == sdk.c.MV_GIGE_DEVICE:
            info, iface = dev.SpecialInfo.stGigEInfo, "GigE"
        else:
            info, iface = dev.SpecialInfo.stUsb3VInfo, "USB3"
        out.append(DeviceInfo(_text(info.chSerialNumber), _text(info.chModelName), iface, dev))
    return out


# --------------------------------------------------------------------------------------------------------------
# Pixel conversion
# --------------------------------------------------------------------------------------------------------------
def pixel_name(sdk: SimpleNamespace, value: int) -> str:
    for name in SUPPORTED_PIXELS:
        if getattr(sdk.px, f"PixelType_Gvsp_{name}", None) == value:
            return name
    return hex_code(value)


def to_bgr(sdk: SimpleNamespace, data: np.ndarray, width: int, height: int, pixel_type: int) -> np.ndarray:
    """Copy of the frame as H x W x 3 BGR uint8 (``data`` may point into the SDK buffer).

    Bayer: cv2.COLOR_Bayer<XY>2RGB gives BGR for the GenICam pattern <XY> (OpenCV names the pattern one pixel
    shifted) - the same mapping the original iCamera viewer used for BayerRG8 on the real camera.
    """
    import cv2  # noqa: PLC0415

    bayer = {"BayerGR8": cv2.COLOR_BayerGR2RGB, "BayerRG8": cv2.COLOR_BayerRG2RGB,
             "BayerGB8": cv2.COLOR_BayerGB2RGB, "BayerBG8": cv2.COLOR_BayerBG2RGB}
    name = pixel_name(sdk, pixel_type)
    n = width * height
    if name == "Mono8" or name in bayer:
        if data.size < n:
            raise CameraError(f"frame too short for {width}x{height} {name}")
        raw = data[:n].reshape(height, width)
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR if name == "Mono8" else bayer[name])
    if name in ("RGB8_Packed", "BGR8_Packed"):
        if data.size < n * 3:
            raise CameraError(f"frame too short for {width}x{height} {name}")
        raw = data[:n * 3].reshape(height, width, 3)
        return cv2.cvtColor(raw, cv2.COLOR_RGB2BGR) if name == "RGB8_Packed" else raw.copy()
    raise CameraError(f"pixel format {name} is not supported - use Mono8, Bayer..8, RGB8 or BGR8")


# --------------------------------------------------------------------------------------------------------------
# One camera
# --------------------------------------------------------------------------------------------------------------
class HikCamera:
    """One opened camera. Not thread-safe by itself: ``CameraSession`` serialises the calls."""

    def __init__(self, sdk: SimpleNamespace, device: DeviceInfo):
        self.sdk = sdk
        self.device = device
        self.cam = None
        self.grabbing = False

    # -- helpers ---------------------------------------------------------------------------------------------
    def _check(self, ret: int, what: str) -> None:
        if ret != self.sdk.e.MV_OK:
            hint = ""
            if ret == getattr(self.sdk.e, "MV_E_ACCESS_DENIED", None):
                hint = " - the camera is open in another program (close MVS client / other viewers)"
            raise CameraError(f"{what} failed ({hex_code(ret)}){hint}")

    def _need(self):
        if self.cam is None:
            raise CameraError("camera is not open")
        return self.cam

    def _enum_symbol(self, key: str, value: int) -> Optional[str]:
        entry = self.sdk.p.MVCC_ENUMENTRY()
        entry.nValue = value
        if self.cam.MV_CC_GetEnumEntrySymbolic(key, entry) != self.sdk.e.MV_OK:
            return None
        return _text(entry.chSymbolic)

    def get_enum(self, key: str) -> Optional[str]:
        st = self.sdk.p.MVCC_ENUMVALUE()
        if self._need().MV_CC_GetEnumValue(key, st) != self.sdk.e.MV_OK:
            return None
        return self._enum_symbol(key, int(st.nCurValue))

    def get_float(self, key: str) -> Optional[tuple[float, float, float]]:
        st = self.sdk.p.MVCC_FLOATVALUE()
        if self._need().MV_CC_GetFloatValue(key, st) != self.sdk.e.MV_OK:
            return None
        return float(st.fCurValue), float(st.fMin), float(st.fMax)

    def get_int(self, key: str) -> Optional[tuple[int, int, int, int]]:
        st = self.sdk.p.MVCC_INTVALUE_EX()
        if self._need().MV_CC_GetIntValueEx(key, st) != self.sdk.e.MV_OK:
            return None
        return int(st.nCurValue), int(st.nMin), int(st.nMax), max(1, int(st.nInc))

    def set_enum(self, key: str, value: str) -> None:
        self._check(self._need().MV_CC_SetEnumValueByString(key, value), f"set {key} = {value}")

    def set_float(self, key: str, value: float) -> None:
        self._check(self._need().MV_CC_SetFloatValue(key, float(value)), f"set {key} = {value}")

    def set_int(self, key: str, value: int) -> int:
        """Set an integer feature, aligned to the camera's increment and range. Returns the value used."""
        rng = self.get_int(key)
        if rng is None:
            raise CameraError(f"read {key} failed")
        _cur, lo, hi, inc = rng
        v = lo + ((int(value) - lo) // inc) * inc
        v = max(lo, min(hi, v))
        self._check(self.cam.MV_CC_SetIntValueEx(key, v), f"set {key} = {v}")
        return v

    def command(self, key: str) -> None:
        self._check(self._need().MV_CC_SetCommandValue(key), key)

    # -- open / close ----------------------------------------------------------------------------------------
    def open(self) -> None:
        cam = self.sdk.MvCamera()
        self._check(cam.MV_CC_CreateHandle(self.device.info), "MV_CC_CreateHandle")
        self.cam = cam
        try:
            self._check(cam.MV_CC_OpenDevice(self.sdk.c.MV_ACCESS_Exclusive, 0), "open camera")
            if self.device.interface == "GigE":                 # as in the MVS samples
                size = int(cam.MV_CC_GetOptimalPacketSize())
                if size > 0:
                    self._check(cam.MV_CC_SetIntValue("GevSCPSPacketSize", size), "set GevSCPSPacketSize")
            # newest frame only: the live view and the platform always want the latest image
            self._check(cam.MV_CC_SetGrabStrategy(self.sdk.p.MV_GrabStrategy_LatestImagesOnly), "set grab strategy")
        except Exception:
            self.close()
            raise

    def start(self) -> None:
        if not self.grabbing:
            self._check(self._need().MV_CC_StartGrabbing(), "MV_CC_StartGrabbing")
            self.grabbing = True

    def stop(self) -> None:
        if self.grabbing and self.cam is not None:
            self.grabbing = False
            self.cam.MV_CC_StopGrabbing()

    def close(self) -> None:
        cam, self.cam = self.cam, None
        if cam is None:
            return
        try:
            if self.grabbing:
                cam.MV_CC_StopGrabbing()
            cam.MV_CC_CloseDevice()
        finally:
            cam.MV_CC_DestroyHandle()
            self.grabbing = False

    def is_connected(self) -> bool:
        return self.cam is not None and bool(self.cam.MV_CC_IsDeviceConnected())

    # -- parameters ------------------------------------------------------------------------------------------
    def pixel_formats(self) -> tuple[list[str], Optional[str]]:
        """(formats this camera offers, current format) as GenICam names, e.g. 'BayerRG8'."""
        st = self.sdk.p.MVCC_ENUMVALUE_EX()
        if self._need().MV_CC_GetEnumValueEx("PixelFormat", st) != self.sdk.e.MV_OK:
            return [], None
        names = [self._enum_symbol("PixelFormat", int(st.nSupportValue[i])) for i in range(st.nSupportedNum)]
        return [n for n in names if n], self._enum_symbol("PixelFormat", int(st.nCurValue))

    def read_params(self) -> dict:
        formats, current = self.pixel_formats()
        out: dict = {"pixel_formats": formats, "pixel_format": current}
        for key in ("Width", "Height", "OffsetX", "OffsetY", "WidthMax", "HeightMax"):
            out[key] = self.get_int(key)
        for key in ("ExposureTime", "Gain"):
            out[key] = self.get_float(key)
        for key in ("ExposureAuto", "GainAuto", "TriggerMode", "TriggerSource"):
            out[key] = self.get_enum(key)
        return out

    def set_trigger(self, source: str) -> None:
        """'Off' = free-run, or a TRIGGER_SOURCES entry."""
        if source == "Off":
            self.set_enum("TriggerMode", "Off")
            return
        if source not in TRIGGER_SOURCES:
            raise CameraError(f"unknown trigger source {source!r}")
        self.set_enum("TriggerMode", "On")
        self.set_enum("TriggerSource", source)

    def set_roi(self, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
        """Offsets to 0 first so the new size always fits; values aligned to the camera's steps."""
        self.set_int("OffsetX", 0)
        self.set_int("OffsetY", 0)
        w = self.set_int("Width", w)
        h = self.set_int("Height", h)
        return self.set_int("OffsetX", x), self.set_int("OffsetY", y), w, h

    def save_user_set(self) -> None:
        """Store the current settings in the camera (UserSet1) and load them at power-up."""
        self.set_enum("UserSetSelector", "UserSet1")
        self.command("UserSetSave")
        self.set_enum("UserSetDefault", "UserSet1")

    # -- frames ----------------------------------------------------------------------------------------------
    def read_frame(self, timeout_ms: int) -> Optional[tuple[np.ndarray, dict]]:
        """Next BGR frame + info, or None when no frame came within ``timeout_ms``."""
        cam = self._need()
        frame = self.sdk.p.MV_FRAME_OUT()
        ret = cam.MV_CC_GetImageBuffer(frame, int(timeout_ms))
        if ret != self.sdk.e.MV_OK:
            if not cam.MV_CC_IsDeviceConnected():
                raise CameraError("camera disconnected")
            return None
        try:
            fi = frame.stFrameInfo
            n = int(fi.nFrameLen)
            data = np.frombuffer(cast(frame.pBufAddr, POINTER(c_ubyte * n)).contents, dtype=np.uint8)
            img = to_bgr(self.sdk, data, int(fi.nWidth), int(fi.nHeight), int(fi.enPixelType))
            info = {"serial": self.device.serial, "model": self.device.model, "frame_num": int(fi.nFrameNum),
                    "width": int(fi.nWidth), "height": int(fi.nHeight),
                    "pixel_format": pixel_name(self.sdk, int(fi.enPixelType))}
        finally:
            cam.MV_CC_FreeImageBuffer(frame)
        return img, info
