"""Test helpers: a FAKE Hikrobot MvImport (same module / class / structure names as the MVS Python wrapper).

No camera and no MVS installation are needed. The fake camera keeps its features in ``MvCamera.state`` and returns
the frames queued in ``MvCamera.frames``; a software trigger queues ``MvCamera.trigger_frame`` when it is set.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FAKE_MODULES = ("MvErrorDefine_const", "CameraParams_const", "PixelType_header", "CameraParams_header",
                "MvCameraControl_class")

FAKE = {
    "MvErrorDefine_const.py": """
        MV_OK = 0x00000000
        MV_E_PARAMETER = 0x80000004
        MV_E_NODATA = 0x80000007
        MV_E_ACCESS_DENIED = 0x80000203
    """,
    "CameraParams_const.py": """
        MV_GIGE_DEVICE = 0x00000001
        MV_USB_DEVICE = 0x00000004
        MV_ACCESS_Exclusive = 1
    """,
    "PixelType_header.py": """
        PixelType_Gvsp_Mono8 = 17301505
        PixelType_Gvsp_BayerGR8 = 17301512
        PixelType_Gvsp_BayerRG8 = 17301513
        PixelType_Gvsp_BayerGB8 = 17301514
        PixelType_Gvsp_BayerBG8 = 17301515
        PixelType_Gvsp_RGB8_Packed = 35127316
        PixelType_Gvsp_BGR8_Packed = 35127317
    """,
    "CameraParams_header.py": """
        from ctypes import POINTER, Structure, Union, c_char, c_float, c_int64, c_ubyte, c_uint, c_ushort
        MV_GrabStrategy_LatestImagesOnly = 1
        class _Info(Structure):
            _fields_ = [("chSerialNumber", c_char * 16), ("chModelName", c_char * 32)]
        class _Special(Union):
            _fields_ = [("stGigEInfo", _Info), ("stUsb3VInfo", _Info)]
        class MV_CC_DEVICE_INFO(Structure):
            _fields_ = [("nTLayerType", c_uint), ("SpecialInfo", _Special)]
        class MV_CC_DEVICE_INFO_LIST(Structure):
            _fields_ = [("nDeviceNum", c_uint), ("pDeviceInfo", POINTER(MV_CC_DEVICE_INFO) * 8)]
        class MV_FRAME_OUT_INFO_EX(Structure):
            _fields_ = [("nWidth", c_ushort), ("nHeight", c_ushort), ("enPixelType", c_uint),
                        ("nFrameNum", c_uint), ("nFrameLen", c_uint)]
        class MV_FRAME_OUT(Structure):
            _fields_ = [("pBufAddr", POINTER(c_ubyte)), ("stFrameInfo", MV_FRAME_OUT_INFO_EX)]
        class MVCC_INTVALUE_EX(Structure):
            _fields_ = [("nCurValue", c_int64), ("nMax", c_int64), ("nMin", c_int64), ("nInc", c_int64)]
        class MVCC_FLOATVALUE(Structure):
            _fields_ = [("fCurValue", c_float), ("fMax", c_float), ("fMin", c_float)]
        class MVCC_ENUMVALUE(Structure):
            _fields_ = [("nCurValue", c_uint), ("nSupportedNum", c_uint), ("nSupportValue", c_uint * 64)]
        class MVCC_ENUMVALUE_EX(Structure):
            _fields_ = [("nCurValue", c_uint), ("nSupportedNum", c_uint), ("nSupportValue", c_uint * 256)]
        class MVCC_ENUMENTRY(Structure):
            _fields_ = [("nValue", c_uint), ("chSymbolic", c_char * 64)]
    """,
    "MvCameraControl_class.py": """
        import threading, time
        from ctypes import POINTER, c_ubyte, cast, pointer
        from CameraParams_header import MV_CC_DEVICE_INFO
        from MvErrorDefine_const import MV_OK, MV_E_NODATA, MV_E_PARAMETER

        ENUMS = {"TriggerMode": ["Off", "On"], "TriggerSource": ["Line0", "Line1", "Line2", "Software"],
                 "ExposureAuto": ["Off", "Once", "Continuous"], "GainAuto": ["Off", "Once", "Continuous"],
                 "PixelFormat": ["Mono8", "BayerRG8", "RGB8Packed"], "UserSetSelector": ["Default", "UserSet1"],
                 "UserSetDefault": ["Default", "UserSet1"]}

        class MvCamera:
            devices = []          # (layer, serial, model)
            frames = []           # (width, height, pixel_type, bytes)
            trigger_frame = None  # queued by a software trigger
            calls = []
            state = {}
            open_ret = MV_OK
            connected = True
            _keep = []
            lock = threading.Lock()

            @staticmethod
            def reset():
                MvCamera.devices, MvCamera.frames, MvCamera.calls = [], [], []
                MvCamera.trigger_frame, MvCamera.open_ret, MvCamera.connected = None, MV_OK, True
                MvCamera.state = {"TriggerMode": "Off", "TriggerSource": "Software", "ExposureAuto": "Off",
                                  "GainAuto": "Off", "PixelFormat": "Mono8", "UserSetSelector": "Default",
                                  "UserSetDefault": "Default", "ExposureTime": 10000.0, "Gain": 0.0,
                                  "Width": 640, "Height": 480, "OffsetX": 0, "OffsetY": 0,
                                  "WidthMax": 4000, "HeightMax": 3000}

            @staticmethod
            def MV_CC_Initialize():
                MvCamera.calls.append(("Initialize",))
                return MV_OK

            @staticmethod
            def MV_CC_EnumDevices(layers, dev_list):
                infos = []
                for layer, serial, model in MvCamera.devices:
                    d = MV_CC_DEVICE_INFO()
                    d.nTLayerType = layer
                    target = d.SpecialInfo.stGigEInfo if layer == 1 else d.SpecialInfo.stUsb3VInfo
                    target.chSerialNumber = serial.encode()
                    target.chModelName = model.encode()
                    infos.append(d)
                MvCamera._keep.append(infos)
                dev_list.nDeviceNum = len(infos)
                for i, d in enumerate(infos):
                    dev_list.pDeviceInfo[i] = pointer(d)
                return MV_OK

            def _log(self, *a):
                with MvCamera.lock:
                    MvCamera.calls.append(a)
                return MV_OK

            def MV_CC_CreateHandle(self, info):
                return self._log("CreateHandle", info.nTLayerType, bytes(info.SpecialInfo.stGigEInfo.chSerialNumber))
            def MV_CC_OpenDevice(self, mode, key):
                self._log("OpenDevice", mode)
                return MvCamera.open_ret
            def MV_CC_GetOptimalPacketSize(self): return 1500
            def MV_CC_SetIntValue(self, key, value): return self._log("SetInt", key, value)
            def MV_CC_SetGrabStrategy(self, value): return self._log("GrabStrategy", value)
            def MV_CC_SetEnumValueByString(self, key, value):
                self._log("SetEnum", key, value)
                if key not in ENUMS or value not in ENUMS[key]:
                    return MV_E_PARAMETER
                MvCamera.state[key] = value
                return MV_OK
            def MV_CC_GetEnumValue(self, key, st):
                if key not in ENUMS:
                    return MV_E_PARAMETER
                st.nCurValue = ENUMS[key].index(MvCamera.state[key])
                st.nSupportedNum = len(ENUMS[key])
                return MV_OK
            def MV_CC_GetEnumValueEx(self, key, st):
                if key not in ENUMS:
                    return MV_E_PARAMETER
                st.nCurValue = ENUMS[key].index(MvCamera.state[key])
                st.nSupportedNum = len(ENUMS[key])
                for i in range(len(ENUMS[key])):
                    st.nSupportValue[i] = i
                return MV_OK
            def MV_CC_GetEnumEntrySymbolic(self, key, entry):
                entry.chSymbolic = ENUMS[key][entry.nValue].encode()
                return MV_OK
            def MV_CC_GetFloatValue(self, key, st):
                if key not in ("ExposureTime", "Gain"):
                    return MV_E_PARAMETER
                st.fCurValue, st.fMin, st.fMax = MvCamera.state[key], 0.0, 1_000_000.0
                return MV_OK
            def MV_CC_SetFloatValue(self, key, value):
                self._log("SetFloat", key, value)
                MvCamera.state[key] = value
                return MV_OK
            def MV_CC_GetIntValueEx(self, key, st):
                if key not in MvCamera.state:
                    return MV_E_PARAMETER
                st.nMin, st.nMax, st.nInc, st.nCurValue = 0, 4000, 8, MvCamera.state[key]
                return MV_OK
            def MV_CC_SetIntValueEx(self, key, value):
                self._log("SetIntEx", key, value)
                MvCamera.state[key] = value
                return MV_OK
            def MV_CC_StartGrabbing(self): return self._log("StartGrabbing")
            def MV_CC_StopGrabbing(self): return self._log("StopGrabbing")
            def MV_CC_CloseDevice(self): return self._log("CloseDevice")
            def MV_CC_DestroyHandle(self): return self._log("DestroyHandle")
            def MV_CC_ClearImageBuffer(self): return self._log("ClearImageBuffer")
            def MV_CC_SetCommandValue(self, key):
                self._log("Command", key)
                if key == "TriggerSoftware" and MvCamera.trigger_frame is not None:
                    with MvCamera.lock:
                        MvCamera.frames.append(MvCamera.trigger_frame)
                return MV_OK
            def MV_CC_IsDeviceConnected(self): return MvCamera.connected
            def MV_CC_FreeImageBuffer(self, frame): return self._log("FreeImageBuffer")
            def MV_CC_GetImageBuffer(self, frame, ms):
                with MvCamera.lock:
                    item = MvCamera.frames.pop(0) if MvCamera.frames else None
                if item is None:
                    time.sleep(min(ms, 10) / 1000.0)
                    return MV_E_NODATA
                w, h, ptype, data = item
                buf = (c_ubyte * len(data)).from_buffer_copy(data)
                MvCamera._keep.append(buf)
                frame.pBufAddr = cast(buf, POINTER(c_ubyte))
                fi = frame.stFrameInfo
                fi.nWidth, fi.nHeight, fi.enPixelType, fi.nFrameLen = w, h, ptype, len(data)
                fi.nFrameNum = len(MvCamera._keep)
                return MV_OK
    """,
}


@pytest.fixture
def fake_sdk(tmp_path, monkeypatch):
    """(icamera.hik module, loaded fake sdk)."""
    folder = tmp_path / "MvImport"
    folder.mkdir()
    for fname, code in FAKE.items():
        (folder / fname).write_text(textwrap.dedent(code), encoding="utf-8")
    for m in FAKE_MODULES:
        monkeypatch.delitem(sys.modules, m, raising=False)
    from icamera import hik  # noqa: PLC0415

    monkeypatch.setattr(hik, "_SDK", None)
    sdk = hik.load_sdk(str(folder))
    sdk.MvCamera.reset()
    yield hik, sdk
    for m in FAKE_MODULES:
        sys.modules.pop(m, None)
    if str(folder) in sys.path:
        sys.path.remove(str(folder))


def mono_frame(sdk, w: int = 4, h: int = 3, value: int = 0):
    return (w, h, sdk.px.PixelType_Gvsp_Mono8, bytes([value % 256]) * (w * h))
