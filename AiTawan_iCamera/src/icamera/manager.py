"""All cameras of this iCamera process: enumeration, open / close, the sessions the platform link serves."""

from __future__ import annotations

import threading
from typing import Callable, Optional

from .hik import CameraError, DeviceInfo, HikCamera, enumerate_devices, load_sdk
from .session import CameraSession


class CameraManager:
    def __init__(self, mvimport_dir: str = "", on_closed: Optional[Callable[[str], None]] = None):
        self.mvimport_dir = mvimport_dir
        self.on_closed = on_closed            # e.g. FrameService.drop_camera
        self.devices: list[DeviceInfo] = []
        self._sessions: dict[str, CameraSession] = {}
        self._lock = threading.Lock()

    def sdk(self):
        return load_sdk(self.mvimport_dir)

    def enumerate(self) -> list[DeviceInfo]:
        found = enumerate_devices(self.sdk())
        with self._lock:                      # open cameras stay listed with their original info
            opened = {s: sess.camera.device for s, sess in self._sessions.items()}
        self.devices = [opened.get(d.serial, d) for d in found]
        for serial, dev in opened.items():
            if serial not in {d.serial for d in self.devices}:
                self.devices.append(dev)
        return self.devices

    def sessions(self) -> dict[str, CameraSession]:
        with self._lock:
            return dict(self._sessions)

    def get(self, serial: str) -> Optional[CameraSession]:
        with self._lock:
            return self._sessions.get(serial)

    def open(self, serial: str) -> CameraSession:
        existing = self.get(serial)
        if existing is not None:
            return existing
        dev = next((d for d in self.devices if d.serial == serial), None)
        if dev is None:
            dev = next((d for d in self.enumerate() if d.serial == serial), None)
        if dev is None:
            raise CameraError(f"camera {serial} not found (check cable / power / IP settings)")
        session = CameraSession(HikCamera(self.sdk(), dev))
        session.open()
        with self._lock:
            self._sessions[serial] = session
        return session

    def close(self, serial: str) -> None:
        with self._lock:
            session = self._sessions.pop(serial, None)
        if session is not None:
            try:
                session.close()
            finally:
                if self.on_closed is not None:
                    self.on_closed(serial)

    def close_all(self) -> None:
        for serial in list(self.sessions()):
            self.close(serial)
