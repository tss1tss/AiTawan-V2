"""Camera IDs: our own short names for cameras (e.g. CAM1 -> serial 00D12345678).

Flows use the ID, so a broken camera is replaced by giving the new camera the same ID in iCamera - no flow changes.
The iCamera box accepts an ID or a serial: an ID wins when both match (IDs and serials rarely look alike).

Stored per PC in C:\\ProgramData\\AiTawan\\icamera\\camera_ids.json (all users; the installer gives Users write
access):  {"version": 1, "ids": {"CAM1": "00D12345678"}}
IDs: 1-32 characters A-Z a-z 0-9 _ -, compared without case (CAM1 = cam1), one ID per camera.
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Optional

ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def default_path() -> Path:
    base = os.environ.get("PROGRAMDATA") or os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "AiTawan" / "icamera" / "camera_ids.json"


class CameraIdError(ValueError):
    pass


class CameraIds:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else default_path()
        self._ids: dict[str, str] = {}          # ID (as typed) -> serial
        self._lock = threading.Lock()
        self.load_error = ""
        self.load()

    # -- file -----------------------------------------------------------------------------------------------
    def load(self) -> None:
        self.load_error = ""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            ids = data.get("ids", {}) if isinstance(data, dict) else {}
            clean = {str(k): str(v) for k, v in ids.items() if ID_PATTERN.match(str(k)) and str(v).strip()}
        except FileNotFoundError:
            clean = {}
        except (OSError, ValueError) as exc:
            clean = {}
            self.load_error = f"could not read {self.path}: {exc}"
        with self._lock:
            self._ids = clean

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "ids": self._ids}, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    # -- queries --------------------------------------------------------------------------------------------
    def all(self) -> dict[str, str]:
        with self._lock:
            return dict(self._ids)

    def id_of(self, serial: str) -> str:
        with self._lock:
            return next((k for k, v in self._ids.items() if v == serial), "")

    def serial_of(self, camera_id: str) -> str:
        """Serial that has ``camera_id`` ("" if none)."""
        with self._lock:
            return next((v for k, v in self._ids.items() if k.lower() == camera_id.strip().lower()), "")

    def resolve(self, name: str) -> tuple[str, str]:
        """(serial, id) for an ID or a serial typed in the box. Unknown names are taken as a serial."""
        name = name.strip()
        with self._lock:
            for k, v in self._ids.items():
                if k.lower() == name.lower():
                    return v, k
        return name, self.id_of(name)

    # -- changes --------------------------------------------------------------------------------------------
    def set(self, serial: str, camera_id: str) -> None:
        """Give ``serial`` the ID ``camera_id`` ("" removes its ID). An ID used by another camera moves here."""
        camera_id = camera_id.strip()
        if camera_id and not ID_PATTERN.match(camera_id):
            raise CameraIdError("Camera ID: 1-32 characters, letters, digits, _ or - (e.g. CAM1)")
        with self._lock:
            new = {k: v for k, v in self._ids.items() if v != serial and k.lower() != camera_id.lower()}
            if camera_id:
                new[camera_id] = serial
            old, self._ids = self._ids, new
            try:
                self._save()
            except OSError as exc:
                self._ids = old
                raise CameraIdError(f"could not save {self.path}: {exc}") from None
