"""One opened camera with its own grab thread - shared by the live view (GUI) and the platform link (server).

    session = CameraSession(HikCamera(sdk, device)); session.open()     # opens + starts grabbing
    seq, img, info = session.latest()                                  # live view: newest frame
    got = session.wait_new(after=None, wait_ms=500)                    # platform: a frame taken AFTER the request

The grab thread is the ONLY reader of camera frames. Every other camera call (settings, software trigger) goes
through ``call()``, which takes the same lock; the thread gives the lock up between short reads (100 ms) and
yields as soon as somebody else is waiting, so settings never wait long.
Frames are stored after the image transform (flip / invert), so the platform gets what the live view shows.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from .hik import CameraError, HikCamera

READ_MS = 100


@dataclass
class Transform:
    flip_h: bool = False
    flip_v: bool = False
    invert: bool = False

    def apply(self, img: np.ndarray) -> np.ndarray:
        if self.flip_h and self.flip_v:
            img = img[::-1, ::-1]
        elif self.flip_h:
            img = img[:, ::-1]
        elif self.flip_v:
            img = img[::-1]
        if self.invert:
            img = 255 - img
        return np.ascontiguousarray(img)


class CameraSession:
    def __init__(self, camera: HikCamera):
        self.camera = camera
        self.transform = Transform()
        self.error = ""                       # last frame problem (shown in the GUI, sent to the platform)
        self.fps = 0.0
        self._io = threading.Lock()           # serialises every SDK call on this camera
        self._waiting = 0                     # callers waiting for _io: the grab thread steps aside
        self._count_lock = threading.Lock()
        self._cond = threading.Condition()
        self._seq = 0
        self._frame: Optional[np.ndarray] = None
        self._info: dict = {}
        self._thread: Optional[threading.Thread] = None
        self._run = False
        self.closed = False
        self.trigger = "Off"                  # cached 'Off' | trigger source (only iCamera changes it: exclusive open)

    @property
    def serial(self) -> str:
        return self.camera.device.serial

    # -- camera access ---------------------------------------------------------------------------------------
    def call(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run ``fn(*args)`` with the camera lock (any thread)."""
        with self._count_lock:
            self._waiting += 1
        try:
            with self._io:
                return fn(*args)
        finally:
            with self._count_lock:
                self._waiting -= 1

    def open(self) -> None:
        self.camera.open()
        self.refresh_trigger()
        self.start()

    def start(self) -> None:
        if self.grabbing:
            return
        self._thread = None
        self.call(self.camera.start)
        self._run = True
        self.error = ""
        self._thread = threading.Thread(target=self._loop, name=f"grab-{self.serial}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._run = False
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2.0)
        if self.camera.cam is not None:
            self.call(self.camera.stop)
        with self._cond:
            self._cond.notify_all()

    @property
    def grabbing(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def close(self) -> None:
        self.stop()
        self.closed = True
        self.call(self.camera.close)
        with self._cond:
            self._cond.notify_all()

    def restart_after(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Settings that the camera refuses while streaming (PixelFormat, Width, Height): stop, set, start."""
        was = self.grabbing
        self.stop()
        try:
            return self.call(fn, *args)
        finally:
            if was:
                self.start()

    # -- grab thread -----------------------------------------------------------------------------------------
    def _loop(self) -> None:
        count, t0 = 0, time.monotonic()
        while self._run:
            if self._waiting:
                time.sleep(0.002)
                continue
            try:
                with self._io:
                    got = self.camera.read_frame(READ_MS)
            except CameraError as exc:
                self.error = str(exc)
                if not self.camera.is_connected():
                    self._run = False
                    break
                time.sleep(0.05)
                continue
            if got is None:
                continue
            img, info = got
            img = self.transform.apply(img)
            count += 1
            now = time.monotonic()
            if now - t0 >= 1.0:
                self.fps, count, t0 = count / (now - t0), 0, now
            with self._cond:
                self._seq += 1
                self._frame, self._info = img, info
                self.error = ""
                self._cond.notify_all()
        with self._cond:
            self._cond.notify_all()

    # -- consumers -------------------------------------------------------------------------------------------
    def latest(self) -> tuple[int, Optional[np.ndarray], dict]:
        with self._cond:
            return self._seq, self._frame, dict(self._info)

    def refresh_trigger(self) -> str:
        """Read 'Off' (free-run) or the trigger source from the camera into ``self.trigger``."""
        mode = self.call(self.camera.get_enum, "TriggerMode")
        if mode != "On":
            self.trigger = "Off"
        else:
            self.trigger = self.call(self.camera.get_enum, "TriggerSource") or "On"
        return self.trigger

    def set_trigger(self, source: str) -> None:
        """'Off' = free-run, or Software / Line0..2."""
        try:
            self.call(self.camera.set_trigger, source)
        finally:
            self.refresh_trigger()

    def software_trigger(self) -> None:
        self.call(self.camera.command, "TriggerSoftware")

    def wait_new(self, after: Optional[int], wait_ms: int,
                 last: Optional[int] = None) -> tuple[str, int, Optional[np.ndarray], dict]:
        """A frame newer than ``after``.

        after=None: a new request.
          Software trigger: remembers the current frame number and triggers the camera once.
          Free-run / Line trigger: a frame newer than ``last`` (the newest frame this client already got), so a
          frame taken while the client was busy is delivered at once - a loop then runs at the camera's frame
          rate instead of waiting for the frame AFTER each request (half the rate, uneven). Without ``last``
          (first request, after Stop Flow): the next frame.
        Returns (status, after, img, info) with status
        'ok' | 'waiting' (nothing yet; ask again with the returned ``after``) | 'stopped' (not grabbing / closed).
        """
        if self.closed or not self.grabbing:
            return "stopped", after or 0, None, {}
        if after is None:
            with self._cond:
                after = self._seq
            if self.trigger == "Software":
                self.software_trigger()
            elif last is not None and 0 <= last < after:
                after = last
        deadline = time.monotonic() + max(0, wait_ms) / 1000.0
        with self._cond:
            while self._seq <= after:
                if self.closed or not self.grabbing:
                    return "stopped", after, None, {}
                left = deadline - time.monotonic()
                if left <= 0:
                    return "waiting", after, None, {}
                self._cond.wait(left)
            return "ok", self._seq, self._frame, dict(self._info)
