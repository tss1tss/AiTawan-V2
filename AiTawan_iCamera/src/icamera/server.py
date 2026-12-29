"""Platform link: iCamera answers frame requests from the iCamera box of AiTawan Platform.

Transport: ZMQ on tcp://127.0.0.1:<port> (default 5590; the platform itself uses 5555/5556). iCamera binds a ROUTER
socket, the box connects a REQ socket. Requests are JSON objects, answered on worker threads, so a box that waits
for a hardware trigger never blocks a box of another camera. Images never go through ZMQ: they are written to
shared memory (frame_ring.py) and the reply names the block.

Protocol 1 (request -> reply):

    {"cmd": "hello"}                    -> {"ok": true, "app": "iCamera", "version": "...", "protocol": 1}
    {"cmd": "list"}                     -> {"ok": true, "cameras": [{"id", "serial", "model", "interface",
                                                                     "grabbing", "trigger", "fps", "error"}, ...]}
    {"cmd": "grab", "camera": "...",    -> {"ok": true, "shm", "seq", "shape", "dtype", "info": {...}}
     "wait_ms": 500, "after": null,
     "last": null}        {"ok": false, "code": "waiting", "after": n}   ask again with that "after"
                                           {"ok": false, "code": "not_open" | "stopped" | "error" | "bad_request",
                                            "error": "text"}

grab with "after" = null is a NEW request. Software trigger: iCamera triggers the camera once and replies with that
frame. Free-run / Line trigger: the reply is the newest frame after "last" (the seq of the frame the box got before;
null = the next frame), so a looping box gets every new frame without waiting an extra frame period.
"waiting" lets the box check Stop Flow between waits.
"camera" = a camera ID set in iCamera (e.g. CAM1, see camera_ids.py) or a serial; "" = the only open camera.
("serial" is accepted as the old name of "camera".)
"""

from __future__ import annotations

import json
import logging
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from . import __version__
from .camera_ids import CameraIds
from .frame_ring import FrameRing
from .hik import CameraError
from .session import CameraSession

PROTOCOL = 1
DEFAULT_PORT = 5590
MAX_WAIT_MS = 2000
log = logging.getLogger("icamera.server")


class ServerError(Exception):
    pass


class FrameService:
    """Request handling without any transport (tested directly)."""

    def __init__(self, sessions: Callable[[], dict[str, CameraSession]], ids: Optional[CameraIds] = None):
        self._sessions = sessions
        self.ids = ids
        self._rings: dict[str, FrameRing] = {}
        self._ring_locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()
        self.requests = 0

    def _ring(self, serial: str) -> tuple[FrameRing, threading.Lock]:
        with self._lock:
            if serial not in self._rings:
                self._rings[serial] = FrameRing(serial)
                self._ring_locks[serial] = threading.Lock()
            return self._rings[serial], self._ring_locks[serial]

    def drop_camera(self, serial: str) -> None:
        """Camera closed in iCamera: free its shared memory."""
        with self._lock:
            ring = self._rings.pop(serial, None)
            lock = self._ring_locks.pop(serial, None)
        if ring is not None and lock is not None:
            with lock:
                ring.close()

    def close(self) -> None:
        for serial in list(self._rings):
            self.drop_camera(serial)

    def handle(self, req: object) -> dict:
        self.requests += 1
        if not isinstance(req, dict):
            return {"ok": False, "code": "bad_request", "error": "request must be a JSON object"}
        cmd = req.get("cmd")
        try:
            if cmd == "hello":
                return {"ok": True, "app": "iCamera", "version": __version__, "protocol": PROTOCOL}
            if cmd == "list":
                return {"ok": True, "cameras": [self._describe(s) for s in self._sessions().values()]}
            if cmd == "grab":
                return self._grab(req)
        except CameraError as exc:
            return {"ok": False, "code": "error", "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - a bad request must never stop the server
            log.exception("request %r failed", cmd)
            return {"ok": False, "code": "error", "error": f"{type(exc).__name__}: {exc}"}
        return {"ok": False, "code": "bad_request", "error": f"unknown cmd {cmd!r}"}

    def _describe(self, s: CameraSession) -> dict:
        d = s.camera.device
        return {"id": self.ids.id_of(d.serial) if self.ids else "", "serial": d.serial, "model": d.model,
                "interface": d.interface, "grabbing": s.grabbing, "trigger": s.trigger, "fps": round(s.fps, 1), "error": s.error}

    def _name(self, serial: str) -> str:
        cam_id = self.ids.id_of(serial) if self.ids else ""
        return f"{cam_id} (serial {serial})" if cam_id else serial

    def _grab(self, req: dict) -> dict:
        wanted = str(req.get("camera") or req.get("serial") or "").strip()
        try:
            wait_ms = max(0, min(MAX_WAIT_MS, int(req.get("wait_ms", 500))))
            after = req.get("after")
            after = None if after is None else int(after)
            last = req.get("last")
            last = None if last is None else int(last)
        except (TypeError, ValueError):
            return {"ok": False, "code": "bad_request", "error": "wait_ms / after must be integers"}
        sessions = self._sessions()
        open_names = ", ".join(self._name(s) for s in sessions) or "none"
        if not wanted:
            if not sessions:
                return {"ok": False, "code": "not_open", "error": "no camera is open in iCamera - open it there"}
            if len(sessions) != 1:
                return {"ok": False, "code": "not_open",
                        "error": f"set the camera ID or serial in the box (open cameras: {open_names})"}
            serial = next(iter(sessions))
        else:
            serial = self.ids.resolve(wanted)[0] if self.ids else wanted
        session = sessions.get(serial)
        if session is None:
            return {"ok": False, "code": "not_open",
                    "error": f"camera {self._name(serial)} is not open in iCamera (open: {open_names})"}
        status, after, img, info = session.wait_new(after, wait_ms, last)
        if status == "stopped":
            why = f": {session.error}" if session.error else ""
            return {"ok": False, "code": "stopped",
                    "error": f"camera {self._name(serial)} is not acquiring in iCamera (press Start){why}"}
        if status == "waiting":
            return {"ok": False, "code": "waiting", "after": after}
        ring, lock = self._ring(serial)
        with lock:
            reply = ring.write(after, img)
        info["id"] = self.ids.id_of(serial) if self.ids else ""
        reply.update(ok=True, info=info)
        return reply


class FrameServer:
    """ZMQ transport around FrameService (one thread + a worker pool)."""

    def __init__(self, service: FrameService, port: int = DEFAULT_PORT, host: str = "127.0.0.1", workers: int = 8):
        self.service = service
        self.port = int(port)
        self.host = host
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="icam-req")
        self._replies: "queue.Queue[tuple[bytes, bytes]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._run = False
        self._ready = threading.Event()
        self._bind_error: Optional[str] = None

    @property
    def endpoint(self) -> str:
        return f"tcp://{self.host}:{self.port}"

    def start(self) -> None:
        self._run = True
        self._thread = threading.Thread(target=self._loop, name="icam-server", daemon=True)
        self._thread.start()
        self._ready.wait(5.0)
        if self._bind_error:
            self._run = False
            raise ServerError(self._bind_error)

    def stop(self) -> None:
        self._run = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _work(self, ident: bytes, body: bytes) -> None:
        try:
            req = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            reply = {"ok": False, "code": "bad_request", "error": "request is not JSON"}
        else:
            reply = self.service.handle(req)
        self._replies.put((ident, json.dumps(reply).encode("utf-8")))

    def _loop(self) -> None:
        import zmq  # noqa: PLC0415

        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.ROUTER)
        sock.setsockopt(zmq.LINGER, 0)
        try:
            sock.bind(self.endpoint)
        except zmq.ZMQError as exc:
            sock.close(0)
            self._bind_error = (f"cannot listen on {self.endpoint} ({exc}) - is iCamera already running? "
                                "Start it with another --port and set the same port in the iCamera boxes.")
            self._ready.set()
            return
        self._ready.set()
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        try:
            while self._run:
                while True:
                    try:
                        ident, data = self._replies.get_nowait()
                    except queue.Empty:
                        break
                    sock.send_multipart([ident, b"", data])
                if dict(poller.poll(5)).get(sock):
                    frames = sock.recv_multipart()
                    if len(frames) >= 3:
                        self._pool.submit(self._work, frames[0], frames[-1])
        finally:
            sock.close(0)
