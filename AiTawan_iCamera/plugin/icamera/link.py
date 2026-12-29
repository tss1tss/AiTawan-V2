"""Client side of the iCamera platform link (protocol 1) - see AiTawan_iCamera/src/icamera/server.py.

Requests go to iCamera over ZMQ (REQ socket, JSON); frames are read from iCamera's shared-memory blocks.
The block layout below MUST stay the same as AiTawan_iCamera/src/icamera/frame_ring.py (a test checks both).
Runs on the node's worker thread (run_blocking); one client per node.
"""

from __future__ import annotations

import json
import struct
import sys
from collections import OrderedDict
from multiprocessing import shared_memory
from typing import Any, Callable, Optional

import numpy as np

PROTOCOL = 1
DEFAULT_PORT = 5590

MAGIC = b"ICAM"
LAYOUT = 1
HEADER = struct.Struct("<4sIQIIIIQ")
HEADER_SIZE = 64
SEQ_OFFSET = 8
MAX_OPEN_BLOCKS = 8                 # iCamera keeps 4 blocks per camera


class LinkError(Exception):
    """iCamera did not answer (not running, wrong port)."""


def open_reader(name: str) -> shared_memory.SharedMemory:
    """Open an existing block without letting this process's resource tracker delete it (POSIX)."""
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    shm = shared_memory.SharedMemory(name=name)
    if sys.platform != "win32":
        try:
            from multiprocessing import resource_tracker  # noqa: PLC0415

            resource_tracker.unregister(shm._name, "shared_memory")  # noqa: SLF001
        except Exception:  # noqa: BLE001
            pass
    return shm


def read_block(shm: shared_memory.SharedMemory, seq: int, sink: Optional[Callable[[np.ndarray], Any]] = None):
    """The frame ``seq``, or None when the block no longer holds it (re-used while reading: ask again).

    sink=None: returns a private copy. With ``sink``: calls ``sink(view)`` with a view INTO the block (no extra
    copy - e.g. straight into the platform's own shared memory) and returns what the sink returned.
    """
    buf = shm.buf
    magic, layout, seq1, h, w, c, _r, nbytes = HEADER.unpack_from(buf, 0)
    if magic != MAGIC or layout != LAYOUT or seq1 != seq or nbytes != h * w * c:
        return None
    view = np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=HEADER_SIZE).reshape((h, w, c) if c > 1 else (h, w))
    try:
        result = view.copy() if sink is None else sink(view)
    finally:
        del view                                    # no export of shm.buf may outlive this call
    (seq2,) = struct.unpack_from("<Q", buf, SEQ_OFFSET)
    if seq2 != seq:
        return None
    return result


class ICameraClient:
    def __init__(self, port: int = DEFAULT_PORT, host: str = "127.0.0.1"):
        self.endpoint = f"tcp://{host}:{int(port)}"
        self._sock = None
        self._blocks: "OrderedDict[str, shared_memory.SharedMemory]" = OrderedDict()

    # -- requests ---------------------------------------------------------------------------------------------
    def _socket(self):
        import zmq  # noqa: PLC0415

        if self._sock is None:
            sock = zmq.Context.instance().socket(zmq.REQ)
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(self.endpoint)
            self._sock = sock
        return self._sock

    def _reset(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            sock.close(0)

    def request(self, req: dict, timeout_ms: int) -> dict:
        """One request/reply. A missing reply resets the socket (REQ cannot send twice) and raises LinkError."""
        import zmq  # noqa: PLC0415

        sock = self._socket()
        try:
            sock.send(json.dumps(req).encode("utf-8"))
            if not sock.poll(int(timeout_ms), zmq.POLLIN):
                self._reset()
                raise LinkError(f"no answer from iCamera at {self.endpoint}")
            reply = json.loads(sock.recv().decode("utf-8"))
        except zmq.ZMQError as exc:
            self._reset()
            raise LinkError(f"iCamera link error ({exc})") from None
        if not isinstance(reply, dict):
            raise LinkError("iCamera sent an invalid reply")
        return reply

    # -- frames -----------------------------------------------------------------------------------------------
    def read_frame(self, reply: dict, sink: Optional[Callable[[np.ndarray], Any]] = None):
        """Pixels of a 'grab' reply (or ``sink(view)``, see read_block), None when the block was re-used meanwhile."""
        name = str(reply["shm"])
        shm = self._blocks.get(name)
        if shm is None:
            try:
                shm = open_reader(name)
            except FileNotFoundError:
                return None                         # block replaced (image size changed): ask again
            self._blocks[name] = shm
            while len(self._blocks) > MAX_OPEN_BLOCKS:
                _old, old = self._blocks.popitem(last=False)
                _close(old)
        else:
            self._blocks.move_to_end(name)
        return read_block(shm, int(reply["seq"]), sink)

    def close(self) -> None:
        self._reset()
        while self._blocks:
            _name, shm = self._blocks.popitem()
            _close(shm)


def _close(shm: shared_memory.SharedMemory) -> None:
    try:
        shm.close()
    except BufferError:
        pass
