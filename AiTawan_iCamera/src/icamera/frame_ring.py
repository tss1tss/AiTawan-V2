"""Frames for the platform: a small ring of shared-memory blocks per camera (written by iCamera only).

Block layout (little endian), the SAME in plugin/icamera/link.py (reader):

    offset  0  4s   magic  b"ICAM"
            4  u32  layout version (1)
            8  u64  seq     0 while the block is being written, then the frame number of iCamera's session
           16  u32  height
           20  u32  width
           24  u32  channels
           28  u32  reserved
           32  u64  nbytes
           64  ...  pixels (uint8, H x W x C, C-contiguous)

A reply to the platform names the block and the seq. The reader copies the pixels and checks that seq is still the
same afterwards (a "seqlock"), so a block re-used while copying is detected and the frame is requested again.
The ring has SLOTS blocks per camera, so a block is only re-used after SLOTS further replies for that camera.
"""

from __future__ import annotations

import hashlib
import struct
import sys
from multiprocessing import shared_memory
from typing import Optional

import numpy as np

MAGIC = b"ICAM"
LAYOUT = 1
HEADER = struct.Struct("<4sIQIIIIQ")      # 40 bytes, padded to 64
HEADER_SIZE = 64
SEQ_OFFSET = 8
SLOTS = 4


def block_prefix(serial: str) -> str:
    return "aitawan_icam_" + hashlib.sha1(serial.encode("utf-8")).hexdigest()[:10]


class FrameRing:
    """Writer side (iCamera). Not thread-safe: the server writes from one thread."""

    def __init__(self, serial: str, slots: int = SLOTS):
        self.prefix = block_prefix(serial)
        self.slots: list[Optional[shared_memory.SharedMemory]] = [None] * slots
        self.next = 0
        self.gen = 0

    def _block(self, index: int, size: int) -> shared_memory.SharedMemory:
        shm = self.slots[index]
        if shm is not None and shm.size >= size:
            return shm
        if shm is not None:
            _drop(shm, unlink=True)
        self.gen += 1                                   # a new name: a reader never maps a resized block by mistake
        shm = shared_memory.SharedMemory(name=f"{self.prefix}_{index}_{self.gen}", create=True, size=size)
        self.slots[index] = shm
        return shm

    def write(self, seq: int, img: np.ndarray) -> dict:
        """Store one frame; returns the reply fields for the platform."""
        if img.dtype != np.uint8:
            raise TypeError("frames are uint8")
        img = np.ascontiguousarray(img)
        h, w = img.shape[:2]
        c = 1 if img.ndim == 2 else int(img.shape[2])
        index = self.next
        self.next = (self.next + 1) % len(self.slots)
        shm = self._block(index, HEADER_SIZE + img.nbytes)
        buf = shm.buf
        struct.pack_into("<Q", buf, SEQ_OFFSET, 0)                       # "being written"
        buf[HEADER_SIZE:HEADER_SIZE + img.nbytes] = img.reshape(-1).data
        buf[:HEADER.size] = HEADER.pack(MAGIC, LAYOUT, 0, h, w, c, 0, img.nbytes)
        struct.pack_into("<Q", buf, SEQ_OFFSET, int(seq))                # valid
        return {"shm": shm.name.lstrip("/"), "seq": int(seq), "shape": [h, w, c] if img.ndim == 3 else [h, w],
                "dtype": "uint8"}

    def close(self) -> None:
        for i, shm in enumerate(self.slots):
            if shm is not None:
                _drop(shm, unlink=True)
            self.slots[i] = None


def _drop(shm: shared_memory.SharedMemory, unlink: bool) -> None:
    try:
        shm.close()
    except BufferError:            # a numpy view is still alive somewhere; the OS frees it with the process
        pass
    if unlink:
        try:
            shm.unlink()
        except FileNotFoundError:
            pass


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


def read_block(shm: shared_memory.SharedMemory, seq: int) -> Optional[np.ndarray]:
    """Copy of the frame, or None when the block no longer holds frame ``seq`` (re-used while copying)."""
    buf = shm.buf
    magic, layout, seq1, h, w, c, _r, nbytes = HEADER.unpack_from(buf, 0)
    if magic != MAGIC or layout != LAYOUT or seq1 != seq or nbytes != h * w * c:
        return None
    img = np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=HEADER_SIZE).copy()
    (seq2,) = struct.unpack_from("<Q", buf, SEQ_OFFSET)
    if seq2 != seq:
        return None
    return img.reshape((h, w, c) if c > 1 else (h, w))
