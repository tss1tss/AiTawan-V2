"""Shared-memory image helpers for plugins (AGENTS.md rules 3 & 7).

Images never travel inside ``msg.payload``. A node writes its output frame
into a shared-memory block and puts only the block NAME into ``msg.img``.
Downstream nodes (and the UI's Debug view) read the frame back by name.

    frame = images.read(msg.img)                # -> numpy.ndarray (a copy)
    msg.img = images.write(result, owner=self)  # -> block name

``owner=self`` gives every node its own block that is REUSED for every
frame. Streaming therefore allocates no new memory, and the block is freed
automatically when the node is disposed (redeploy, reload, shutdown).
"""

from __future__ import annotations

import hashlib
from typing import Any, Optional

import numpy as np

from AiTawan.core.shm_manager import SharedMemoryError, SharedMemoryManager


def block_name_for(node_id: str, slot: str = "out") -> str:
    """Deterministic, short (POSIX-safe) block name for a node's output slot."""
    digest = hashlib.sha1(f"{node_id}|{slot}".encode("utf-8")).hexdigest()[:16]
    return f"aitawan_{digest}"


def read(name: Optional[str], copy: bool = True) -> np.ndarray:
    """Read an image by shared-memory block name.

    Returns a private copy by default. Treat input images as read-only: other
    branches of the flow may read the same block.

    Raises:
        ValueError: if ``name`` is empty (the message carries no image).
        SharedMemoryError: if the block cannot be read.
    """
    if not name:
        raise ValueError("Message has no image (msg.img is empty)")
    return SharedMemoryManager.read(name, copy=copy)


def write(image: Any, owner: Any = None, slot: str = "out", name: Optional[str] = None) -> str:
    """Write an image into shared memory and return the block name for ``msg.img``.

    Args:
        image: ``numpy.ndarray`` (H x W or H x W x C).
        owner: the node writing the image (pass ``self``). The block is then
            reused per (node, slot) and released when the node is disposed.
        slot: separate reusable block per logical output (default "out").
        name: explicit block name (advanced; caller must release it).
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"images.write expects a numpy.ndarray, got {type(image).__name__}. "
            "Put JSON data in msg.payload instead."
        )
    image = np.ascontiguousarray(image)
    if name is None and owner is not None:
        name = block_name_for(str(getattr(owner, "node_id", id(owner))), slot)
    written = SharedMemoryManager.write(image, name)
    if owner is not None:
        try:
            owner.__dict__.setdefault("_sdk_shm_blocks", set()).add(written)
        except Exception:
            pass
    return written


def release(name: str) -> bool:
    """Free a block you created with an explicit ``name``."""
    return SharedMemoryManager.release(name)


__all__ = ["read", "write", "release", "block_name_for", "SharedMemoryError"]
