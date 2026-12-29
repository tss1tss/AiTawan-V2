"""Shared Memory Manager for high-speed IPC of OpenCV / numpy image arrays.

STRICT AGENTS.md RULE 7:
Shared memory is EXCLUSIVELY for handling raw OpenCV images (numpy.ndarray).
Do NOT use it for JSON, strings, or dicts. Standard dictionaries (payloads)
MUST travel normally via ZMQ.
"""

import atexit
import json
import logging
import struct
import threading
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Magic identifier for AiTawan Image Shared Memory blocks (4 bytes)
MAGIC_HEADER = b"AIMG"
HEADER_SIZE = 256  # 4 bytes magic + 4 bytes json_len + padded JSON metadata


class SharedMemoryError(Exception):
    """Exception raised for shared memory errors in AiTawan."""

    pass


class SharedMemoryManager:
    """Manages shared memory blocks strictly for numpy.ndarray (OpenCV images).

    Passes only memory block names ('shm_name') over IPC / ZMQ, eliminating
    image serialization overhead and enabling real-time processing.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._created_blocks: dict[str, SharedMemory] = {}
        self._attached_blocks: dict[str, SharedMemory] = {}

    def write_image(self, image: Any, name: Optional[str] = None) -> str:
        """Allocate or reuse a shared memory block and write an image into it.

        Args:
            image: The image array to store. Must be an instance of numpy.ndarray.
            name: Optional explicit name for the shared memory block.

        Returns:
            str: The name (shm_name) of the shared memory block.

        Raises:
            TypeError: If the input is not a numpy.ndarray (enforcing AGENTS.md Rule 7).
        """
        if not isinstance(image, np.ndarray):
            raise TypeError(
                f"STRICT SHARED MEMORY RULE VIOLATION (AGENTS.md Rule 7): "
                f"Shared memory is EXCLUSIVELY for numpy.ndarray (OpenCV images). "
                f"Attempted to allocate shared memory for type: '{type(image).__name__}'. "
                f"JSON, strings, and standard dictionaries must travel normally via ZMQ."
            )

        metadata = {
            "shape": list(image.shape),
            "dtype": image.dtype.str,
        }
        meta_bytes = json.dumps(metadata).encode("utf-8")
        max_meta_len = HEADER_SIZE - 8  # 4 bytes magic + 4 bytes length
        if len(meta_bytes) > max_meta_len:
            raise ValueError(
                f"Image metadata size ({len(meta_bytes)} bytes) exceeds available header limit ({max_meta_len} bytes)."
            )

        total_bytes = HEADER_SIZE + image.nbytes

        with self._lock:
            shm: Optional[SharedMemory] = None

            # If name is specified and already exists in our tracking with enough capacity, reuse it
            if name and name in self._created_blocks:
                existing = self._created_blocks[name]
                if existing.size >= total_bytes:
                    shm = existing
                else:
                    # Existing block is too small; close and re-create
                    try:
                        existing.close()
                        existing.unlink()
                    except Exception:
                        pass
                    del self._created_blocks[name]

            if shm is None:
                shm = SharedMemory(name=name, create=True, size=total_bytes)
                self._created_blocks[shm.name] = shm

            # Write header: Magic (4B) + length (4B) + JSON + padding
            shm.buf[:4] = MAGIC_HEADER
            shm.buf[4:8] = struct.pack("<I", len(meta_bytes))
            shm.buf[8 : 8 + len(meta_bytes)] = meta_bytes
            padding_len = HEADER_SIZE - (8 + len(meta_bytes))
            if padding_len > 0:
                shm.buf[8 + len(meta_bytes) : HEADER_SIZE] = b"\x00" * padding_len

            # Write image data at offset HEADER_SIZE
            dest_arr = np.ndarray(
                shape=image.shape,
                dtype=image.dtype,
                buffer=shm.buf[HEADER_SIZE : HEADER_SIZE + image.nbytes],
            )
            dest_arr[:] = image[:]

            return shm.name

    def read_image(self, shm_name: str, copy: bool = True) -> np.ndarray:
        """Read a numpy image from a shared memory block.

        Args:
            shm_name: The name of the shared memory block.
            copy: If True, copies array data into process memory and closes
                  the shm handle immediately. If False, returns a view backed
                  by shared memory.

        Returns:
            np.ndarray: The reconstructed image array.

        Raises:
            SharedMemoryError: If header validation fails or block cannot be accessed.
        """
        try:
            shm = SharedMemory(name=shm_name)
        except Exception as exc:
            raise SharedMemoryError(
                f"Failed to open shared memory block '{shm_name}': {exc}"
            ) from exc

        try:
            if bytes(shm.buf[:4]) != MAGIC_HEADER:
                raise SharedMemoryError(
                    f"Shared memory block '{shm_name}' has invalid magic header; not an AiTawan image block."
                )

            meta_len = struct.unpack("<I", bytes(shm.buf[4:8]))[0]
            if meta_len > (HEADER_SIZE - 8):
                raise SharedMemoryError(
                    f"Invalid metadata length ({meta_len}) in shared memory header."
                )

            raw_meta = bytes(shm.buf[8 : 8 + meta_len]).decode("utf-8")
            metadata = json.loads(raw_meta)

            shape = tuple(metadata["shape"])
            dtype = np.dtype(metadata["dtype"])
            expected_nbytes = int(np.prod(shape)) * dtype.itemsize

            arr = np.ndarray(
                shape=shape,
                dtype=dtype,
                buffer=shm.buf[HEADER_SIZE : HEADER_SIZE + expected_nbytes],
            )

            if copy:
                img_copy = arr.copy()
                shm.close()
                return img_copy
            else:
                with self._lock:
                    self._attached_blocks[shm_name] = shm
                return arr
        except Exception:
            if copy:
                try:
                    shm.close()
                except Exception:
                    pass
            raise

    def release_image(self, shm_name: str) -> bool:
        """Release, close, and unlink a shared memory block.

        Args:
            shm_name: Name of the shared memory block to release.

        Returns:
            bool: True if released successfully, False otherwise.
        """
        with self._lock:
            shm = self._created_blocks.pop(shm_name, None)
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except Exception:
                    pass
                return True

            attached = self._attached_blocks.pop(shm_name, None)
            if attached is not None:
                try:
                    attached.close()
                except Exception:
                    pass
                return True

        # If not tracked locally, attempt external open and release
        try:
            temp_shm = SharedMemory(name=shm_name)
            temp_shm.close()
            temp_shm.unlink()
            return True
        except Exception:
            return False

    def exists(self, shm_name: str) -> bool:
        """Check whether a shared memory block exists and is accessible."""
        try:
            temp = SharedMemory(name=shm_name)
            temp.close()
            return True
        except Exception:
            return False

    def cleanup(self) -> None:
        """Release and close all tracked shared memory blocks."""
        with self._lock:
            for shm in list(self._created_blocks.values()):
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except Exception:
                    pass
            self._created_blocks.clear()

            for shm in list(self._attached_blocks.values()):
                try:
                    shm.close()
                except Exception:
                    pass
            self._attached_blocks.clear()

    def __enter__(self) -> "SharedMemoryManager":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.cleanup()

    # Class-level convenience interface using a singleton instance
    @classmethod
    def write(cls, image: Any, name: Optional[str] = None) -> str:
        """Class-level helper for writing an image to shared memory."""
        return _global_manager.write_image(image, name)

    @classmethod
    def read(cls, shm_name: str, copy: bool = True) -> np.ndarray:
        """Class-level helper for reading an image from shared memory."""
        return _global_manager.read_image(shm_name, copy)

    @classmethod
    def release(cls, shm_name: str) -> bool:
        """Class-level helper for releasing an image from shared memory."""
        return _global_manager.release_image(shm_name)

    @classmethod
    def clear_all(cls) -> None:
        """Class-level helper for releasing all shared memory blocks."""
        _global_manager.cleanup()


# Default singleton instance
_global_manager = SharedMemoryManager()
atexit.register(_global_manager.cleanup)

__all__ = ["SharedMemoryManager", "SharedMemoryError"]
