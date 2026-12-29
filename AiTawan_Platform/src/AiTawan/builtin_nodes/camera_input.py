"""Camera (Webcam) Input Node for AiTawan-Platform.

Single-wire behaviour:
    [input msg] -> capture ONE frame -> write it to Shared Memory -> [output msg]

- The node does nothing on its own: it is triggered by an incoming message
  (e.g. Trigger -> Camera -> Debug).
- Streaming = a loop: wire Camera's output back into the Trigger node's input.
  Each frame re-triggers the next capture (Trigger -> Camera -> Trigger ...),
  paced by the camera's frame rate + the scheduler's 1 ms auto-yield.
  Stop Flow breaks the loop and releases the camera.
- Frames never travel over ZMQ: the image goes to a per-node shared-memory block
  (reused every frame, so there is no memory growth) and only its name is sent
  in ``msg.img`` (AGENTS.md rules 3 & 7).
- Blocking OpenCV calls run in a worker thread (AGENTS.md rule 6).
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import sys
import threading
from typing import Any, Optional

from AiTawan.core.base_node import BaseNode, NodeUserError
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec

RESOLUTIONS = ["640x480", "1280x720", "1920x1080"]


def _parse_resolution(value: Any) -> Optional[tuple[int, int]]:
    match = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", str(value or ""))
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


class CameraInputNode(BaseNode):
    """Captures one webcam frame per incoming message and outputs it via shared memory."""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="CameraInputNode",
            name="Camera Input",
            category="AI Vision",
            description=(
                "Captures one frame each time a message arrives and outputs it "
                "(msg.img = shared-memory name). Loop the output back into a "
                "Trigger node to stream continuously."
            ),
            params=[
                ParamSpec(
                    name="camera_index",
                    type="int",
                    default=0,
                    min_value=0,
                    max_value=16,
                    label="Camera Device Index",
                ),
                ParamSpec(
                    name="resolution",
                    type="select",
                    options=RESOLUTIONS,
                    default="640x480",
                    label="Resolution",
                ),
            ],
            inputs=1,
            outputs=1,
        )

    def __init__(self, node_id: str, **kwargs: Any) -> None:
        self._cap: Any = None
        self._cap_config: Optional[tuple[int, str]] = None
        self._lock = threading.Lock()
        self._release_pending = False
        self._halt_gen = 0  # bumped on Stop Flow; stale captures must not reopen
        self._frame_id = 0
        super().__init__(node_id, **kwargs)
        # One shared-memory block per node, overwritten every frame
        # (hashed: POSIX shm names are limited to ~30 chars, ids may be longer)
        digest = hashlib.sha1(self.node_id.encode("utf-8")).hexdigest()[:16]
        self.shm_name = f"aitawan_cam_{digest}"

    # ------------------------------------------------------------------
    # Camera handling (runs in a worker thread)
    # ------------------------------------------------------------------

    def _config(self) -> tuple[int, str]:
        try:
            index = int(self.get_param("camera_index", 0) or 0)
        except (TypeError, ValueError):
            index = 0
        return index, str(self.get_param("resolution", "640x480") or "640x480")

    def _open_locked(self, cv2: Any) -> None:
        """(Re)open the capture device if closed or its settings changed."""
        config = self._config()
        if self._cap is not None and self._cap_config == config and self._cap.isOpened():
            return
        self._release_locked()

        index, resolution = config
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            raise NodeUserError(
                f"Cannot open camera index {index}. Is a webcam connected "
                "and not in use by another application?"
            )
        size = _parse_resolution(resolution)
        if size is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        # Keep latency low: we want the newest frame, not a queued one
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self._cap = cap
        self._cap_config = config

    def _release_locked(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = None
        self._cap_config = None
        self._release_pending = False

    def _capture_frame(self, gen: int) -> Any:
        """Grab one BGR frame (blocking - call via asyncio.to_thread).

        Returns None if Stop Flow happened after this capture was scheduled
        (the camera is then NOT reopened).
        """
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise NodeUserError(
                "OpenCV (opencv-python-headless) is not installed."
            ) from exc

        with self._lock:
            if gen != self._halt_gen:
                return None
            self._open_locked(cv2)
            ok, frame = self._cap.read()
            if self._release_pending or gen != self._halt_gen:
                self._release_locked()
        if not ok or frame is None:
            raise NodeUserError(
                f"Camera index {self._config()[0]} returned no frame."
            )
        return frame

    # ------------------------------------------------------------------
    # Lifecycle hooks
    # ------------------------------------------------------------------

    def on_flow_halted(self) -> None:
        """Stop Flow: release the webcam (non-blocking)."""
        self._halt_gen += 1
        if self._lock.acquire(timeout=0.05):
            try:
                self._release_locked()
            finally:
                self._lock.release()
        else:
            # A capture is in progress in the worker thread; it releases after it.
            self._release_pending = True

    def dispose(self) -> None:
        self.on_flow_halted()
        try:
            from AiTawan.core.shm_manager import SharedMemoryManager

            SharedMemoryManager.release(self.shm_name)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        from AiTawan.core.shm_manager import SharedMemoryManager

        frame = await asyncio.to_thread(self._capture_frame, self._halt_gen)
        if frame is None:
            return None  # flow was stopped meanwhile
        shm_name = await asyncio.to_thread(SharedMemoryManager.write, frame, self.shm_name)

        self._frame_id += 1
        height, width = frame.shape[:2]
        out = msg if msg is not None else NodeMessage()
        out.img = shm_name
        out.payload["camera"] = {
            "index": self._config()[0],
            "frame_id": self._frame_id,
            "width": int(width),
            "height": int(height),
        }
        return out


__all__ = ["CameraInputNode"]
