"""iCamera: frames from the iCamera program (industrial cameras) into the flow.

    [input msg] -> ONE frame from iCamera -> shared memory -> [output msg]   (msg.img = BGR image)

iCamera (separate program, started by the user) opens the cameras and holds all camera settings. This box only
chooses the camera: a camera ID set in iCamera (e.g. CAM1 - recommended: a replaced camera only gets the same ID
in iCamera, the flow stays unchanged) or the camera serial. What one message gives depends on the trigger set in iCamera:
    trigger off    the next frame of the running camera
    Software       iCamera triggers the camera once and returns that frame
    Line0..2       waits for the next hardware pulse (Timeout 0 = wait until Stop Flow)

Stream: wire the output back into a Trigger box (Trigger -> iCamera -> Trigger ...).
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

from AiTawan.sdk import BaseNode, NodeMessage, NodeSpec, NodeUserError, ParamSpec, images

from .link import DEFAULT_PORT, ICameraClient, LinkError

STEP_MS = 500              # longest single wait inside iCamera: Stop Flow is noticed within this time
LINK_SLACK_MS = 3000       # extra time for iCamera to answer a request
READ_RETRIES = 3


class ICameraNode(BaseNode):
    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="ICameraNode",
            name="iCamera",
            category="AI Vision",
            description="One frame from a camera opened in the iCamera program: msg.img = BGR.",
            params=[
                ParamSpec(name="camera", type="str", default="", label="Camera (ID or serial)",
                          description="Camera ID set in iCamera (e.g. CAM1) or the serial number of a camera "
                                      "opened in iCamera. Empty = the only camera open in iCamera."),
                ParamSpec(name="timeout_ms", type="int", default=1000, min_value=0, max_value=3_600_000,
                          label="Timeout (ms)",
                          description="Error when no frame comes in time. 0 = wait until Stop Flow "
                                      "(hardware trigger)."),
                ParamSpec(name="port", type="int", default=DEFAULT_PORT, min_value=1024, max_value=65535,
                          label="iCamera port", description="Same as iCamera (default 5590)."),
            ],
            inputs=1,
            outputs=1,
        )

    def __init__(self, node_id: str, **kwargs: Any) -> None:
        self._client: Optional[ICameraClient] = None
        self._lock = threading.Lock()
        self._halt_gen = 0
        self._last: Optional[int] = None        # seq of the newest frame this box got (see server "last")
        self._last_key: Optional[tuple] = None
        super().__init__(node_id, **kwargs)

    def _int(self, name: str, default: int) -> int:
        try:
            return int(self.get_param(name, default))
        except (TypeError, ValueError):
            return default

    def _get_client(self, port: int) -> ICameraClient:
        endpoint = f"tcp://127.0.0.1:{port}"
        if self._client is None or self._client.endpoint != endpoint:
            if self._client is not None:
                self._client.close()
            self._client = ICameraClient(port)
        return self._client

    # -- worker thread -------------------------------------------------------------------------------------
    def _grab(self, gen: int):
        with self._lock:
            camera = str(self.get_param("camera", "") or "").strip()
            timeout_ms = max(0, self._int("timeout_ms", 1000))
            port = self._int("port", DEFAULT_PORT)
            client = self._get_client(port)
            if self._last_key != (camera, port, gen):              # other camera / after Stop Flow: next frame
                self._last, self._last_key = None, (camera, port, gen)
            start = time.monotonic()
            after = None
            retries = 0
            while True:
                if gen != self._halt_gen:
                    return None                                    # Stop Flow
                if timeout_ms:
                    left = timeout_ms - int((time.monotonic() - start) * 1000)
                    if left <= 0:
                        what = f"camera {camera}" if camera else "the camera"
                        raise NodeUserError(f"iCamera: no frame from {what} within {timeout_ms} ms "
                                            "(trigger set in iCamera: check the trigger / signal)")
                    wait = min(STEP_MS, left)
                else:
                    wait = STEP_MS
                req = {"cmd": "grab", "camera": camera, "wait_ms": wait, "after": after, "last": self._last}
                try:
                    reply = client.request(req, wait + LINK_SLACK_MS)
                except LinkError as exc:
                    raise NodeUserError(f"iCamera is not running on port {port} - start iCamera and open the "
                                        f"camera ({exc})") from None
                if reply.get("ok"):
                    # straight from iCamera's block into this box's own block (one copy, on this worker thread)
                    name = client.read_frame(reply, sink=lambda view: images.write(view, owner=self))
                    if name is not None:
                        self._last = int(reply["seq"])
                        return name, dict(reply.get("info") or {}, seq=int(reply["seq"]))
                    retries += 1                                   # block re-used while copying: newest again
                    if retries > READ_RETRIES:
                        raise NodeUserError("iCamera: could not read the frame from shared memory")
                    after = int(reply["seq"]) - 1
                    continue
                if reply.get("code") == "waiting":
                    after = int(reply.get("after", 0))
                    continue
                raise NodeUserError(f"iCamera: {reply.get('error') or reply.get('code') or 'unknown error'}")

    # -- lifecycle -----------------------------------------------------------------------------------------
    def on_flow_halted(self) -> None:
        """Stop Flow: a waiting grab gives up after its current wait (at most STEP_MS)."""
        self._halt_gen += 1

    def dispose(self) -> None:
        super().dispose()
        if self._lock.acquire(timeout=STEP_MS / 1000.0 + 1.0):
            try:
                if self._client is not None:
                    self._client.close()
                    self._client = None
            finally:
                self._lock.release()

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        result = await self.run_blocking(self._grab, self._halt_gen)
        if result is None:
            return None
        name, info = result
        out = msg if msg is not None else NodeMessage()
        out.img = name
        out.payload["camera"] = info
        return out


__all__ = ["ICameraNode"]
