"""RGB to Grayscale: example AiTawan plugin node.

Input : a message with a color image in ``msg.img`` (shared-memory name),
        e.g. from the Camera Input node.
Output: the same message with ``msg.img`` replaced by the grayscale image and
        a small summary in ``msg.payload["grayscale"]``.

Uses only the public SDK (``AiTawan.sdk``) - never Engine internals.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from AiTawan.sdk import BaseNode, NodeMessage, NodeSpec, NodeUserError, ParamSpec, images

METHODS = ["BT.601 (luma)", "BT.709 (HDTV)", "Average"]
CHANNEL_ORDERS = ["BGR (OpenCV / camera)", "RGB"]

# Weights in B, G, R order (frames are converted to BGR order first)
_WEIGHTS_BGR = {
    "BT.601 (luma)": (0.114, 0.587, 0.299),
    "BT.709 (HDTV)": (0.0722, 0.7152, 0.2126),
    "Average": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
}


def to_grayscale(
    frame: np.ndarray,
    method: str = METHODS[0],
    channel_order: str = CHANNEL_ORDERS[0],
    keep_3_channels: bool = False,
) -> np.ndarray:
    """Convert an image to grayscale (pure numpy, no OpenCV needed).

    Accepts H x W (already gray), H x W x 1, H x W x 3 and H x W x 4 (alpha is
    dropped). Keeps the input dtype. Returns H x W, or H x W x 3 when
    ``keep_3_channels`` is set (for nodes that expect 3-channel images).
    """
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise NodeUserError("Input image is empty")

    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3 and frame.shape[2] == 1:
        gray = frame[:, :, 0]
    elif frame.ndim == 3 and frame.shape[2] in (3, 4):
        color = frame[:, :, :3].astype(np.float32)
        if channel_order.startswith("RGB"):
            color = color[:, :, ::-1]  # RGB -> BGR
        weights = np.asarray(_WEIGHTS_BGR.get(method, _WEIGHTS_BGR[METHODS[0]]), dtype=np.float32)
        gray_f = color @ weights
        if np.issubdtype(frame.dtype, np.integer):
            info = np.iinfo(frame.dtype)
            gray = np.clip(np.rint(gray_f), info.min, info.max).astype(frame.dtype)
        else:
            gray = gray_f.astype(frame.dtype)
    else:
        raise NodeUserError(f"Unsupported image shape {tuple(frame.shape)}")

    if keep_3_channels:
        gray = np.repeat(gray[:, :, np.newaxis], 3, axis=2)
    return np.ascontiguousarray(gray)


class RgbToGrayscaleNode(BaseNode):
    """Converts the incoming color image to grayscale."""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="RgbToGrayscaleNode",
            name="RGB to Grayscale",
            category="Image Processing",
            description="Converts the incoming color image (msg.img) to grayscale.",
            params=[
                ParamSpec(
                    name="method",
                    type="select",
                    options=METHODS,
                    default=METHODS[0],
                    label="Conversion Method",
                    description="Luminance weights used for the conversion.",
                ),
                ParamSpec(
                    name="channel_order",
                    type="select",
                    options=CHANNEL_ORDERS,
                    default=CHANNEL_ORDERS[0],
                    label="Input Channel Order",
                    description="Camera / OpenCV frames are BGR.",
                ),
                ParamSpec(
                    name="keep_3_channels",
                    type="bool",
                    default=False,
                    label="Output 3 Channels",
                    description="Repeat the gray value into 3 channels (for nodes that need color input).",
                ),
            ],
            inputs=1,
            outputs=1,
        )

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        if not msg.img:
            raise NodeUserError(
                "No image on the input. Connect an image source (e.g. Camera Input)."
            )
        try:
            frame = images.read(msg.img)
        except Exception as exc:
            raise NodeUserError(f"Cannot read input image '{msg.img}': {exc}") from None

        method = str(self.get_param("method", METHODS[0]))
        order = str(self.get_param("channel_order", CHANNEL_ORDERS[0]))
        keep3 = bool(self.get_param("keep_3_channels", False))

        # CPU work off the Engine event loop
        gray = await self.run_blocking(to_grayscale, frame, method, order, keep3)

        # Reusable per-node shared-memory block (no memory growth while streaming)
        msg.img = images.write(gray, owner=self)
        msg.payload["grayscale"] = {
            "method": method,
            "width": int(gray.shape[1]),
            "height": int(gray.shape[0]),
            "channels": 1 if gray.ndim == 2 else int(gray.shape[2]),
        }
        return msg
