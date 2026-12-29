"""Gray: built-in node (exported from plugin 'gray' by the Node Builder).

Settings and ports were generated from the design; edit this file like any built-in node.
"""

from __future__ import annotations

# --- spec (was node_spec.py) ---

from dataclasses import dataclass
from typing import Any, Optional

from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec
from AiTawan.core.base_node import NodeUserError

NODE_TYPE = 'GrayNode'

# Inputs / outputs in port order (top to bottom on the box)
INPUTS = ('input',)
OUTPUTS = ('result', 'out_2')
#   output 1  result: Result - Original
#   output 2  out_2: Output 2 - Convert to Gray


@dataclass
class Settings:
    """Values from the settings dialog of the box (one variable per setting)."""

    pass  # no settings yet: add them in the Node Builder (Settings tab)


def _value(kind: str, value: Any, default: Any) -> Any:
    try:
        if kind == 'int':
            return int(value)
        if kind == 'float':
            return float(value)
        if kind == 'bool':
            return value if isinstance(value, bool) else str(value).strip().lower() in ('1', 'true', 'on', 'yes')
        return '' if value is None else str(value)
    except (TypeError, ValueError):
        return default


def read_settings(node: Any) -> Settings:
    """Current values of the settings of ``node`` as typed variables (s.<name>)."""
    return Settings(
    )


def pack_outputs(**messages: Optional[NodeMessage]) -> list:
    """pack_outputs(result=msg, original=other) -> one entry per output for the Engine.

    An output that is not named gets nothing.
    """
    unknown = [name for name in messages if name not in OUTPUTS]
    if unknown:
        raise NodeUserError(f"pack_outputs(): unknown output name(s) {unknown}; outputs are {list(OUTPUTS)}")
    return [messages.get(name) for name in OUTPUTS]


def build_spec() -> NodeSpec:
    return NodeSpec(
        node_type=NODE_TYPE,
        name='Gray',
        category='Image Processing',
        description='',
        inputs=1,
        outputs=2,
        inputs_info=[{'key': 'input', 'label': 'Input', 'description': 'Message from the previous box: image in msg.img, data in msg.payload'}],
        outputs_info=[{'key': 'result', 'label': 'Result', 'description': 'Original'}, {'key': 'out_2', 'label': 'Output 2', 'description': 'Convert to Gray'}],
        params=[],
    )

# --- code (was nodes.py) ---


###### Add ######
import cv2

import numpy as np

from AiTawan.core.base_node import BaseNode, NodeUserError
from AiTawan.messages.schemas import NodeMessage, NodeSpec
from AiTawan.sdk import images


def process_image(frame: np.ndarray, s: Settings) -> np.ndarray:
    """Change the image here. Runs in a worker thread, so slow work is fine.

    frame: H x W x 3 uint8 in BGR order (OpenCV / camera), or H x W for gray images.
    Return the new image (numpy array). Example with OpenCV:
        import cv2
        return cv2.GaussianBlur(frame, (5, 5), 0)
    """
    # Settings of this box (variables):
    #   (no settings yet - add them in the Settings tab, then use s.<name>)
    result = frame.copy()  # TODO: your image processing
    return result

################# My function ##################
def to_gray(image: np.ndarray) -> np.ndarray:
    """Gray image; an image that is already gray is returned as it is."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class GrayNode(BaseNode):
    """Gray"""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return build_spec()

    def settings(self) -> Settings:
        """Current settings as variables: s = self.settings(); s.<name>."""
        return read_settings(self)

    async def process(self, msg: NodeMessage):
        if not msg.img:
            raise NodeUserError("No image on the input - connect an image source "
                                "(e.g. Camera Input or Image Slide).")
        try:
            frame = images.read(msg.img)
        except Exception as exc:
            raise NodeUserError(f"Cannot read the input image: {exc}") from None
        original = msg.model_copy(deep=True)  # the message as it arrived

        result = await self.run_blocking(process_image, frame, self.settings())
        if not isinstance(result, np.ndarray) or result.size == 0:
            raise NodeUserError("process_image() must return an image (numpy array)")

        gray = await self.run_blocking(to_gray, result)

        # output 2: a copy of the message carrying the gray image (its own memory block: slot="gray")
        gray_msg = msg.model_copy(deep=True)
        gray_msg.img = images.write(gray, owner=self, slot="gray")

        msg.img = images.write(result, owner=self)  # one reusable memory block per box
        msg.payload['Image size'] = {"width": int(result.shape[1]), "height": int(result.shape[0])}

        return pack_outputs(result=msg, out_2=gray_msg)
