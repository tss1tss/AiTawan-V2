"""My Box - TEMPLATE of an AiTawan Platform plugin box (docs/PLUGIN_STANDARD.md).

    [input msg] -> threshold msg.img -> [output msg]   (msg.img = result, msg.payload["my_box"] = numbers)

Keep this file thin: the box (settings, messages, errors) lives here; the image work lives in processing.py as plain
functions (easy to test, no platform needed). Everything here also works when the plugin is compiled to .pyd.
"""

from __future__ import annotations

from typing import Any, Optional

from AiTawan.sdk import BaseNode, NodeMessage, NodeSpec, NodeUserError, ParamSpec, images

from .processing import MODES, threshold_image

PAYLOAD_KEY = "my_box"          # this box's own key in msg.payload (never overwrite other boxes' keys)


class MyBoxNode(BaseNode):
    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="MyBoxNode",                      # unique, never change after release (flows store it)
            name="My Box",
            category="My Boxes",
            description="Threshold the image: pixels brighter than the threshold become white.",
            params=[
                ParamSpec(name="threshold", type="int", default=128, min_value=0, max_value=255,
                          label="Threshold", description="0-255"),
                ParamSpec(name="mode", type="select", options=list(MODES), default="Binary", label="Mode"),
                ParamSpec(name="keep_color", type="bool", default=False, label="Keep color",
                          description="Output BGR (3 channels) instead of gray"),
            ],
            inputs=1,
            outputs=1,
        )

    def __init__(self, node_id: str, **kwargs: Any) -> None:
        # state that must exist before the base class applies the settings goes here
        super().__init__(node_id, **kwargs)

    def _settings(self) -> dict:
        """Read every setting once per message, with safe fallbacks (values come from the UI as text/numbers)."""
        try:
            threshold = int(self.get_param("threshold", 128))
        except (TypeError, ValueError):
            threshold = 128
        mode = str(self.get_param("mode", "Binary") or "Binary")
        return {"threshold": max(0, min(255, threshold)), "mode": mode if mode in MODES else "Binary",
                "keep_color": bool(self.get_param("keep_color", False))}

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        if not msg.img:
            raise NodeUserError("My Box needs an image (connect a camera / image box before it)")
        frame = images.read(msg.img)                                    # a private copy
        s = self._settings()
        result, info = await self.run_blocking(threshold_image, frame, s["threshold"], s["mode"], s["keep_color"])
        msg.img = images.write(result, owner=self)                      # one reusable block per box
        msg.payload[PAYLOAD_KEY] = info                                 # small JSON values only
        return msg

    # Optional hooks (delete if not needed):
    # def on_flow_halted(self) -> None:   Stop Flow - release cameras / files quickly, never block
    # def dispose(self) -> None:          box removed - free everything, then super().dispose()


__all__ = ["MyBoxNode"]
