"""Debug Node for AiTawan-Platform.

Pass-through node that broadcasts JSON payload data and shared memory image references
via ZMQ PUB for visual rendering on the canvas.
"""

from typing import Optional

from AiTawan.core.base_node import BaseNode
from AiTawan.messages.schemas import NodeMessage, NodeSpec


class DebugNode(BaseNode):
    """Pass-through node broadcasting payload and image shared memory references for live canvas inspection."""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="DebugNode",
            name="Debug",
            category="Core",
            description="Inspects and renders incoming payload text and shared memory image on the canvas.",
            params=[],
            inputs=1,
            outputs=1,
        )

    def __init__(self, node_id: str, **kwargs) -> None:
        super().__init__(node_id, **kwargs)
        self.last_payload: dict = {}
        self.last_img: Optional[str] = None

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        self.last_payload = msg.payload
        self.last_img = msg.img

        debug_info = {
            "payload": msg.payload,
            "img": msg.img,
        }
        # Publish debug data via status event
        self.set_status("debug", error=None, data=debug_info)
        return msg


__all__ = ["DebugNode"]
