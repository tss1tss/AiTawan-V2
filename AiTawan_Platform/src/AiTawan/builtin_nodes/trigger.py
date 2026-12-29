"""Manual Trigger Node for AiTawan-Platform.

Starts a flow ONLY when the user presses its Play button (while the flow is
authorized by Start Flow).

It also has ONE input port: a message arriving on the input re-fires the
Trigger and is passed through (payload AND image). Wiring a node's output back
into the Trigger creates a continuous loop, e.g. a webcam stream:

    Trigger -> Camera Input -> Debug
       ^            |
       +------------+          (runs until Stop Flow)
"""

import datetime
from typing import Optional

from AiTawan.core.base_node import BaseNode
from AiTawan.messages.schemas import NodeMessage, NodeSpec


class TriggerNode(BaseNode):
    """Source node that executes only upon manual user trigger."""

    is_trigger_source = True

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="TriggerNode",
            name="Trigger",
            category="Core",
            description=(
                "Starts the flow when its Play button is pressed. A message on its "
                "input re-fires it (loop back an output to run continuously)."
            ),
            params=[],
            inputs=1,
            outputs=1,
        )

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        """Produce trigger message upon manual activation with timestamp."""
        # Pass the incoming message through (keeps payload + msg.img for loops)
        out_msg = msg if msg is not None else NodeMessage()
        now_dt = datetime.datetime.now()
        out_msg.payload["triggered"] = True
        out_msg.payload["trigger_time"] = now_dt.timestamp()
        out_msg.payload["timestamp"] = now_dt.isoformat()
        out_msg.payload["source"] = "ManualTrigger"
        return out_msg


__all__ = ["TriggerNode"]
