"""AutoTrigger Node for AiTawan-Platform.

Behaviour (ARCHITECTURE RULE):
- Start/Stop Flow only authorize execution; they never start the data flow.
- The AutoTrigger NODE itself initiates the flow: it emits ONE output
  automatically per platform session (i.e. when the platform is opened),
  as soon as it is present in an authorized flow.
- Like a manual Trigger, it can also be fired by the canvas Play button.
- It has ONE input port: a message arriving on it re-fires the AutoTrigger and
  is passed through, so e.g. Camera -> AutoTrigger loops stream automatically
  from platform start until Off.
- Stop -> Start within the same session does NOT re-fire it automatically.
"""

import datetime
from typing import Any, Optional

from AiTawan.core.base_node import BaseNode
from AiTawan.messages.schemas import NodeMessage, NodeSpec


class AutoTriggerNode(BaseNode):
    """Source node that fires automatically once per platform session."""

    is_trigger_source = True
    _SESSION_KEY = "autotrigger_fired"

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="AutoTriggerNode",
            name="Auto Trigger",
            category="Core",
            description=(
                "Automatically emits one output when the platform is opened "
                "(once the flow is authorized). Can also be fired manually, and a "
                "message on its input re-fires it (loop an output back to stream)."
            ),
            params=[],
            inputs=1,
            outputs=1,
        )

    def on_flow_authorized(self, session: dict[str, Any]) -> Optional[NodeMessage]:
        """Self-initiate exactly once per platform session (engine lifetime)."""
        fired: set[str] = session.setdefault(self._SESSION_KEY, set())
        if self.node_id in fired:
            return None
        fired.add(self.node_id)
        return NodeMessage()

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        """Emit a trigger message; an incoming wire message is passed through
        (payload AND msg.img), so AutoTrigger can sit inside a loop."""
        out_msg = msg if msg is not None else NodeMessage()
        now_dt = datetime.datetime.now()
        out_msg.payload["triggered"] = True
        out_msg.payload["trigger_time"] = now_dt.timestamp()
        out_msg.payload["timestamp"] = now_dt.isoformat()
        out_msg.payload["source"] = "AutoTrigger"
        return out_msg


__all__ = ["AutoTriggerNode"]
