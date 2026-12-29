"""Delay Node for AiTawan-Platform.

Pauses message execution for a configured duration before forwarding to downstream nodes.
"""

import asyncio
from typing import Optional

from AiTawan.core.base_node import BaseNode
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec


class DelayNode(BaseNode):
    """Delay node that pauses single-wire message flow for delay_ms milliseconds."""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="DelayNode",
            name="Delay",
            category="Core",
            description="Pauses message propagation for a specified number of milliseconds.",
            params=[
                ParamSpec(
                    name="delay_ms",
                    type="int",
                    default=1000,
                    min_value=0,
                    max_value=600000,
                    step=100,
                    label="Delay (ms)",
                    description="Delay duration in milliseconds.",
                )
            ],
            inputs=1,
            outputs=1,
        )

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        delay_ms = self.get_param("delay_ms", 1000)
        try:
            delay_sec = max(0.0, float(delay_ms) / 1000.0)
        except (ValueError, TypeError):
            delay_sec = 1.0

        if delay_sec > 0:
            await asyncio.sleep(delay_sec)

        return msg


__all__ = ["DelayNode"]
