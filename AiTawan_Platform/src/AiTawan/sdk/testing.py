"""Helpers for unit-testing plugin nodes without the UI or a running Engine.

    from AiTawan.sdk.testing import load_plugin, run_node, make_image_message

    nodes = load_plugin(PLUGIN_FOLDER)       # load the folder exactly like the platform (.py or compiled)
    msg = make_image_message(frame)          # puts frame into shared memory
    out = run_node(nodes["MyBoxNode"]("n1"), msg)   # runs process() (+ timestamp)

    sent = capture_emits(node)               # SDK 1.2: what the box sends later with self.emit()
    ...; assert sent[0][0].payload[...]      # each entry = one emit, normalized like the Engine does
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from AiTawan.core.base_node import BaseNode
from AiTawan.messages.schemas import NodeMessage
from AiTawan.sdk import images


def make_image_message(frame: np.ndarray, payload: Optional[dict[str, Any]] = None,
                       slot: str = "test_input") -> NodeMessage:
    """Build a NodeMessage carrying ``frame`` via shared memory.

    The block name contains the process id: a plugin's tests often run in a child process (pytest started by
    the platform tests) while the parent still holds its own test block - one shared name made the child's
    create fail (Windows: "FF" in tests/test_plugin_standard.py).
    """
    name = images.write(frame, name=images.block_name_for(f"__sdk_testing__{os.getpid()}", slot))
    return NodeMessage(payload=dict(payload or {}), img=name)


def run_node(node: BaseNode, msg: Optional[NodeMessage] = None) -> Any:
    """Run one ``process`` call exactly as the Engine does (result check + timestamp).

    Returns ``None``, one ``NodeMessage``, or a list (one entry per output) for nodes
    that route to a specific output.
    """
    return asyncio.run(node.process_wrapper(msg or NodeMessage()))


def capture_emits(node: BaseNode) -> list[Any]:
    """Make ``node.emit()`` work without an Engine: every emitted result is appended to the returned list.

    Entries are normalized like the Engine does (one ``NodeMessage`` or a list with one entry per output,
    timestamp added). ``emit`` is thread-safe here too (list.append).
    """
    sent: list[Any] = []

    def _collect(n: BaseNode, out: Any) -> bool:
        normalized = BaseNode.normalize_output(n, out)
        if normalized is None:
            return False
        sent.append(normalized)
        return True

    node.__dict__["_emitter"] = _collect
    return sent


def load_plugin(folder: Union[str, Path]) -> dict[str, type[BaseNode]]:
    """Load ONE plugin folder with the platform's own loader (all checks); returns {node_type: class}.

    Raises RuntimeError with the loader's reasons when the plugin does not load (added in SDK 1.1).
    """
    from AiTawan.core.node_registry import NodeRegistry  # noqa: PLC0415
    from AiTawan.core.plugin_loader import PluginLoader  # noqa: PLC0415

    folder = Path(folder).resolve()
    loader = PluginLoader(plugin_dir=folder.parent, registry=NodeRegistry())
    status, classes = loader._load_package(folder)  # noqa: SLF001 - one folder only, same pipeline
    if status.state != "loaded":
        raise RuntimeError(f"plugin '{folder.name}' did not load ({status.state}): " + "; ".join(status.errors))
    return {cls.define_spec().node_type: cls for cls in classes}


__all__ = ["run_node", "make_image_message", "load_plugin", "capture_emits"]
