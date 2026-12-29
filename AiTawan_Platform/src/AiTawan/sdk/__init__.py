"""AiTawan Plugin SDK: the ONLY API plugins should import.

    from AiTawan.sdk import BaseNode, NodeMessage, NodeSpec, ParamSpec, NodeUserError, images, connections

This facade is versioned (``SDK_VERSION``, SemVer). Minor releases only add
features, and breaking changes bump the major version. Plugins declare the
range they support in ``plugin.json`` (``"sdk_version": ">=1.0,<2.0"``).
Importing ``AiTawan.core.*`` directly is unsupported and flagged by the loader.

What a node gets from ``BaseNode``:
    define_spec()             -> NodeSpec: ports + ParamSpec list (auto settings UI)
    async process(msg)        -> NodeMessage | None (None stops this path), or a list with
                                 one entry per output: [msg, None] = output 1 only
    self.get_param(name)      current parameter value
    await self.run_blocking(fn, *args)   CPU-heavy work off the event loop
    self.set_status(text)     live status shown on the canvas
    self.logger               per-node logger
    raise NodeUserError(msg)  node turns red with a readable message
    hooks: on_flow_authorized(session), on_flow_halted(), dispose()
    self.emit(msg)            send a result later, from a background thread / task (SDK 1.2)

Modules: ``images`` (shared-memory frames), ``connections`` (database connection profiles, SDK 1.2).
"""

from AiTawan.core.base_node import BaseNode, NodeUserError
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec
from AiTawan.sdk import connections, images
from AiTawan.sdk.version import SDK_VERSION

__all__ = [
    "SDK_VERSION",
    "BaseNode",
    "NodeUserError",
    "NodeMessage",
    "NodeSpec",
    "ParamSpec",
    "images",
    "connections",
]
