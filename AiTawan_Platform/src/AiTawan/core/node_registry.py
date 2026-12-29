"""Node registry for AiTawan-Platform.

Maintains mapping of node_type strings to BaseNode subclasses.
Supports built-in nodes and dynamically loaded external plugins.
"""

import logging
from pathlib import Path
from typing import Any, Optional, Type, Union

from AiTawan.core.base_node import BaseNode
from AiTawan.messages.schemas import NodeSpec

logger = logging.getLogger(__name__)


class NodeRegistry:
    """Registry maintaining available node classes and their specifications."""

    def __init__(self, auto_load_builtins: bool = True) -> None:
        self._classes: dict[str, Type[BaseNode]] = {}
        self._specs: dict[str, NodeSpec] = {}
        # node_type -> "builtin" | "plugin"   (drives the UI's Original / Plugins tabs)
        self._origins: dict[str, str] = {}
        # node_type -> folder of the plugin .py file (for plugin icon lookup)
        self._source_dirs: dict[str, Path] = {}
        # node_type -> plugin id (None for built-ins)
        self._plugin_ids: dict[str, str] = {}
        # plugin id -> PluginStatus (filled by the PluginLoader; GetPluginStatus)
        self.plugin_statuses: dict[str, Any] = {}
        self._builtins_loaded = False
        if auto_load_builtins:
            self._ensure_builtins()

    def _ensure_builtins(self) -> None:
        if self._builtins_loaded:
            return
        try:
            import AiTawan.builtin_nodes as _builtin_pkg
        except Exception as exc:  # a broken built-in must not hide every other node silently
            logger.error(f"Built-in nodes could not be imported: {exc}", exc_info=True)
            return
        nodes = getattr(_builtin_pkg, "BUILTIN_NODES", None)
        if nodes is None:
            # The package is still being imported (e.g. "import AiTawan.builtin_nodes.ai_models" ran
            # first and reached this registry through AiTawan.core): try again on the next call.
            return
        # Built-in icons live next to the built-in node code
        builtin_dir = Path(_builtin_pkg.__file__).resolve().parent
        for node_cls in nodes:
            try:
                self.register(node_cls, source_dir=builtin_dir)
            except Exception as exc:
                logger.error(f"Built-in node {getattr(node_cls, '__name__', node_cls)} skipped: {exc}")
        self._builtins_loaded = True

    def register(
        self,
        node_cls: Type[BaseNode],
        overwrite: bool = True,
        origin: str = "builtin",
        source_dir: Optional[Union[str, Path]] = None,
        plugin_id: Optional[str] = None,
        category: Optional[str] = None,
    ) -> None:
        """Register a BaseNode subclass.

        Args:
            origin: "builtin" (shipped with the app) or "plugin" (external folder).
            source_dir: Folder of the plugin file; used to resolve its icon.
            plugin_id: Owning plugin (plugins only).
            category: Library category override (e.g. from plugin.json).
        """
        if not issubclass(node_cls, BaseNode):
            raise TypeError(f"Class '{node_cls.__name__}' must inherit from BaseNode")

        spec = node_cls.define_spec()
        node_type = spec.node_type

        if node_type in self._classes and not overwrite:
            logger.warning(f"Node type '{node_type}' is already registered. Skipping.")
            return

        if category:
            spec.category = category
        self._classes[node_type] = node_cls
        self._specs[node_type] = spec
        self._origins[node_type] = origin
        if plugin_id:
            self._plugin_ids[node_type] = plugin_id
        else:
            self._plugin_ids.pop(node_type, None)
        if source_dir is not None:
            self._source_dirs[node_type] = Path(source_dir)
        else:
            self._source_dirs.pop(node_type, None)
        logger.debug(f"Registered node type '{node_type}' ({node_cls.__name__})")

    def unregister(self, node_type: str) -> None:
        """Remove a node type from the registry."""
        self._classes.pop(node_type, None)
        self._specs.pop(node_type, None)
        self._origins.pop(node_type, None)
        self._source_dirs.pop(node_type, None)
        self._plugin_ids.pop(node_type, None)

    def plugin_of(self, node_type: str) -> Optional[str]:
        """Id of the plugin providing ``node_type`` (None for built-ins)."""
        return self._plugin_ids.get(node_type)

    def plugin_node_types(self) -> list[str]:
        """Every node type that came from the plugin folder."""
        return [nt for nt, origin in self._origins.items() if origin == "plugin"]

    def node_types_of_plugin(self, plugin_id: str) -> list[str]:
        return [nt for nt, pid in self._plugin_ids.items() if pid == plugin_id]

    def unregister_plugin(self, plugin_id: str) -> list[str]:
        """Remove every node type of a plugin (used before re-loading it)."""
        removed = self.node_types_of_plugin(plugin_id)
        for node_type in removed:
            self.unregister(node_type)
        return removed

    def get_class(self, node_type: str) -> Optional[Type[BaseNode]]:
        """Retrieve node class by node_type string."""
        self._ensure_builtins()
        return self._classes.get(node_type)

    def get_spec(self, node_type: str) -> Optional[NodeSpec]:
        """Retrieve default NodeSpec for a node type."""
        self._ensure_builtins()
        return self._specs.get(node_type)

    def get_all_specs(self) -> list[NodeSpec]:
        """Return list of all registered NodeSpecs."""
        self._ensure_builtins()
        return [spec.model_copy(deep=True) for spec in self._specs.values()]

    def get_origin(self, node_type: str) -> str:
        """'builtin' or 'plugin'."""
        return self._origins.get(node_type, "builtin")

    def resolve_icon(self, node_type: str) -> Optional[str]:
        """Absolute icon path for a node type, or None.

        Order: NodeSpec.icon (relative to the node's folder, or absolute) ->
        <folder>/<node_type>.<ext> -> <folder>/icons/<node_type>.<ext>, where
        <folder> is src/AiTawan/builtin_nodes for built-ins and the plugin's
        folder for plugins. Trigger / AutoTrigger never have icons.
        """
        if node_type in ICONLESS_NODE_TYPES:
            return None
        src_dir = self._source_dirs.get(node_type)
        spec = self._specs.get(node_type)
        candidates: list[Path] = []
        if spec is not None and spec.icon:
            icon = Path(spec.icon)
            candidates.append(icon if icon.is_absolute() or src_dir is None else src_dir / icon)
        if src_dir is not None:
            # <folder>/<node_type>.<ext>  (built-ins: src/AiTawan/builtin_nodes/)
            candidates += [src_dir / f"{node_type}{ext}" for ext in ICON_EXTENSIONS]
            # <folder>/icons/<node_type>.<ext>  (plugins)
            candidates += [src_dir / "icons" / f"{node_type}{ext}" for ext in ICON_EXTENSIONS]
        for cand in candidates:
            try:
                if cand.is_file():
                    return str(cand.resolve())
            except OSError:
                continue
        return None

    def describe_all(self) -> list[dict[str, Any]]:
        """Spec dicts for the UI, enriched with 'origin' and a resolved 'icon'."""
        self._ensure_builtins()
        out: list[dict[str, Any]] = []
        for node_type, spec in self._specs.items():
            data = spec.model_dump()
            data["origin"] = self.get_origin(node_type)
            plugin_id = self._plugin_ids.get(node_type)
            if plugin_id:
                data["plugin_id"] = plugin_id
                status = self.plugin_statuses.get(plugin_id)
                if status is not None and getattr(status, "version", ""):
                    data["plugin_version"] = status.version
            resolved = self.resolve_icon(node_type)
            if resolved:
                data["icon"] = resolved
            out.append(data)
        return out

    def create_node(
        self,
        node_type: str,
        node_id: str,
        params: Optional[dict[str, Any]] = None,
    ) -> BaseNode:
        """Instantiate a registered node by type identifier."""
        self._ensure_builtins()
        cls = self._classes.get(node_type)
        if cls is None:
            raise KeyError(
                f"Unknown node type '{node_type}'. Registered types: {list(self._classes.keys())}"
            )
        return cls(node_id=node_id, params=params)

    def is_registered(self, node_type: str) -> bool:
        """Check if a node type is registered."""
        self._ensure_builtins()
        return node_type in self._classes


ICON_EXTENSIONS = (".svg", ".png", ".ico", ".jpg", ".jpeg", ".bmp")
ICONLESS_NODE_TYPES = frozenset({"TriggerNode", "AutoTriggerNode"})

# Global registry instance
global_node_registry = NodeRegistry()

__all__ = ["NodeRegistry", "global_node_registry"]
