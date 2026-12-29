"""Central icon registry for the AiTawan UI: the one place that decides where every icon comes from.

One file per node, used everywhere
----------------------------------
The icon next to a node's name in the Node Library and the icon centered in
the node on the canvas are the SAME file, only drawn at different sizes.

Where icons live
----------------
1. Built-in nodes: next to their code
       src/AiTawan/builtin_nodes/<node_type>.<ext>   e.g. builtin_nodes/CameraInputNode.svg
2. Plugin nodes: inside the plugin (see docs/plugin-architecture.md)
       <plugin_dir>/<plugin>/icons/<node_type>.<ext>  or  <plugin_dir>/icons/<node_type>.<ext>
   or an explicit ``NodeSpec.icon``. The Engine resolves the file and sends
   its absolute path with GetAvailableNodes, so the UI and Engine agree on it.
3. UI chrome icons (settings gear, ...):
       src/AiTawan/ui/assets/icons/ui/<name>.<ext>

Naming convention
-----------------
File name == ``NodeSpec.node_type`` EXACTLY (case-sensitive), e.g.
"CameraInputNode.svg", "DebugNode.svg", "PythonScriptNode.png".

Exceptions
----------
Trigger / AutoTrigger never show an icon (ICONLESS_NODE_TYPES).

Lookup order: explicit path from the Engine -> plugin icon dirs ->
builtin_nodes/ -> none (canvas draws a placeholder glyph).
Formats: .svg (recommended), .png, .ico, .jpg, .jpeg, .bmp

The UI never imports Engine/plugin CODE (AGENTS.md rule 2); it only reads
image files.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

from PySide6.QtCore import QRectF
from PySide6.QtGui import QIcon, QPainter, QPixmap

logger = logging.getLogger(__name__)

ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "icons"
UI_ICONS_DIR = ASSETS_DIR / "ui"
# Built-in node icons live next to the built-in node code
BUILTIN_ICONS_DIR = Path(__file__).resolve().parent.parent / "builtin_nodes"
NODE_ICONS_DIR = BUILTIN_ICONS_DIR  # backwards-compatible alias

# Nodes that never display an icon (library or canvas)
ICONLESS_NODE_TYPES: frozenset[str] = frozenset({"TriggerNode", "AutoTriggerNode"})
ICON_EXTENSIONS: tuple[str, ...] = (".svg", ".png", ".ico", ".jpg", ".jpeg", ".bmp")

# A loaded icon is either a QSvgRenderer (vector) or a QPixmap (raster)
LoadedIcon = object


class IconRegistry:
    """Resolves, loads and caches node / UI icons."""

    def __init__(self) -> None:
        self.node_dirs: list[Path] = [BUILTIN_ICONS_DIR]
        self.iconless: set[str] = set(ICONLESS_NODE_TYPES)
        self.ui_dirs: list[Path] = [UI_ICONS_DIR]
        # node_type -> explicit absolute icon path (from NodeSpec.icon)
        self._explicit: dict[str, Path] = {}
        self._cache: dict[str, Optional[LoadedIcon]] = {}

    # ---------------- configuration ----------------

    def add_node_icon_dir(self, directory: Union[str, Path], first: bool = True) -> None:
        """Register an extra node-icon folder (e.g. <plugin_dir>/icons).

        Plugin folders are searched BEFORE built-in assets so plugins can
        override icons.
        """
        path = Path(directory)
        if path in self.node_dirs:
            return
        if first:
            self.node_dirs.insert(0, path)
        else:
            self.node_dirs.append(path)
        self.clear_cache()

    def set_explicit_icon(self, node_type: str, icon_path: Optional[str]) -> None:
        """Use a specific file for a node type (NodeSpec.icon resolved by the Engine)."""
        if not icon_path:
            return
        path = Path(icon_path)
        if path.is_absolute() and path.is_file():
            self._explicit[node_type] = path
            self._cache.pop(f"node:{node_type}", None)

    def clear_cache(self) -> None:
        self._cache.clear()

    # ---------------- lookup ----------------

    @staticmethod
    def _find_in(dirs: list[Path], stem: str) -> Optional[Path]:
        if not stem:
            return None
        for directory in dirs:
            for ext in ICON_EXTENSIONS:
                candidate = directory / f"{stem}{ext}"
                try:
                    if candidate.is_file():
                        return candidate
                except OSError:
                    continue
        return None

    def shows_icon(self, node_type: str) -> bool:
        """False for node types that must never display an icon (Trigger/AutoTrigger)."""
        return node_type not in self.iconless

    def find_node_icon_path(self, node_type: str) -> Optional[Path]:
        if not self.shows_icon(node_type):
            return None
        explicit = self._explicit.get(node_type)
        if explicit is not None and explicit.is_file():
            return explicit
        return self._find_in(self.node_dirs, node_type)

    def find_ui_icon_path(self, name: str) -> Optional[Path]:
        return self._find_in(self.ui_dirs, name)

    # ---------------- loading ----------------

    @staticmethod
    def _load(path: Optional[Path]) -> Optional[LoadedIcon]:
        if path is None:
            return None
        try:
            if path.suffix.lower() == ".svg":
                try:
                    from PySide6.QtSvg import QSvgRenderer

                    renderer = QSvgRenderer(str(path))
                    if renderer.isValid():
                        return renderer
                except ImportError:
                    pass
            pix = QPixmap(str(path))
            if not pix.isNull():
                return pix
            logger.warning(f"Icon '{path}' could not be loaded; using fallback.")
        except Exception as exc:
            logger.warning(f"Failed to load icon '{path}': {exc}")
        return None

    def node_icon(self, node_type: str) -> Optional[LoadedIcon]:
        key = f"node:{node_type}"
        if key not in self._cache:
            self._cache[key] = self._load(self.find_node_icon_path(node_type))
        return self._cache[key]

    def ui_icon(self, name: str) -> Optional[LoadedIcon]:
        key = f"ui:{name}"
        if key not in self._cache:
            self._cache[key] = self._load(self.find_ui_icon_path(name))
        return self._cache[key]

    def node_qicon(self, node_type: str) -> Optional[QIcon]:
        """QIcon for list/tree widgets (Node Library)."""
        path = self.find_node_icon_path(node_type)
        if path is None:
            return None
        icon = QIcon(str(path))
        return None if icon.isNull() else icon


def paint_icon(painter: QPainter, icon: LoadedIcon, rect: QRectF) -> bool:
    """Draw a loaded icon (SVG renderer or pixmap) aspect-fit inside rect."""
    try:
        if isinstance(icon, QPixmap):
            ar = icon.width() / max(1, icon.height())
            if ar >= 1.0:
                sw, sh = rect.width(), rect.width() / ar
            else:
                sw, sh = rect.height() * ar, rect.height()
            target = QRectF(
                rect.center().x() - sw / 2.0, rect.center().y() - sh / 2.0, sw, sh
            )
            painter.save()
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawPixmap(target, icon, QRectF(icon.rect()))
            painter.restore()
        else:
            icon.render(painter, rect)  # type: ignore[attr-defined]
        return True
    except Exception as exc:
        logger.debug(f"Icon render failed: {exc}")
        return False


# Global registry used by the canvas and the Node Library
icon_registry = IconRegistry()

__all__ = [
    "IconRegistry",
    "icon_registry",
    "paint_icon",
    "ASSETS_DIR",
    "NODE_ICONS_DIR",
    "BUILTIN_ICONS_DIR",
    "ICONLESS_NODE_TYPES",
    "UI_ICONS_DIR",
    "ICON_EXTENSIONS",
]
