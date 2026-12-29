"""Interactive QGraphicsView for the AiTawan canvas.

Navigation: mouse wheel = zoom, middle-drag / Alt+drag / Space+drag = pan,
F = fit all nodes, Ctrl+0 = reset zoom. Editing shortcuts (Delete, Ctrl+C/X/V,
Ctrl+Shift+D duplicate, Ctrl+A) are QActions owned by MainWindow and scoped
to this view.
"""

import json
from typing import Optional

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import (
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QKeyEvent,
    QPainter,
    QWheelEvent,
)
from PySide6.QtWidgets import QFrame, QGraphicsView

from AiTawan.messages.schemas import NodeSpec
from AiTawan.ui.canvas.canvas_scene import CanvasScene


class CanvasView(QGraphicsView):
    """View widget for workflow canvas supporting zoom, pan, and drag-and-drop node placement."""

    def __init__(
        self, scene: CanvasScene, parent: Optional[object] = None
    ) -> None:
        super().__init__(scene, parent)
        self.canvas_scene = scene

        self.setRenderHints(
            QPainter.Antialiasing
            | QPainter.TextAntialiasing
            | QPainter.SmoothPixmapTransform
        )
        self.setFrameShape(QFrame.NoFrame)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setAcceptDrops(True)

        self.setFocusPolicy(Qt.StrongFocus)
        self.setViewportUpdateMode(QGraphicsView.SmartViewportUpdate)

        self._panning = False
        self._space_held = False
        self._pan_start_x = 0.0
        self._pan_start_y = 0.0

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Handle zoom in/out with mouse wheel."""
        zoom_in_factor = 1.15
        zoom_out_factor = 1.0 / zoom_in_factor

        if event.angleDelta().y() > 0:
            zoom_factor = zoom_in_factor
        else:
            zoom_factor = zoom_out_factor

        # Limit zoom range
        current_scale = self.transform().m11()
        if (zoom_factor > 1.0 and current_scale < 3.0) or (
            zoom_factor < 1.0 and current_scale > 0.3
        ):
            self.scale(zoom_factor, zoom_factor)

        event.accept()

    def _begin_pan(self, event) -> None:
        self._panning = True
        pos = event.position()
        self._pan_start_x = pos.x()
        self._pan_start_y = pos.y()
        self.setCursor(Qt.ClosedHandCursor)
        event.accept()

    def mousePressEvent(self, event) -> None:
        # Middle click, Alt+click or Space+click triggers panning
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton
            and (event.modifiers() == Qt.AltModifier or self._space_held)
        ):
            self._begin_pan(event)
            return
        self.setFocus()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._panning:
            pos = event.position()
            dx = pos.x() - self._pan_start_x
            dy = pos.y() - self._pan_start_y
            self._pan_start_x = pos.x()
            self._pan_start_y = pos.y()
            self.horizontalScrollBar().setValue(
                int(self.horizontalScrollBar().value() - dx)
            )
            self.verticalScrollBar().setValue(
                int(self.verticalScrollBar().value() - dy)
            )
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._panning:
            self._panning = False
            self.setCursor(Qt.OpenHandCursor if self._space_held else Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # ---------------- Keyboard navigation ----------------

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            self.setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        if event.key() == Qt.Key_F and event.modifiers() == Qt.NoModifier:
            self.fit_all()
            event.accept()
            return
        if event.key() == Qt.Key_0 and event.modifiers() == Qt.ControlModifier:
            self.resetTransform()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            if not self._panning:
                self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def fit_all(self) -> None:
        """Zoom/pan so that every node is visible."""
        nodes = list(self.canvas_scene.nodes.values())
        if not nodes:
            return
        rect = nodes[0].sceneBoundingRect()
        for node in nodes[1:]:
            rect = rect.united(node.sceneBoundingRect())
        self.fitInView(rect.adjusted(-60, -60, 60, 60), Qt.KeepAspectRatio)
        # Keep within the usual zoom limits
        scale = self.transform().m11()
        if scale > 1.5:
            self.resetTransform()
            self.scale(1.5, 1.5)
            self.centerOn(rect.center())

    # ---------------- Drag and Drop from Node Library ----------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasFormat("application/x-aitawan-node"):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if event.mimeData().hasFormat("application/x-aitawan-node"):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasFormat("application/x-aitawan-node"):
            raw_data = event.mimeData().data("application/x-aitawan-node")
            try:
                spec_dict = json.loads(bytes(raw_data).decode("utf-8"))
                spec = NodeSpec(**spec_dict)
                scene_pos = self.mapToScene(event.position().toPoint())
                node = self.canvas_scene.add_node_item(spec, scene_pos)
                for item in self.canvas_scene.selectedItems():
                    item.setSelected(False)
                node.setSelected(True)
                self.setFocus()
                event.acceptProposedAction()
            except Exception:
                event.ignore()
        else:
            super().dropEvent(event)


__all__ = ["CanvasView"]
