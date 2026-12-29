"""Port item for Node-RED style Single-Wire connections."""

from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import QGraphicsItem

if TYPE_CHECKING:
    from AiTawan.ui.canvas.edge_item import EdgeGraphicsItem
    from AiTawan.ui.canvas.node_item import NodeGraphicsItem


class PortItem(QGraphicsItem):
    """Graphical port on a node for single-wire connections."""

    RADIUS = 6.0

    def __init__(
        self,
        node: "NodeGraphicsItem",
        is_output: bool = False,
        port_index: int = 0,
        parent: Optional[QGraphicsItem] = None,
    ) -> None:
        super().__init__(parent=parent or node)
        self.node = node
        self.is_output = is_output
        self.port_index = port_index
        self.connected_edges: list["EdgeGraphicsItem"] = []
        self._hovered = False

        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.ItemSendsScenePositionChanges, True)

    def boundingRect(self) -> QRectF:
        r = self.RADIUS + 3.0
        return QRectF(-r, -r, 2 * r, 2 * r)

    def paint(
        self, painter: QPainter, option: object, widget: Optional[object] = None
    ) -> None:
        painter.setRenderHint(QPainter.Antialiasing)

        # Port color: cyan for single-wire
        base_color = QColor("#00BCD4")
        if self._hovered:
            base_color = QColor("#80DEEA")

        painter.setBrush(QBrush(base_color))
        painter.setPen(QPen(QColor("#263238"), 1.5))
        painter.drawEllipse(
            QPointF(0, 0),
            self.RADIUS + (1.5 if self._hovered else 0),
            self.RADIUS + (1.5 if self._hovered else 0),
        )

    def tooltip_text(self) -> str:
        """'Output 2 - Result: processed image' from the node's port info (if the node has it)."""
        kind = "Output" if self.is_output else "Input"
        infos = getattr(self.node.spec, "outputs_info" if self.is_output else "inputs_info", None) or []
        text = f"{kind} {self.port_index + 1}"
        if self.port_index < len(infos) and isinstance(infos[self.port_index], dict):
            info = infos[self.port_index]
            label = info.get("label") or info.get("key") or ""
            if label:
                text += f" - {label}"
            if info.get("description"):
                text += f": {info['description']}"
        return text

    def hoverEnterEvent(self, event) -> None:
        self.setToolTip(self.tooltip_text())
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def scene_center(self) -> QPointF:
        """Return the center point of this port in scene coordinates."""
        return self.scenePos()

    def add_edge(self, edge: "EdgeGraphicsItem") -> None:
        if edge not in self.connected_edges:
            self.connected_edges.append(edge)

    def remove_edge(self, edge: "EdgeGraphicsItem") -> None:
        if edge in self.connected_edges:
            self.connected_edges.remove(edge)


__all__ = ["PortItem"]
