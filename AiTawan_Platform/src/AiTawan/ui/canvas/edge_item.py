"""Edge item representing a Single-Wire connection between nodes.

Routing
-------
* Forward wire (target is to the right of the source): smooth horizontal
  S-curve, as before.
* Loop / back wire (target is left of - or level with - the source, e.g.
  Camera -> Trigger to stream): routed AROUND the nodes, i.e. out of the source
  to the right, down below both nodes, back left, and up into the target's
  input. Each back wire gets its own "lane" (vertical offset) so several loops
  never overlap, and loop wires are drawn dashed in amber with direction
  arrows so the loop is easy to trace.

Interaction
-----------
* Wide invisible hit area (easy to click/select a wire).
* Hover highlight; Delete key removes selected wires (handled by the scene).
"""

from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QGraphicsPathItem

if TYPE_CHECKING:
    from AiTawan.ui.canvas.port_item import PortItem

# Geometry constants for loop routing
LOOP_STUB = 28.0  # horizontal run out of / into ports
LOOP_CLEARANCE = 34.0  # gap below the lowest node
LOOP_LANE_SPACING = 14.0  # vertical distance between parallel loop wires
LOOP_CORNER = 12.0  # corner rounding radius
BACK_EDGE_THRESHOLD = 30.0  # dst.x < src.x + threshold -> treat as loop wire


class EdgeGraphicsItem(QGraphicsPathItem):
    """Visual single-wire connection linking an output port to an input port."""

    HIT_WIDTH = 12.0

    def __init__(
        self,
        source_port: "PortItem",
        target_port: Optional["PortItem"] = None,
        parent: Optional[object] = None,
    ) -> None:
        super().__init__(parent)
        self.source_port = source_port
        self.target_port = target_port

        self.source_port.add_edge(self)
        if self.target_port is not None:
            self.target_port.add_edge(self)

        self.setZValue(-1)  # Behind nodes
        self.setFlags(
            QGraphicsPathItem.ItemIsSelectable | QGraphicsPathItem.ItemIsFocusable
        )
        self.setAcceptHoverEvents(True)

        self.normal_color = QColor("#00BCD4")
        self.loop_color = QColor("#FFB300")
        self.selected_color = QColor("#FF9800")
        self.hover_color = QColor("#80DEEA")
        self.wire_width = 2.5

        self.is_loop = False
        self._hovered = False
        self._arrows: list[tuple[QPointF, QPointF]] = []  # (tip, direction)

        self.update_path()

    # ---------------- ports ----------------

    def set_target_port(self, target_port: "PortItem") -> None:
        """Assign or update target port."""
        if self.target_port is not None:
            self.target_port.remove_edge(self)
        self.target_port = target_port
        if self.target_port is not None:
            self.target_port.add_edge(self)
        self.update_path()

    # ---------------- routing ----------------

    def _loop_lane(self) -> int:
        """Lane index among the scene's loop wires (stable, creation order)."""
        scene = self.scene()
        lane_of = getattr(scene, "loop_lane_of", None) if scene is not None else None
        if callable(lane_of):
            try:
                return int(lane_of(self))
            except Exception:
                return 0
        return 0

    def is_back_edge(self) -> bool:
        """True when the wire must be routed as a loop (target not to the right)."""
        if self.target_port is None:
            return False
        src = self.source_port.scene_center()
        dst = self.target_port.scene_center()
        return dst.x() < src.x() + BACK_EDGE_THRESHOLD

    def update_path(self, target_pos: Optional[QPointF] = None) -> None:
        """Recompute the wire path (S-curve, or loop routing for back wires)."""
        src_pos = self.source_port.scene_center()
        dst_pos = (
            self.target_port.scene_center()
            if self.target_port is not None
            else (target_pos or src_pos)
        )

        self.prepareGeometryChange()
        self.is_loop = self.is_back_edge()
        if self.is_loop:
            path = self._loop_path(src_pos, dst_pos)
        else:
            path = self._forward_path(src_pos, dst_pos)
        self.setPath(path)

    @staticmethod
    def _forward_path(src: QPointF, dst: QPointF) -> QPainterPath:
        path = QPainterPath(src)
        dx = dst.x() - src.x()
        dist = max(40.0, abs(dx) * 0.5)
        path.cubicTo(
            QPointF(src.x() + dist, src.y()),
            QPointF(dst.x() - dist, dst.y()),
            dst,
        )
        return path

    def _node_bottom(self, port: Optional["PortItem"]) -> float:
        if port is None or port.node is None:
            return 0.0
        node = port.node
        return node.scenePos().y() + float(getattr(node, "height", 0.0))

    def _loop_path(self, src: QPointF, dst: QPointF) -> QPainterPath:
        """Route out right -> down under both nodes -> left -> up -> into input."""
        lane = self._loop_lane()
        bottom = max(
            self._node_bottom(self.source_port),
            self._node_bottom(self.target_port),
            src.y(),
            dst.y(),
        )
        y_low = bottom + LOOP_CLEARANCE + lane * LOOP_LANE_SPACING
        x_right = src.x() + LOOP_STUB + lane * (LOOP_LANE_SPACING * 0.6)
        x_left = dst.x() - LOOP_STUB - lane * (LOOP_LANE_SPACING * 0.6)
        r = LOOP_CORNER

        pts = [
            src,
            QPointF(x_right, src.y()),
            QPointF(x_right, y_low),
            QPointF(x_left, y_low),
            QPointF(x_left, dst.y()),
            dst,
        ]
        path = QPainterPath(pts[0])
        for i in range(1, len(pts) - 1):
            prev_pt, corner, next_pt = pts[i - 1], pts[i], pts[i + 1]
            path.lineTo(self._toward(corner, prev_pt, r))
            path.quadTo(corner, self._toward(corner, next_pt, r))
        path.lineTo(pts[-1])

        # Direction arrows: on the bottom run (pointing left) and the up-run
        mid_bottom = QPointF((x_right + x_left) / 2.0, y_low)
        mid_up = QPointF(x_left, (y_low + dst.y()) / 2.0)
        self._arrows = [
            (mid_bottom, QPointF(-1.0, 0.0)),
            (mid_up, QPointF(0.0, -1.0 if dst.y() < y_low else 1.0)),
        ]
        return path

    @staticmethod
    def _toward(corner: QPointF, other: QPointF, dist: float) -> QPointF:
        """Point 'dist' away from corner toward other (clamped to half the segment)."""
        dx, dy = other.x() - corner.x(), other.y() - corner.y()
        length = (dx * dx + dy * dy) ** 0.5
        if length < 1e-6:
            return QPointF(corner)
        d = min(dist, length / 2.0)
        return QPointF(corner.x() + dx / length * d, corner.y() + dy / length * d)

    # ---------------- hit area & painting ----------------

    def shape(self) -> QPainterPath:
        stroker = QPainterPathStroker()
        stroker.setWidth(self.HIT_WIDTH)
        stroker.setCapStyle(Qt.RoundCap)
        return stroker.createStroke(self.path())

    def boundingRect(self) -> QRectF:
        m = self.HIT_WIDTH
        return self.path().boundingRect().adjusted(-m, -m, m, m)

    def hoverEnterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def paint(
        self, painter: QPainter, option: object, widget: Optional[object] = None
    ) -> None:
        painter.setRenderHint(QPainter.Antialiasing)

        if self.isSelected():
            color = self.selected_color
        elif self._hovered:
            color = self.hover_color
        elif self.is_loop:
            color = self.loop_color
        else:
            color = self.normal_color

        width = self.wire_width + (1.0 if (self._hovered or self.isSelected()) else 0.0)
        pen = QPen(color, width)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        if self.is_loop:
            pen.setStyle(Qt.DashLine)
            pen.setDashPattern([6.0, 3.0])

        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(self.path())

        if self.is_loop and self.target_port is not None:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(color))
            for tip, direction in self._arrows:
                painter.drawPolygon(self._arrow_polygon(tip, direction))

    @staticmethod
    def _arrow_polygon(tip: QPointF, direction: QPointF, size: float = 7.0) -> QPolygonF:
        dx, dy = direction.x(), direction.y()
        # perpendicular
        px, py = -dy, dx
        back = QPointF(tip.x() - dx * size, tip.y() - dy * size)
        return QPolygonF(
            [
                QPointF(tip.x() + dx * 2, tip.y() + dy * 2),
                QPointF(back.x() + px * size * 0.6, back.y() + py * size * 0.6),
                QPointF(back.x() - px * size * 0.6, back.y() - py * size * 0.6),
            ]
        )

    def remove(self) -> None:
        """Detach from ports and remove from scene."""
        if self.source_port is not None:
            self.source_port.remove_edge(self)
        if self.target_port is not None:
            self.target_port.remove_edge(self)
        if self.scene() is not None:
            self.scene().removeItem(self)


__all__ = ["EdgeGraphicsItem"]
