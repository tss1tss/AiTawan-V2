"""Interactive canvas scene for AiTawan workflows.

Editing features:
- Wires: drag from an OUTPUT port to an INPUT port. An input accepts only ONE
  wire (outputs may fan out to many). Self-loops (a node wired to itself) are
  refused with a status-bar warning. Dragging from a connected INPUT port
  picks its wire up so it can be re-plugged elsewhere or dropped to delete it.
- Delete: removes selected nodes and/or wires.
- Copy / Cut / Paste / Duplicate: selected nodes (and the wires between them)
  are copied with fresh ids and pasted with an offset; works across windows
  via the system clipboard.
- Loop wires get individual "lanes" so several loops never overlap.
"""

import json
import uuid
from typing import Any, Optional, TYPE_CHECKING

from PySide6.QtCore import QLineF, QMimeData, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QGuiApplication, QPainter, QPen, QTransform
from PySide6.QtWidgets import (
    QGraphicsProxyWidget,
    QGraphicsScene,
    QGraphicsSceneMouseEvent,
)

from AiTawan.messages.schemas import NodeSpec
from AiTawan.ui.canvas.edge_item import EdgeGraphicsItem
from AiTawan.ui.canvas.node_item import NodeGraphicsItem
from AiTawan.ui.canvas.port_item import PortItem

if TYPE_CHECKING:
    from AiTawan.ui.zmq_client import ZmqClient


class CanvasScene(QGraphicsScene):
    """QGraphicsScene managing workflow nodes, single-wire edges, and live statuses."""

    node_added = Signal(str, object)  # (node_id, NodeSpec)
    edge_added = Signal(str, str)  # (source_id, target_id)
    node_removed = Signal(str)  # (node_id)
    edge_removed = Signal(str, str)  # (source_id, target_id)
    trigger_rejected = Signal(str, str)  # (node_id, reason) - e.g. flow not authorized
    connection_rejected = Signal(str)  # (reason) - e.g. input already connected
    canvas_changed = Signal()  # any topology change (nodes / wires added or removed)

    CLIPBOARD_MIME = "application/x-aitawan-nodes"
    PASTE_OFFSET = 40.0

    # Optional hook set by MainWindow: before_trigger(force: bool = False) -> bool.
    # Ensures the Engine has the current canvas deployed before a Trigger click.
    before_trigger = None

    def __init__(
        self, client: Optional["ZmqClient"] = None, parent: Optional[object] = None
    ) -> None:
        super().__init__(parent)
        self.client = client
        self.nodes: dict[str, NodeGraphicsItem] = {}
        self.edges: list[EdgeGraphicsItem] = []
        # node_type -> NodeSpec reported by the Engine (GetAvailableNodes);
        # used to migrate port layouts when loading older .aiflow files.
        self.known_specs: dict[str, NodeSpec] = {}

        # Temp edge for interactive dragging
        self._dragging_port: Optional[PortItem] = None
        self._temp_edge: Optional[EdgeGraphicsItem] = None

        # In-process clipboard fallback + paste offset bookkeeping
        self._clipboard_cache: Optional[dict[str, Any]] = None
        self._paste_count = 0

        self.setSceneRect(-2000, -2000, 4000, 4000)
        self.setBackgroundBrush(QBrush(QColor("#1A2024")))

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        """Render industrial dot grid background."""
        super().drawBackground(painter, rect)

        grid_size = 25.0
        left = int(rect.left()) - (int(rect.left()) % int(grid_size))
        top = int(rect.top()) - (int(rect.top()) % int(grid_size))

        pen = QPen(QColor("#2C3840"), 1.5)
        painter.setPen(pen)

        points = []
        x = float(left)
        while x < rect.right():
            y = float(top)
            while y < rect.bottom():
                points.append(QPointF(x, y))
                y += grid_size
            x += grid_size

        painter.drawPoints(points)

    def add_node_item(
        self,
        spec: NodeSpec,
        pos: QPointF,
        node_id: Optional[str] = None,
    ) -> NodeGraphicsItem:
        """Create and place a new NodeGraphicsItem on the canvas."""
        nid = node_id or f"{spec.node_type}_{uuid.uuid4().hex[:6]}"
        item = NodeGraphicsItem(node_id=nid, spec=spec, client=self.client)
        item.setPos(pos)
        self.addItem(item)
        self.nodes[nid] = item
        self.node_added.emit(nid, item.spec)
        self.canvas_changed.emit()
        return item

    def replace_node_specs(self, specs: dict[str, NodeSpec]) -> dict[str, Any]:
        """Swap every box whose node_type is in ``specs`` for one with the new spec.

        Used after plugins were reloaded (a box was edited in the Node Builder). Keeps id,
        position, size, the values of settings that still exist, and the wires; a wire from an
        output that no longer exists is removed (never moved to another output).
        Returns {"replaced": [node_id, ...], "dropped_wires": [(source, target), ...]}.
        """
        replaced: list[str] = []
        dropped: list[tuple[str, str]] = []
        for nid, old in list(self.nodes.items()):
            new_spec = specs.get(old.spec.node_type)
            if new_spec is None:
                continue
            values = old.spec.get_param_values()
            wires = [
                (e.source_port.node.node_id, e.source_port.port_index,
                 e.target_port.node.node_id, e.target_port.port_index)
                for e in list(self.edges)
                if e.source_port and e.target_port
                and nid in (e.source_port.node.node_id, e.target_port.node.node_id)
            ]
            pos, size = old.pos(), (old.width, old.height)
            self.remove_node_item(old)

            spec = new_spec.model_copy(deep=True)
            old_types = {p.name: p.type for p in old.spec.params}
            spec.update_params({
                k: v for k, v in values.items()
                if (p := spec.get_param(k)) is not None and p.type == old_types.get(k)
                and (p.type != "select" or v in (p.options or []))
            })  # a value is kept only if the setting kept its type (and choice)
            item = self.add_node_item(spec, pos=pos, node_id=nid)
            # Keep the size the user gave the box, but never smaller than its new default
            item.set_size(max(size[0], item.width), max(size[1], item.height))
            for src, s_idx, dst, d_idx in wires:
                s_node, d_node = self.nodes.get(src), self.nodes.get(dst)
                if (s_node is None or d_node is None or s_idx >= len(s_node.output_ports)
                        or d_idx >= len(d_node.input_ports)):
                    dropped.append((src, dst))
                    continue
                self.create_edge(s_node.output_ports[s_idx], d_node.input_ports[d_idx])
            replaced.append(nid)
        return {"replaced": replaced, "dropped_wires": dropped}

    def remove_node_item(self, node_item: NodeGraphicsItem) -> None:
        """Remove a node and all connected single-wire edges."""
        nid = node_item.node_id

        # Remove edges connected to its ports
        for port in node_item.input_ports + node_item.output_ports:
            for edge in list(port.connected_edges):
                self.remove_edge_item(edge)

        if nid in self.nodes:
            del self.nodes[nid]

        node_item._blink_timer.stop()
        # Close an open settings dialog of the deleted node
        try:
            from AiTawan.ui.settings.settings_dialog import SettingsDialog

            dialog = SettingsDialog._open_dialogs.get(nid)
            if dialog is not None:
                dialog.close()
        except Exception:
            pass

        self.removeItem(node_item)
        self.node_removed.emit(nid)
        self.canvas_changed.emit()

    def input_is_occupied(
        self, target_port: PortItem, ignore: Optional[EdgeGraphicsItem] = None
    ) -> bool:
        """True if the input port already has a wire (inputs accept only ONE)."""
        return any(e is not ignore for e in target_port.connected_edges)

    def create_edge(
        self, source_port: PortItem, target_port: PortItem
    ) -> Optional[EdgeGraphicsItem]:
        """Create a Single-Wire connection from an output port to an input port.

        Rules:
        - direction: output -> input
        - NO self-loops: a node's output can never connect to its own input
        - an INPUT port accepts at most ONE incoming wire
        - an OUTPUT port may fan out to many wires
        """
        # Enforce direction: source must be output, target must be input
        if not source_port.is_output or target_port.is_output:
            return None

        # No self-loops: a node's output may NEVER feed its own input
        if source_port.node is target_port.node:
            self.connection_rejected.emit(
                f"Connection refused: '{source_port.node.spec.name}' cannot be wired "
                "to itself (output -> own input). Route loops through another node."
            )
            return None

        # Existing identical wire -> nothing to do
        for existing in self.edges:
            if existing.source_port == source_port and existing.target_port == target_port:
                return existing

        # Input ports accept only ONE incoming wire
        if self.input_is_occupied(target_port):
            self.connection_rejected.emit(
                f"Input of '{target_port.node.spec.name}' already has a wire. "
                "An input accepts only one connection - drag the existing wire "
                "off the input first."
            )
            return None

        edge = EdgeGraphicsItem(source_port=source_port, target_port=target_port)
        self.addItem(edge)
        self.edges.append(edge)
        edge.update_path()
        self._refresh_loop_edges()

        self.edge_added.emit(source_port.node.node_id, target_port.node.node_id)
        self.canvas_changed.emit()
        return edge

    def remove_edge_item(self, edge: EdgeGraphicsItem) -> None:
        """Remove an edge from tracking and scene."""
        if edge in self.edges:
            src_id = edge.source_port.node.node_id if edge.source_port else ""
            dst_id = edge.target_port.node.node_id if edge.target_port else ""
            self.edges.remove(edge)
            edge.remove()
            self._refresh_loop_edges()
            if src_id and dst_id:
                self.edge_removed.emit(src_id, dst_id)
            self.canvas_changed.emit()

    # ---------------- Loop wire lanes ----------------

    def loop_lane_of(self, edge: EdgeGraphicsItem) -> int:
        """Lane index of a loop (back) wire, so parallel loops never overlap."""
        lane = 0
        for other in self.edges:
            if other is edge:
                return lane
            if other.is_back_edge():
                lane += 1
        return 0

    def _refresh_loop_edges(self) -> None:
        for edge in self.edges:
            if edge.is_back_edge() or edge.is_loop:
                edge.update_path()

    # ---------------- Selection helpers ----------------

    def selected_nodes(self) -> list[NodeGraphicsItem]:
        return [it for it in self.selectedItems() if isinstance(it, NodeGraphicsItem)]

    def selected_edges(self) -> list[EdgeGraphicsItem]:
        return [it for it in self.selectedItems() if isinstance(it, EdgeGraphicsItem)]

    def select_all(self) -> None:
        for item in list(self.nodes.values()) + list(self.edges):
            item.setSelected(True)

    def delete_selected(self) -> int:
        """Delete selected wires and nodes. Returns number of deleted items."""
        count = 0
        for edge in self.selected_edges():
            if edge in self.edges:
                self.remove_edge_item(edge)
                count += 1
        for node in self.selected_nodes():
            if node.node_id in self.nodes:
                self.remove_node_item(node)
                count += 1
        return count

    def clear_canvas(self) -> None:
        """Remove every node and wire (used by Load; no toolbar button)."""
        for node in list(self.nodes.values()):
            self.remove_node_item(node)
        for edge in list(self.edges):
            self.remove_edge_item(edge)

    # ---------------- Copy / Cut / Paste / Duplicate ----------------

    def _serialize_nodes(self, nodes: list[NodeGraphicsItem]) -> dict[str, Any]:
        ids = {n.node_id for n in nodes}
        return {
            "format": "aitawan-nodes/1",
            "nodes": [
                {
                    "node_id": n.node_id,
                    "spec": n.spec.model_dump(),
                    "pos": {"x": float(n.pos().x()), "y": float(n.pos().y())},
                    "size": {"w": float(n.width), "h": float(n.height)},
                }
                for n in nodes
            ],
            "edges": [
                {
                    "source": e.source_port.node.node_id,
                    "target": e.target_port.node.node_id,
                    "source_port": e.source_port.port_index,
                    "target_port": e.target_port.port_index,
                }
                for e in self.edges
                if e.source_port and e.target_port
                and e.source_port.node.node_id in ids
                and e.target_port.node.node_id in ids
            ],
        }

    def copy_selected(self) -> int:
        """Copy selected nodes (+ wires between them). Returns number of nodes copied."""
        nodes = self.selected_nodes()
        if not nodes:
            return 0
        data = self._serialize_nodes(nodes)
        self._clipboard_cache = data
        self._paste_count = 0
        try:
            mime = QMimeData()
            payload = json.dumps(data)
            mime.setData(self.CLIPBOARD_MIME, payload.encode("utf-8"))
            mime.setText(payload)
            QGuiApplication.clipboard().setMimeData(mime)
        except Exception:
            pass
        return len(nodes)

    def cut_selected(self) -> int:
        count = self.copy_selected()
        if count:
            for node in self.selected_nodes():
                self.remove_node_item(node)
        return count

    def _read_clipboard(self) -> Optional[dict[str, Any]]:
        try:
            mime = QGuiApplication.clipboard().mimeData()
            if mime is not None and mime.hasFormat(self.CLIPBOARD_MIME):
                return json.loads(bytes(mime.data(self.CLIPBOARD_MIME)).decode("utf-8"))
        except Exception:
            pass
        return self._clipboard_cache

    def paste(self, data: Optional[dict[str, Any]] = None) -> list[NodeGraphicsItem]:
        """Paste nodes with NEW ids, offset from the originals, and select them."""
        data = data if data is not None else self._read_clipboard()
        if not data or not data.get("nodes"):
            return []

        self._paste_count += 1
        offset = self.PASTE_OFFSET * self._paste_count
        id_map: dict[str, str] = {}
        created: list[NodeGraphicsItem] = []

        for item in self.selectedItems():
            item.setSelected(False)

        for nd in data["nodes"]:
            try:
                spec = NodeSpec(**nd["spec"])
            except Exception:
                continue
            pos = QPointF(nd["pos"]["x"] + offset, nd["pos"]["y"] + offset)
            node = self.add_node_item(spec, pos)
            size = nd.get("size")
            if size:
                node.set_size(size["w"], size["h"])
            id_map[nd["node_id"]] = node.node_id
            node.setSelected(True)
            created.append(node)

        for ed in data.get("edges", []):
            src = self.nodes.get(id_map.get(ed["source"], ""))
            dst = self.nodes.get(id_map.get(ed["target"], ""))
            if src and dst and src.output_ports and dst.input_ports:
                s_port = src.output_ports[min(ed.get("source_port", 0), len(src.output_ports) - 1)]
                d_port = dst.input_ports[min(ed.get("target_port", 0), len(dst.input_ports) - 1)]
                edge = self.create_edge(s_port, d_port)
                if edge is not None:
                    edge.setSelected(True)
        return created

    def duplicate_selected(self) -> list[NodeGraphicsItem]:
        nodes = self.selected_nodes()
        if not nodes:
            return []
        self._paste_count = 0
        return self.paste(self._serialize_nodes(nodes))

    def update_node_status(
        self,
        node_id: str,
        status: str,
        error: Optional[str] = None,
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        """Update visual status of a node upon receiving ZMQ PUB message."""
        if node_id in self.nodes:
            self.nodes[node_id].set_status(status, error, data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete canvas workflow state to dictionary."""
        return {
            "version": "1.0.0",
            "nodes": [
                {
                    "node_id": node.node_id,
                    "node_type": node.spec.node_type,
                    "name": node.spec.name,
                    "category": node.spec.category,
                    "pos": {"x": float(node.pos().x()), "y": float(node.pos().y())},
                    "params": node.spec.get_param_values(),
                    "inputs": node.spec.inputs,
                    "outputs": node.spec.outputs,
                    "spec": node.spec.model_dump(),
                }
                for node in self.nodes.values()
            ],
            "edges": [
                {
                    "source": edge.source_port.node.node_id,
                    "target": edge.target_port.node.node_id,
                    "source_port": edge.source_port.port_index,
                    "target_port": edge.target_port.port_index,
                }
                for edge in self.edges
                if edge.source_port and edge.target_port
            ],
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        """Reconstruct canvas nodes and edges from workflow dictionary."""
        # Clear existing nodes & wires
        self.clear_canvas()

        # Rebuild nodes
        for nd in data.get("nodes", []):
            spec_dict = nd.get("spec")
            if spec_dict:
                spec = NodeSpec(**spec_dict)
            else:
                spec = NodeSpec(
                    node_type=nd["node_type"],
                    name=nd.get("name", nd["node_type"]),
                    category=nd.get("category", "Core"),
                    inputs=nd.get("inputs", 1),
                    outputs=nd.get("outputs", 1),
                )
            # Migrate port layout of older files to the Engine's current spec
            # (e.g. TriggerNode / CameraInputNode gained an input port).
            known = self.known_specs.get(spec.node_type)
            if known is not None:
                spec.inputs = known.inputs
                spec.outputs = known.outputs
            pos_dict = nd.get("pos", {"x": 0.0, "y": 0.0})
            pos = QPointF(float(pos_dict["x"]), float(pos_dict["y"]))
            node_item = self.add_node_item(spec, pos=pos, node_id=nd["node_id"])

            if "params" in nd and isinstance(nd["params"], dict):
                node_item.spec.update_params(nd["params"])
                node_item.update()

        # Rebuild edges
        for ed in data.get("edges", []):
            src_id = ed.get("source")
            dst_id = ed.get("target")
            src_node = self.nodes.get(src_id)
            dst_node = self.nodes.get(dst_id)
            if src_node and dst_node and src_node.output_ports and dst_node.input_ports:
                s_idx = ed.get("source_port", 0)
                d_idx = ed.get("target_port", 0)
                s_port = src_node.output_ports[min(s_idx, len(src_node.output_ports) - 1)]
                d_port = dst_node.input_ports[min(d_idx, len(dst_node.input_ports) - 1)]
                self.create_edge(s_port, d_port)

    # ---------------- Interactive wire creation ----------------

    def _port_at(self, scene_pos: QPointF) -> Optional[PortItem]:
        view = self.views()[0] if self.views() else None
        transform = view.transform() if view is not None else QTransform()
        item = self.itemAt(scene_pos, transform)
        if isinstance(item, PortItem):
            return item
        # Be forgiving: look for a port under the cursor even if another item is on top
        for it in self.items(scene_pos):
            if isinstance(it, PortItem):
                return it
        return None

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            port = self._port_at(event.scenePos())

            # 1. Start a new wire from an OUTPUT port
            if port is not None and port.is_output:
                self._begin_wire_drag(port, event.scenePos())
                event.accept()
                return

            # 2. Pick up the existing wire from a connected INPUT port
            if port is not None and not port.is_output and port.connected_edges:
                edge = port.connected_edges[-1]
                source = edge.source_port
                self.remove_edge_item(edge)
                self._begin_wire_drag(source, event.scenePos())
                event.accept()
                return

        super().mousePressEvent(event)

    def node_at(self, scene_pos: QPointF) -> Optional[NodeGraphicsItem]:
        """Top-most node under a scene position (walks up from child items)."""
        for item in self.items(scene_pos):
            cur = item
            while cur is not None:
                if isinstance(cur, NodeGraphicsItem):
                    return cur
                cur = cur.parentItem()
        return None

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """Double-click a node (anywhere on it, header included) -> open its settings.

        Embedded widgets (e.g. the Debug node's text area) keep their own
        double-click behaviour (word selection), and ports are ignored.
        """
        if event.button() == Qt.LeftButton:
            top = next(iter(self.items(event.scenePos())), None)
            if isinstance(top, QGraphicsProxyWidget) or isinstance(top, PortItem):
                super().mouseDoubleClickEvent(event)
                return
            node = self.node_at(event.scenePos())
            if node is not None:
                node.open_settings()
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def _begin_wire_drag(self, source_port: PortItem, scene_pos: QPointF) -> None:
        self._dragging_port = source_port
        self._temp_edge = EdgeGraphicsItem(source_port=source_port)
        self.addItem(self._temp_edge)
        self._temp_edge.update_path(scene_pos)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._temp_edge is not None:
            self._temp_edge.update_path(event.scenePos())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._temp_edge is not None and self._dragging_port is not None:
            # Check if released over an input port
            items = self.items(event.scenePos())
            target_port = next(
                (it for it in items if isinstance(it, PortItem) and not it.is_output), None
            )

            # Cleanup temp wire
            self._temp_edge.remove()
            self._temp_edge = None

            if target_port is not None:
                self.create_edge(self._dragging_port, target_port)

            self._dragging_port = None
            event.accept()
            return

        super().mouseReleaseEvent(event)


__all__ = ["CanvasScene"]
