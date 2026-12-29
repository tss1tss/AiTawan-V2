"""NodeGraphicsItem representing a visual node on the AiTawan canvas.

Features:
1. Header Name: Centered at the top area of the node.
2. Toggle Button: Interactive custom toggle switch (ON/OFF) on the left side,
   just below the header. Cyan when ON, Grey/White when OFF.
   (Completely disabled/hidden on passive DebugNode).
3. Status Indicator: On the right side opposite the toggle button.
   - Solid Yellow: Ready (default state when dropped onto canvas).
   - Solid Red: Error.
   - Blinking Green and Yellow: Working/Processing (handled via QTimer).
   (Completely disabled/hidden on passive DebugNode).
4. Node Icon: Dynamic icon specific to the node's class in the lower left/center area.
5. Settings Icon: Standard clickable gear/settings icon in the lower right corner,
   loaded from ui/assets/icons/ui/gear.<ext> (see icon_registry) with vector fallback.
6. Node Type Icon: resolved by ``AiTawan.ui.icon_registry`` (file name ==
   node_type, stored next to the node code). Drawn ONCE, centered in the node
   body - the same file the Node Library shows. Trigger / AutoTrigger have no
   icon. The category / group name is not drawn inside nodes.
7. Play Button: TriggerNode and AutoTriggerNode show a Play button centered
   horizontally and vertically in the node body (below the header).
8. Debug Node Tabbed Interface:
   - Embedded QTabWidget (via QGraphicsProxyWidget) with exactly 2 tabs:
     * Tab 1: "Payload" - Text area displaying formatted JSON payload.
     * Tab 2: "Image" - Image viewer displaying rendered OpenCV/numpy image from shared memory.
   - Responsive dynamic resizing with the bottom-right corner resize handle.
   - Passive monitor layout: No status indicators, color badges, or toggle buttons.
"""

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QSizePolicy,
    QGraphicsProxyWidget,
    QGraphicsSceneMouseEvent,
    QLabel,
    QPlainTextEdit,
    QTabWidget,
    QWidget,
)

from AiTawan.messages.schemas import NodeSpec
from AiTawan.ui.canvas.port_item import PortItem
from AiTawan.ui.settings.settings_dialog import SettingsDialog

if TYPE_CHECKING:
    from AiTawan.ui.zmq_client import ZmqClient

logger = logging.getLogger(__name__)

# All icon locations / lookups live in AiTawan.ui.icon_registry (single source of truth)
from AiTawan.ui.icon_registry import BUILTIN_ICONS_DIR, icon_registry, paint_icon  # noqa: E402

NODE_ICONS_DIR = BUILTIN_ICONS_DIR  # backwards-compatible alias


def _get_gear_pixmap() -> Optional[object]:
    """Settings gear: ui/assets/icons/ui/gear.<ext> (vector fallback if missing)."""
    return icon_registry.ui_icon("gear")


def find_node_icon_path(node_type: str) -> Optional[Path]:
    """Return the icon file for ``node_type`` if one exists, else None."""
    return icon_registry.find_node_icon_path(node_type)


def get_node_icon(node_type: str) -> Optional[object]:
    """Loaded (cached) icon for a node type: QSvgRenderer / QPixmap / None."""
    return icon_registry.node_icon(node_type)


def clear_node_icon_cache() -> None:
    """Forget cached icons (e.g. after icons were added at runtime)."""
    icon_registry.clear_cache()


DEBUG_MAX_SIDE = 1600        # Debug view keeps at most this many pixels on the long side (camera frames are larger)
DEBUG_MIN_INTERVAL_MS = 33   # Debug view redraws at most ~30 times per second; newer frames replace waiting ones


def _shrink_for_display(arr: np.ndarray, max_side: int = DEBUG_MAX_SIDE) -> np.ndarray:
    """Downscale large frames BEFORE the colour conversion / QPixmap copies (5 MP camera -> ~1/7 of the work)."""
    h, w = arr.shape[:2]
    scale = max_side / float(max(h, w))
    if scale >= 1.0:
        return arr
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    try:
        import cv2  # noqa: PLC0415

        return cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
    except Exception:  # noqa: BLE001 - no OpenCV in the UI: plain subsampling
        step = int(np.ceil(1.0 / scale))
        return arr[::step, ::step]


def _ndarray_to_qpixmap(arr: np.ndarray) -> Optional[QPixmap]:
    """Convert an OpenCV / numpy ndarray image into a QPixmap for rendering."""
    try:
        if arr is None or arr.size == 0:
            return None

        # Normalize floats to 0-255 uint8 if needed
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.clip(
                    arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255
                ).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)

        if len(arr.shape) == 2:
            # Grayscale 2D array
            h, w = arr.shape
            contiguous = np.ascontiguousarray(arr)
            qimg = QImage(contiguous.data, w, h, w, QImage.Format_Grayscale8)
            return QPixmap.fromImage(qimg.copy())

        elif len(arr.shape) == 3:
            h, w, c = arr.shape
            if c == 3:
                # OpenCV BGR -> RGB for QImage
                rgb = np.ascontiguousarray(arr[:, :, ::-1])
                bytes_per_line = 3 * w
                qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
                return QPixmap.fromImage(qimg.copy())
            elif c == 4:
                # BGRA -> RGBA
                rgba = np.ascontiguousarray(arr[:, :, [2, 1, 0, 3]])
                bytes_per_line = 4 * w
                qimg = QImage(rgba.data, w, h, bytes_per_line, QImage.Format_RGBA8888)
                return QPixmap.fromImage(qimg.copy())
            elif c == 1:
                contiguous = np.ascontiguousarray(arr[:, :, 0])
                qimg = QImage(contiguous.data, w, h, w, QImage.Format_Grayscale8)
                return QPixmap.fromImage(qimg.copy())
    except Exception as exc:
        logger.debug(f"Failed to convert ndarray to QPixmap: {exc}")
    return None


class NodeGraphicsItem(QGraphicsItem):
    """Visual representation of a node in the workflow canvas."""

    DEFAULT_WIDTH = 180.0
    DEFAULT_HEIGHT = 115.0
    DEBUG_WIDTH = 270.0
    DEBUG_HEIGHT = 230.0
    RADIUS = 8.0

    def __init__(
        self,
        node_id: str,
        spec: NodeSpec,
        client: Optional["ZmqClient"] = None,
        parent: Optional[QGraphicsItem] = None,
    ) -> None:
        super().__init__(parent)
        self.node_id = str(node_id)
        self.spec = spec.model_copy(deep=True)
        self.client = client

        # Operational state
        self.status: str = "idle"  # default ready/idle
        self.error: Optional[str] = None
        self.enabled: bool = bool(self.spec.get_param_values().get("enabled", True))

        # Dynamic size
        is_debug = self.spec.node_type == "DebugNode"
        self.width = self.DEBUG_WIDTH if is_debug else self.DEFAULT_WIDTH
        self.height = self.DEBUG_HEIGHT if is_debug else self.DEFAULT_HEIGHT

        # Status indicator animation timer for blinking state
        self._blink_phase: bool = False
        self._blink_timer = QTimer()
        self._blink_timer.setInterval(350)
        self._blink_timer.timeout.connect(self._on_blink_tick)

        # Debug node data & embedded UI widgets
        self.debug_payload: Optional[dict] = None
        self.debug_img_name: Optional[str] = None
        self.debug_pixmap: Optional[QPixmap] = None
        # Debug updates arrive once per message (a camera loop: every frame). Drawing each one on the UI thread
        # queues them up (the view lags and jumps), so only the newest waiting update is drawn.
        self._debug_pending: Optional[dict[str, Any]] = None
        self._debug_last_draw = 0.0
        self._debug_timer = QTimer()
        self._debug_timer.setSingleShot(True)
        self._debug_timer.timeout.connect(self._flush_debug)
        self.debug_json_text: str = ""

        self._debug_proxy: Optional[QGraphicsProxyWidget] = None
        self._debug_tab_widget: Optional[QTabWidget] = None
        self._debug_payload_edit: Optional[QPlainTextEdit] = None
        self._debug_img_label: Optional[QLabel] = None

        if is_debug:
            self._init_debug_tab_ui()

        # Interactive resizing state
        self._is_resizing: bool = False
        self._resize_start_pos: QPointF = QPointF()
        self._resize_start_size: tuple[float, float] = (self.width, self.height)

        # Keep flags set earlier (the Debug node sets ItemClipsChildrenToShape in _init_debug_tab_ui):
        # setFlags() alone replaced them, so a large debug image could paint outside the node.
        self.setFlags(
            self.flags()
            | QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemSendsGeometryChanges
            | QGraphicsItem.ItemSendsScenePositionChanges
        )

        # Create Single-Wire Ports based on spec.inputs / outputs
        self.input_ports: list[PortItem] = []
        self.output_ports: list[PortItem] = []
        self._init_ports()

    # ---------------- Debug Tabbed Interface ----------------

    def _init_debug_tab_ui(self) -> None:
        """Initialize embedded QTabWidget with 'Payload' and 'Image' tabs for DebugNode."""
        self._debug_tab_widget = QTabWidget()
        self._debug_tab_widget.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #2C3840;
                background-color: #121619;
                border-radius: 4px;
            }
            QTabBar::tab {
                background: #1B2124;
                color: #90A4AE;
                padding: 4px 12px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                font-family: 'Segoe UI', sans-serif;
                font-size: 11px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background: #263238;
                color: #00BCD4;
                border-bottom: 2px solid #00BCD4;
            }
            QTabBar::tab:hover {
                color: #ECEFF1;
            }
        """)

        # Tab 1: Payload Text Area
        self._debug_payload_edit = QPlainTextEdit()
        self._debug_payload_edit.setReadOnly(True)
        self._debug_payload_edit.setPlaceholderText("Waiting for message payload...")
        self._debug_payload_edit.setStyleSheet("""
            QPlainTextEdit {
                background-color: #0F1315;
                color: #80CBC4;
                border: none;
                font-family: Consolas, 'Courier New', monospace;
                font-size: 11px;
                padding: 4px;
            }
        """)
        self._debug_tab_widget.addTab(self._debug_payload_edit, "Payload")

        # Tab 2: Image Display Area
        self._debug_img_label = QLabel()
        self._debug_img_label.setAlignment(Qt.AlignCenter)
        # The label must NEVER grow to the pixmap's size (that pushed large
        # frames outside the node): ignore size hints, allow shrinking to 1px.
        self._debug_img_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._debug_img_label.setMinimumSize(1, 1)
        self._debug_img_label.setText("No image data")
        self._debug_img_label.setStyleSheet("""
            QLabel {
                background-color: #0F1315;
                color: #546E7A;
                font-family: 'Segoe UI', sans-serif;
                font-size: 11px;
                font-style: italic;
            }
        """)
        self._debug_tab_widget.addTab(self._debug_img_label, "Image")
        self._debug_tab_widget.setMinimumSize(1, 1)
        self._debug_tab_widget.currentChanged.connect(
            lambda _i: self._update_debug_image_display()
        )

        # Proxy Widget attached as child of this graphics item
        self._debug_proxy = QGraphicsProxyWidget(parent=self)
        self._debug_proxy.setWidget(self._debug_tab_widget)
        # Hard guarantee: nothing inside the Debug node is painted outside it
        self.setFlag(QGraphicsItem.ItemClipsChildrenToShape, True)
        self._update_debug_tab_geometry()

    def _update_debug_tab_geometry(self) -> None:
        """Position and size the embedded QTabWidget to fill available space below header."""
        if self._debug_proxy is None or self._debug_tab_widget is None:
            return

        header_h = 28.0
        margin = 8.0
        bottom_margin = 16.0  # Room for resize handle in bottom-right corner

        x = margin
        y = header_h + 4.0
        w = max(100.0, self.width - 2 * margin)
        h = max(60.0, self.height - y - bottom_margin)

        self._debug_proxy.setPos(x, y)
        self._debug_proxy.resize(w, h)
        self._update_debug_image_display()

    def _debug_image_area(self) -> tuple[int, int]:
        """Pixel size available for the image inside the Debug node's Image tab.

        Derived from the proxy geometry (always the node's inner rect), not from
        the label's own size, which may lag behind or be inflated.
        """
        if self._debug_proxy is None or self._debug_tab_widget is None:
            return (1, 1)
        geo = self._debug_proxy.size()
        tab_bar_h = self._debug_tab_widget.tabBar().sizeHint().height()
        w = int(geo.width()) - 10
        h = int(geo.height()) - tab_bar_h - 10
        return (max(1, w), max(1, h))

    def _update_debug_image_display(self) -> None:
        """Scale the current debug pixmap to FIT the Image tab (aspect preserved).

        Large frames are scaled down, never allowed to overflow the node.
        """
        if self._debug_img_label is None:
            return

        if self.debug_pixmap is not None and not self.debug_pixmap.isNull():
            target_w, target_h = self._debug_image_area()
            scaled = self.debug_pixmap.scaled(
                target_w,
                target_h,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            self._debug_img_label.setPixmap(scaled)
        else:
            self._debug_img_label.setText("No image data")

    # ---------------- Bounding Rectangles & Hitboxes ----------------

    def toggle_rect(self) -> QRectF:
        """Bounding rect of the interactive ON/OFF toggle switch on the left side below header."""
        if self.spec.node_type == "DebugNode":
            return QRectF()
        return QRectF(14.0, 34.0, 36.0, 18.0)

    def status_indicator_rect(self) -> QRectF:
        """Bounding rect of the status indicator badge on the right side below header."""
        if self.spec.node_type == "DebugNode":
            return QRectF()
        return QRectF(self.width - 34.0, 34.0, 20.0, 18.0)

    NODE_ICON_SIZE = 44.0

    def node_icon_rect(self) -> QRectF:
        """Node icon, perfectly centered in the node body (area below the header).

        Trigger / AutoTrigger nodes have no icon (their Play button is centered
        there instead) and DebugNode shows its tab view.
        """
        if self.spec.node_type == "DebugNode" or not icon_registry.shows_icon(self.spec.node_type):
            return QRectF()
        header_h = self.HEADER_HEIGHT
        body_h = self.height - header_h
        size = max(16.0, min(self.NODE_ICON_SIZE, body_h - 16.0))
        return QRectF(
            (self.width - size) / 2.0,
            header_h + (body_h - size) / 2.0,
            size,
            size,
        )

    def settings_rect(self) -> QRectF:
        """Bounding rect of the settings gear icon in the lower right corner."""
        if self.spec.node_type == "DebugNode":
            return QRectF()
        return QRectF(self.width - 30.0, self.height - 30.0, 22.0, 22.0)

    @property
    def gear_rect(self) -> QRectF:
        """Alias for settings dialog lookups."""
        if self.spec.node_type == "DebugNode":
            return QRectF(self.width - 24.0, 4.0, 20.0, 20.0)
        return self.settings_rect()

    HEADER_HEIGHT = 28.0
    HEADER_ICON_SIZE = 18.0
    PLAY_BUTTON_WIDTH = 36.0
    PLAY_BUTTON_HEIGHT = 24.0
    PLAY_NODE_TYPES = ("TriggerNode", "AutoTriggerNode")

    def has_play_button(self) -> bool:
        """Trigger and AutoTrigger nodes expose a Play button."""
        return self.spec.node_type in self.PLAY_NODE_TYPES

    @property
    def play_rect(self) -> QRectF:
        """Play button rect, centered in the node body (area below the header).

        x = (node_width - button_width) / 2
        y = header_height + (body_height - button_height) / 2,
            where body_height = node_height - header_height
        """
        if not self.has_play_button():
            return QRectF()
        bw, bh = self.PLAY_BUTTON_WIDTH, self.PLAY_BUTTON_HEIGHT
        header_h = self.HEADER_HEIGHT
        body_h = self.height - header_h
        x = (self.width - bw) / 2.0
        y = header_h + (body_h - bh) / 2.0
        return QRectF(x, y, bw, bh)

    def header_icon_rect(self) -> QRectF:
        """Rect on the LEFT side of the header where the node-type icon is drawn."""
        size = self.HEADER_ICON_SIZE
        return QRectF(8.0, (self.HEADER_HEIGHT - size) / 2.0, size, size)

    def resize_handle_rect(self) -> QRectF:
        """Bounding rect for the resize handle in the bottom-right corner."""
        return QRectF(self.width - 14.0, self.height - 14.0, 14.0, 14.0)

    def boundingRect(self) -> QRectF:
        margin = PortItem.RADIUS + 2.0
        return QRectF(-margin, 0, self.width + 2 * margin, self.height)

    # ---------------- Ports Management ----------------

    def _init_ports(self) -> None:
        """Create visual input and output ports along node boundaries."""
        self._update_ports_layout()

    DEBUG_PORT_Y = 14.0  # Debug node ports: anchored at the header (top) line
    DEBUG_PORT_SPACING = 16.0

    def _port_y(self, index: int, count: int) -> float:
        """Vertical port position.

        DebugNode: ports are anchored to the TOP of the node (header line) and
        never move when the node is resized. Other nodes: evenly distributed.
        """
        if self.spec.node_type == "DebugNode":
            return self.DEBUG_PORT_Y + index * self.DEBUG_PORT_SPACING
        if count == 1:
            return self.height / 2.0
        return (index + 1) * (self.height / (count + 1))

    def _update_ports_layout(self) -> None:
        """Position input and output ports along node boundaries."""
        num_in = max(0, self.spec.inputs)
        while len(self.input_ports) < num_in:
            idx = len(self.input_ports)
            port = PortItem(node=self, is_output=False, port_index=idx, parent=self)
            self.input_ports.append(port)

        for i, port in enumerate(self.input_ports):
            port.setPos(0.0, self._port_y(i, num_in))

        num_out = max(0, self.spec.outputs)
        while len(self.output_ports) < num_out:
            idx = len(self.output_ports)
            port = PortItem(node=self, is_output=True, port_index=idx, parent=self)
            self.output_ports.append(port)

        for i, port in enumerate(self.output_ports):
            port.setPos(self.width, self._port_y(i, num_out))

    def set_size(self, width: float, height: float) -> None:
        """Resize the node item, repositioning ports and updating connected wires."""
        min_w = 200.0 if self.spec.node_type == "DebugNode" else 150.0
        min_h = 140.0 if self.spec.node_type == "DebugNode" else 90.0

        new_w = max(min_w, float(width))
        new_h = max(min_h, float(height))

        if abs(self.width - new_w) < 0.5 and abs(self.height - new_h) < 0.5:
            return

        self.prepareGeometryChange()
        self.width = new_w
        self.height = new_h

        # Reposition ports
        self._update_ports_layout()

        # Update embedded QTabWidget geometry for DebugNode
        if self.spec.node_type == "DebugNode":
            self._update_debug_tab_geometry()

        # Update connected edges
        for port in self.input_ports + self.output_ports:
            for edge in port.connected_edges:
                edge.update_path()

        self.update()

    # ---------------- State Management & Blinking Timer ----------------

    def is_error(self) -> bool:
        """Check if node is in error state."""
        return bool(self.error) or self.status == "error"

    def is_processing(self) -> bool:
        """Check if node is in working/processing state."""
        return not self.is_error() and self.status in (
            "processing",
            "working",
            "running",
            "executing",
        )

    def is_ready(self) -> bool:
        """Check if node is in ready/idle default state."""
        return not self.is_error() and not self.is_processing()

    def _on_blink_tick(self) -> None:
        """Timer tick to alternate colors for the working/processing state."""
        self._blink_phase = not self._blink_phase
        self.update(self.status_indicator_rect())

    def set_status(
        self,
        status: str,
        error: Optional[str] = None,
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        """Update node status string and manage animation timer."""
        self.status = status
        self.error = error

        if data:
            self._queue_debug(data)

        # Handle timer animation for working/processing state (only standard interactive nodes)
        if self.is_processing() and self.spec.node_type != "DebugNode":
            if not self._blink_timer.isActive():
                self._blink_phase = False
                self._blink_timer.start()
        else:
            if self._blink_timer.isActive():
                self._blink_timer.stop()

        self.update()

    def set_enabled(self, enabled: bool) -> None:
        """Toggle node ON/OFF state and synchronize parameters."""
        if self.spec.node_type == "DebugNode":
            return
        self.enabled = bool(enabled)
        self.spec.update_params({"enabled": self.enabled})
        if self.client is not None:
            self.client.update_params(self.node_id, {"enabled": self.enabled})
        self.update(self.toggle_rect())

    # ---------------- Painting ----------------

    def paint(
        self, painter: QPainter, option: object, widget: Optional[object] = None
    ) -> None:
        painter.setRenderHint(QPainter.Antialiasing)

        # 1. Main Node Card Background & Border
        bg_color = QColor("#22282C")
        border_color = QColor("#FF9800") if self.isSelected() else QColor("#37474F")
        border_width = 2.0 if self.isSelected() else 1.2

        painter.setBrush(QBrush(bg_color))
        painter.setPen(QPen(border_color, border_width))
        painter.drawRoundedRect(
            0, 0, self.width, self.height, self.RADIUS, self.RADIUS
        )

        # 2. Header Area (Top Area)
        header_height = 28.0
        header_color = QColor("#181E22")
        painter.setBrush(QBrush(header_color))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(
            0, 0, self.width, header_height, self.RADIUS, self.RADIUS
        )
        painter.drawRect(0, header_height - 6, self.width, 6)

        # The node icon is drawn ONCE, centered in the body (no header icon)
        title_inset = 6.0

        # 1. Header Name: Centered at the top area
        painter.setPen(QColor("#ECEFF1"))
        font = QFont("Segoe UI", 9, QFont.Bold)
        painter.setFont(font)
        title_rect = QRectF(
            title_inset, 4.0, max(10.0, self.width - 2 * title_inset), header_height - 6
        )
        painter.drawText(
            title_rect,
            Qt.AlignCenter,
            self.display_title(),
        )

        # Specialized rendering for DebugNode vs Standard Interactive Nodes
        if self.spec.node_type == "DebugNode":
            # Pure Passive Monitor: QTabWidget renders inside via proxy.
            # Only draw the resize handle in the bottom-right corner!
            self._paint_resize_handle(painter)
        else:
            # 2. Toggle Button: Interactive switch (ON/OFF) on the left side below header
            self._paint_toggle_button(painter)

            # 3. Status Indicator: On the right side opposite the toggle button
            self._paint_status_indicator(painter)

            if self.has_play_button():
                # Trigger / AutoTrigger: Play button centered, NO icon
                self._paint_play_button(painter)
            else:
                # 4. Node Icon: centered in the body (same file as the Node Library)
                self._paint_node_icon(painter)
            # (The category / group name is intentionally not drawn inside the node.)

            # 5. Settings Icon: In the lower right corner
            self._paint_settings_icon(painter)

    def _paint_toggle_button(self, painter: QPainter) -> None:
        """Draw interactive custom toggle switch: Cyan when ON, Grey/White when OFF."""
        t_rect = self.toggle_rect()
        if not t_rect.isValid():
            return
        r = t_rect.height() / 2.0

        if self.enabled:
            # Cyan when ON
            track_color = QColor("#00BCD4")
            knob_color = QColor("#FFFFFF")
            knob_center_x = t_rect.right() - r
        else:
            # Grey/White when OFF
            track_color = QColor("#455A64")
            knob_color = QColor("#CFD8DC")
            knob_center_x = t_rect.left() + r

        # Draw track
        painter.setBrush(QBrush(track_color))
        painter.setPen(QPen(QColor("#263238"), 1.0))
        painter.drawRoundedRect(t_rect, r, r)

        # Draw knob
        painter.setBrush(QBrush(knob_color))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(
            QPointF(knob_center_x, t_rect.center().y()), r - 2.5, r - 2.5
        )

    def _paint_status_indicator(self, painter: QPainter) -> None:
        """Draw status indicator with 3 states:
        - Solid Yellow = Ready (default state)
        - Solid Red = Error
        - Blinking Green and Yellow = Working/Processing
        """
        s_rect = self.status_indicator_rect()
        if not s_rect.isValid():
            return
        r = s_rect.height() / 2.0

        if self.is_error():
            # Solid Red
            indicator_color = QColor("#F44336")
            glow_color = QColor(244, 67, 54, 80)
        elif self.is_processing():
            # Blinking Green and Yellow
            if self._blink_phase:
                indicator_color = QColor("#4CAF50")  # Green
                glow_color = QColor(76, 175, 80, 110)
            else:
                indicator_color = QColor("#FFD54F")  # Yellow
                glow_color = QColor(255, 213, 79, 110)
        else:
            # Solid Yellow = Ready (default state)
            indicator_color = QColor("#FFC107")
            glow_color = QColor(255, 193, 7, 70)

        # Glow / outer ring
        painter.setBrush(QBrush(glow_color))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(s_rect, r, r)

        # Core pill badge
        inner_rect = s_rect.adjusted(2, 2, -2, -2)
        painter.setBrush(QBrush(indicator_color))
        painter.setPen(QPen(QColor("#1A2024"), 1.0))
        painter.drawRoundedRect(inner_rect, r - 2, r - 2)

    def _paint_header_icon(self, painter: QPainter, icon: object) -> None:
        """Render the node-type icon (SVG renderer or pixmap) in the header."""
        paint_icon(painter, icon, self.header_icon_rect())

    def _paint_play_button(self, painter: QPainter) -> None:
        """Draw clickable play button (centered in body) for Trigger/AutoTrigger."""
        p_rect = self.play_rect
        if not p_rect.isValid():
            return
        painter.setBrush(QBrush(QColor("#2E7D32")))
        painter.setPen(QPen(QColor("#81C784"), 1.0))
        painter.drawRoundedRect(p_rect, 5.0, 5.0)

        painter.setFont(QFont("Segoe UI", 10, QFont.Bold))
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(p_rect, Qt.AlignCenter, "▶")

    def _paint_node_icon(self, painter: QPainter) -> None:
        """Draw dynamic icon specific to node class in lower left/center area."""
        icon_rect = self.node_icon_rect()
        if not icon_rect.isValid():
            return

        ntype = self.spec.node_type

        # 0. Icon file from the icon registry - the SAME file the Node Library
        #    shows next to the node name, just drawn larger here.
        file_icon = get_node_icon(ntype)
        if file_icon is not None and paint_icon(painter, file_icon, icon_rect):
            return

        # Placeholder glyph (no icon file yet): subtle badge + symbol
        painter.setBrush(QBrush(QColor("#182024")))
        painter.setPen(QPen(QColor("#2C3840"), 1.0))
        painter.drawRoundedRect(icon_rect, 6.0, 6.0)

        # 1. PythonScriptNode
        if ntype == "PythonScriptNode":
            painter.setFont(QFont("Segoe UI Symbol", 16, QFont.Bold))
            painter.setPen(QColor("#3776AB"))
            painter.drawText(icon_rect.adjusted(0, -2, 0, -2), Qt.AlignCenter, "🐍")

        # 2. Camera / Vision nodes
        elif "Camera" in ntype or "Image" in ntype or "Vision" in ntype or "Detector" in ntype:
            painter.setFont(QFont("Segoe UI Symbol", 15))
            painter.setPen(QColor("#00BCD4"))
            painter.drawText(icon_rect, Qt.AlignCenter, "📷")

        # 4. Delay / Timer nodes
        elif "Delay" in ntype or "Timer" in ntype:
            painter.setFont(QFont("Segoe UI Symbol", 15))
            painter.setPen(QColor("#81C784"))
            painter.drawText(icon_rect, Qt.AlignCenter, "⏱")

        # 5. Default Fallback
        else:
            painter.setFont(QFont("Segoe UI Symbol", 14))
            painter.setPen(QColor("#90A4AE"))
            painter.drawText(icon_rect, Qt.AlignCenter, "⚙")

    def _paint_settings_icon(self, painter: QPainter) -> None:
        """Draw standard, clickable gear/settings icon in lower right corner."""
        s_rect = self.settings_rect()
        if not s_rect.isValid():
            return
        gear_icon = _get_gear_pixmap()

        if gear_icon is not None and paint_icon(painter, gear_icon, s_rect):
            pass
        else:
            painter.setBrush(QBrush(QColor("#182024")))
            painter.setPen(QPen(QColor("#37474F"), 1.0))
            painter.drawRoundedRect(s_rect, 4.0, 4.0)

            painter.setFont(QFont("Segoe UI Symbol", 12))
            painter.setPen(QColor("#B0BEC5"))
            painter.drawText(s_rect, Qt.AlignCenter, "⚙")

    def _paint_resize_handle(self, painter: QPainter) -> None:
        """Render the resize grip dots in the bottom-right corner."""
        painter.setPen(QPen(QColor("#78909C"), 1.5))
        w, h = self.width, self.height
        painter.drawLine(int(w - 10), int(h - 4), int(w - 4), int(h - 10))
        painter.drawLine(int(w - 7), int(h - 4), int(w - 4), int(h - 7))
        painter.drawLine(int(w - 4), int(h - 4), int(w - 4), int(h - 4))

    def _queue_debug(self, data: dict[str, Any]) -> None:
        """Draw now if the last draw is old enough, else keep only the newest data and draw it a bit later."""
        import time  # noqa: PLC0415

        self._debug_pending = data
        if self._debug_timer.isActive():
            return
        wait_ms = DEBUG_MIN_INTERVAL_MS - (time.monotonic() - self._debug_last_draw) * 1000.0
        if wait_ms <= 0:
            self._flush_debug()
        else:
            self._debug_timer.start(int(wait_ms) + 1)

    def _flush_debug(self) -> None:
        import time  # noqa: PLC0415

        data, self._debug_pending = self._debug_pending, None
        if data is None:
            return
        self._debug_last_draw = time.monotonic()
        try:
            self.update_debug_data(payload=data.get("payload"), img_name=data.get("img"))
        except RuntimeError:          # the node was removed from the canvas while an update was waiting
            pass

    def update_debug_data(
        self,
        payload: Optional[dict[str, Any]] = None,
        img_name: Optional[str] = None,
    ) -> None:
        """Update payload text and load image from shared memory for debug visualization."""
        if payload is not None:
            self.debug_payload = payload
            try:
                self.debug_json_text = json.dumps(payload, indent=2)
            except Exception:
                self.debug_json_text = str(payload)

            if self._debug_payload_edit is not None:
                self._debug_payload_edit.setPlainText(self.debug_json_text)

        if img_name:
            self.debug_img_name = img_name
            try:
                from AiTawan.core.shm_manager import SharedMemoryManager

                arr = SharedMemoryManager.read(img_name, copy=True)
                self.debug_pixmap = _ndarray_to_qpixmap(_shrink_for_display(arr))
                self._update_debug_image_display()
            except Exception as exc:
                logger.debug(
                    f"DebugNode could not read shm image '{img_name}': {exc}"
                )
        elif img_name is None and self.debug_img_name:
            pass

        self.update()

    def trigger_execution(self) -> None:
        """Manually trigger this node by sending InjectMessage over ZMQ.

        The Engine only accepts it for Trigger/AutoTrigger nodes while the flow
        is authorized (Start Flow). The node shows "processing" ONLY when the
        Engine accepted the trigger; otherwise the reason is reported and the
        node stays in its ready state (no endless blinking).
        """
        if self.client is None:
            return
        scene = self.scene()
        sync = getattr(scene, "before_trigger", None) if scene is not None else None

        # Auto-deploy the canvas if it changed (new/removed nodes or wires)
        if callable(sync):
            sync()

        resp = self.client.inject_message(self.node_id)

        # Engine lost the node (e.g. Engine restarted): force redeploy, retry once
        if (
            callable(sync)
            and isinstance(resp, dict)
            and resp.get("status") != "ok"
            and "not found" in str(resp.get("error", ""))
            and sync(force=True)
        ):
            resp = self.client.inject_message(self.node_id)

        status = resp.get("status") if isinstance(resp, dict) else None
        if status == "ok":
            self.set_status("processing")
            return

        reason = (
            resp.get("error", "Trigger rejected by Engine")
            if isinstance(resp, dict)
            else "Trigger rejected by Engine"
        )
        logger.info(f"Trigger for '{self.node_id}' not executed: {reason}")
        self.setToolTip(str(reason))
        notifier = getattr(scene, "trigger_rejected", None) if scene is not None else None
        if notifier is not None:
            notifier.emit(self.node_id, str(reason))

    # ---------------- Mouse Events & Click Detection ----------------

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """Handle clicks on the Toggle switch, Settings icon, Play button, or Resize handle."""
        pos = event.pos()

        # 1. Resize Handle (DebugNode)
        if self.spec.node_type == "DebugNode" and self.resize_handle_rect().contains(pos):
            self._is_resizing = True
            self._resize_start_pos = event.scenePos()
            self._resize_start_size = (self.width, self.height)
            event.accept()
            return

        # 2. Toggle Switch (ON/OFF)
        if self.toggle_rect().isValid() and self.toggle_rect().contains(pos):
            self.set_enabled(not self.enabled)
            event.accept()
            return

        # 3. Settings Gear Icon
        if self.settings_rect().isValid() and self.settings_rect().contains(pos):
            self.open_settings()
            event.accept()
            return

        # 4. Trigger / AutoTrigger Play Button (▶)
        if self.has_play_button() and self.play_rect.isValid() and self.play_rect.contains(pos):
            self.trigger_execution()
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """Handle interactive resizing when dragging the resize handle."""
        if self._is_resizing:
            dx = event.scenePos().x() - self._resize_start_pos.x()
            dy = event.scenePos().y() - self._resize_start_pos.y()
            self.set_size(
                self._resize_start_size[0] + dx,
                self._resize_start_size[1] + dy,
            )
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """Handle release after resizing."""
        if self._is_resizing:
            self._is_resizing = False
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        """Double-clicking anywhere on the node opens SettingsDialog."""
        self.open_settings()
        event.accept()

    def open_settings(self) -> SettingsDialog:
        """Open the schema-driven non-modal SettingsDialog in front of the app.

        The dialog is parented to the main window so it can never open
        (invisibly) behind it.
        """
        parent = None
        scene = self.scene()
        if scene is not None and scene.views():
            parent = scene.views()[0].window()
        return SettingsDialog.open_for_node(
            node_id=self.node_id,
            spec=self.spec,
            client=self.client,
            on_applied=self._on_params_applied,
            parent=parent,
        )

    def display_title(self) -> str:
        """Header text: a node's own "title" parameter (user-given name) if it has one, else the node type name."""
        param = self.spec.get_param("title")
        title = str(param.value).strip() if param is not None and param.value is not None else ""
        return title or self.spec.name or self.node_id

    def _on_params_applied(self, new_params: dict[str, Any]) -> None:
        """Callback invoked when parameters are applied in SettingsDialog."""
        self.spec.update_params(new_params)
        if "enabled" in new_params:
            self.enabled = bool(new_params["enabled"])
        self.update()

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: Any) -> Any:
        """Notify connected edges when node position changes."""
        if change == QGraphicsItem.ItemPositionHasChanged:
            for port in self.input_ports + self.output_ports:
                for edge in port.connected_edges:
                    edge.update_path()
            # A move can turn wires into / out of loop wires -> re-lane all loops
            refresh = getattr(self.scene(), "_refresh_loop_edges", None)
            if callable(refresh):
                refresh()
        return super().itemChange(change, value)


__all__ = [
    "NodeGraphicsItem",
    "NODE_ICONS_DIR",
    "find_node_icon_path",
    "get_node_icon",
    "clear_node_icon_cache",
]
