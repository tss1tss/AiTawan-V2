"""Main Application Window for AiTawan-Platform.

Features:
- Left Panel (Node Library): pinned (not movable/floatable), shown/hidden with
  the "Node Library" toggle (Ctrl+L). Two tabs: "Original" (built-in nodes)
  and "Plugins" (nodes loaded from the external plugin folder). Node icons are
  shown here (and only here) - the top menu bar / toolbar are text-only.
- Top Toolbar (text-only, enlarged): Node Library toggle | Save | Load |
  Deploy Flow (blinks red while the canvas has un-deployed changes) |
  On <-> Off (single toggle button that authorizes / de-authorizes the flow).
- Top menu bar + toolbar are compacted to 75% of their natural height.
- Edit actions scoped to the canvas: Delete, Cut, Copy, Paste, Duplicate, Select All.
- Center Canvas: Interactive workflow canvas with Single-Wire routing.
- ZeroMQ Integration: Communicates with Engine process strictly via ZMQ messages.
"""

import json
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QMimeData, QPointF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QDrag, QFont, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDockWidget,
    QGraphicsProxyWidget,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from AiTawan.messages.schemas import NodeSpec
from AiTawan.ui.canvas.canvas_scene import CanvasScene
from AiTawan.ui.canvas.canvas_view import CanvasView
from AiTawan.ui.icon_registry import icon_registry
from AiTawan.ui.zmq_client import ZmqClient

# Global UI scale (item 1: larger UI). Base font size in points.
UI_FONT_PT = 11


def move_to_trash(path: Path) -> bool:
    """Move a file or folder to the Recycle Bin (never deletes for good). False if it failed."""
    from PySide6.QtCore import QFile

    try:
        result = QFile.moveToTrash(str(path))
    except Exception:
        return False
    return bool(result[0] if isinstance(result, tuple) else result)


class NodeLibraryTree(QTreeWidget):
    """Left panel widget listing available nodes by category tag, supporting drag-and-drop."""

    # Emitted on double-click of a node entry (adds it to the canvas center)
    node_activated = Signal(object)  # NodeSpec

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        empty_text: str = "",
    ) -> None:
        super().__init__(parent)
        self.empty_text = empty_text
        self._placeholder: Optional[QTreeWidgetItem] = None
        self.setHeaderHidden(True)
        self.setDragEnabled(True)
        self.setDropIndicatorShown(True)
        self.setStyleSheet("""
            QTreeWidget {
                background-color: #212529;
                color: #ECEFF1;
                border: none;
                font-size: 14px;
            }
            QTreeWidget::item {
                padding: 6px;
            }
            QTreeWidget::item:hover {
                background-color: #37474F;
            }
            QTreeWidget::item:selected {
                background-color: #00BCD4;
                color: #FFFFFF;
            }
        """)
        self.setIconSize(QSize(22, 22))
        self._update_placeholder()
        self.itemDoubleClicked.connect(self._on_item_double_clicked)

    def _on_item_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        spec_dict = item.data(0, Qt.UserRole)
        if spec_dict:
            try:
                self.node_activated.emit(NodeSpec(**spec_dict))
            except Exception:
                pass

    def _update_placeholder(self) -> None:
        """Show a non-draggable hint when the tree has no nodes (e.g. no plugins)."""
        has_nodes = any(
            self.topLevelItem(i).childCount() > 0
            for i in range(self.topLevelItemCount())
            if self._is_node_group(self.topLevelItem(i))
        )
        if has_nodes and self._placeholder is not None:
            idx = self.indexOfTopLevelItem(self._placeholder)
            if idx >= 0:
                self.takeTopLevelItem(idx)
            self._placeholder = None
        elif not has_nodes and self.empty_text and self._placeholder is None:
            self._placeholder = QTreeWidgetItem(self, [self.empty_text])
            self._placeholder.setFlags(Qt.ItemIsEnabled)
            self._placeholder.setForeground(0, QColor("#78909C"))
        elif self._placeholder is not None and self._placeholder.text(0) != self.empty_text:
            self._placeholder.setText(0, self.empty_text)

    PROBLEMS_CATEGORY = "Off or not loaded"

    def set_problem_plugins(self, problems: list[dict]) -> None:
        """(Re)build a non-draggable group listing plugins that did not load."""
        for i in range(self.topLevelItemCount() - 1, -1, -1):
            item = self.topLevelItem(i)
            if item.data(0, Qt.UserRole + 1) == "problems":
                self.takeTopLevelItem(i)
        if not problems:
            self._update_placeholder()
            return
        group = QTreeWidgetItem(self, [f"⚠ {self.PROBLEMS_CATEGORY}"])
        group.setData(0, Qt.UserRole + 1, "problems")
        group.setFlags(Qt.ItemIsEnabled)
        group.setForeground(0, QColor("#FF8A65"))
        group.setExpanded(True)
        for plugin in problems:
            state = plugin.get("state", "failed")
            title = f"{plugin.get('name') or plugin.get('id')}  [{state}]"
            child = QTreeWidgetItem(group, [title])
            child.setFlags(Qt.ItemIsEnabled)
            child.setData(0, Qt.UserRole + 2, plugin.get("id"))
            child.setForeground(0, QColor("#B0BEC5" if state == "disabled" else "#EF9A9A"))
            details = plugin.get("errors") or ["disabled in plugin.json"]
            child.setToolTip(0, f"{plugin.get('path', '')}\n\n" + "\n".join(f"- {d}" for d in details))
        self._update_placeholder()

    def _is_node_group(self, item: QTreeWidgetItem) -> bool:
        return item is not self._placeholder and item.data(0, Qt.UserRole + 1) != "problems"

    def find_node_item(self, node_type: str) -> Optional[QTreeWidgetItem]:
        """Library entry of ``node_type`` (None if the tree does not list it)."""
        for i in range(self.topLevelItemCount()):
            group = self.topLevelItem(i)
            if not self._is_node_group(group):
                continue
            for j in range(group.childCount()):
                child = group.child(j)
                data = child.data(0, Qt.UserRole)
                if isinstance(data, dict) and data.get("node_type") == node_type:
                    return child
        return None

    def node_count(self) -> int:
        return sum(
            self.topLevelItem(i).childCount()
            for i in range(self.topLevelItemCount())
            if self._is_node_group(self.topLevelItem(i))
        )

    @staticmethod
    def _decorate(item: QTreeWidgetItem, spec: NodeSpec) -> None:
        """Same icon FILE as the canvas node (scaled down); Trigger/AutoTrigger: none."""
        icon = icon_registry.node_qicon(spec.node_type)
        if icon is not None:
            item.setIcon(0, icon)
            item.setText(0, spec.name)
        elif not icon_registry.shows_icon(spec.node_type):
            item.setIcon(0, QIcon())
            item.setText(0, spec.name)
        else:
            item.setText(0, f"⚙ {spec.name}")
        if spec.description:
            item.setToolTip(0, spec.description)

    def clear_nodes(self) -> None:
        """Remove every node group (keeps the plugin-problems group and the placeholder)."""
        for i in range(self.topLevelItemCount() - 1, -1, -1):
            item = self.topLevelItem(i)
            if self._is_node_group(item):
                self.takeTopLevelItem(i)
        self._update_placeholder()

    def add_node_spec(self, spec: NodeSpec) -> None:
        """Add a dynamic node specification (e.g. from an external plugin) to the tree."""
        cat_name = spec.category or "Plugins"
        target_cat_item: Optional[QTreeWidgetItem] = None

        # Look for existing category item
        for i in range(self.topLevelItemCount()):
            top_item = self.topLevelItem(i)
            if self._is_node_group(top_item) and top_item.text(0) == f"📂 {cat_name}":
                target_cat_item = top_item
                break

        if target_cat_item is None:
            target_cat_item = QTreeWidgetItem(self, [f"📂 {cat_name}"])
            target_cat_item.setFlags(target_cat_item.flags() & ~Qt.ItemIsDragEnabled)
            target_cat_item.setExpanded(True)

        # Check if node already present
        for i in range(target_cat_item.childCount()):
            child = target_cat_item.child(i)
            data = child.data(0, Qt.UserRole)
            if data and data.get("node_type") == spec.node_type:
                # Update data
                child.setData(0, Qt.UserRole, spec.model_dump())
                self._decorate(child, spec)
                return

        node_item = QTreeWidgetItem(target_cat_item, [spec.name])
        self._decorate(node_item, spec)
        node_item.setData(0, Qt.UserRole, spec.model_dump())
        self._update_placeholder()

    def startDrag(self, supportedActions) -> None:
        """Pack dragged node NodeSpec into MIME data."""
        item = self.currentItem()
        if not item:
            return
        spec_dict = item.data(0, Qt.UserRole)
        if not spec_dict:
            return

        mime_data = QMimeData()
        mime_data.setData(
            "application/x-aitawan-node",
            json.dumps(spec_dict).encode("utf-8"),
        )

        drag = QDrag(self)
        drag.setMimeData(mime_data)
        drag.exec(Qt.CopyAction)


class MainWindow(QMainWindow):
    """Main application window for AiTawan visual programming platform."""

    # Poll the Engine for the node list after start-up (tests switch it off: no Engine there)
    AUTO_SYNC_LIBRARY = True

    FLOW_ON_TEXT = "On"
    FLOW_OFF_TEXT = "Off"
    TOP_BAR_SCALE = 0.75  # menu bar + toolbar height relative to natural size

    def __init__(
        self,
        rep_endpoint: str = "tcp://127.0.0.1:5555",
        pub_endpoint: str = "tcp://127.0.0.1:5556",
        parent: Optional[QWidget] = None,
        plugin_dir: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        from AiTawan.app_config import APP_DISPLAY_NAME, COMPANY_NAME

        self.setWindowTitle(f"{APP_DISPLAY_NAME} — {COMPANY_NAME}")
        self.resize(1440, 900)
        self._apply_ui_scale()

        self.plugin_dir: Optional[str] = plugin_dir
        self.plugin_statuses: dict[str, dict] = {}  # last GetPluginStatus, by plugin id

        # Plugin icons live next to the plugins: <plugin_dir>/icons/<node_type>.<ext>
        if plugin_dir:
            from pathlib import Path as _Path

            icon_registry.add_node_icon_dir(_Path(plugin_dir) / "icons")

        # 1. ZMQ Client
        self.client = ZmqClient(
            rep_endpoint=rep_endpoint,
            pub_endpoint=pub_endpoint,
            parent=self,
        )

        # 2. Canvas Scene & View
        self.scene = CanvasScene(client=self.client, parent=self)
        self.view = CanvasView(self.scene, parent=self)
        self.setCentralWidget(self.view)

        # 3. Connect real-time status updates from ZMQ PUB to Canvas
        self.client.status_received.connect(self._on_status_received)
        self.scene.trigger_rejected.connect(self._on_trigger_rejected)

        # Canvas -> Engine auto-sync: the canvas topology last deployed to the
        # Engine. Start Flow and Trigger clicks deploy automatically when the
        # canvas has changed, so nodes are never "not found in engine".
        self._deployed_signature: Optional[str] = None
        self.scene.before_trigger = self.sync_flow_to_engine

        # Flow authorization state (Start/Stop toggle)
        self._flow_running = False

        # 4. Setup UI Panels
        self._setup_dock_library()
        self._setup_actions()
        self._setup_menubar()
        self._setup_toolbar()
        self._setup_statusbar()
        self._compact_top_bars()

        # 5. Deploy alert: blink the Deploy button while changes are un-deployed
        self._deploy_blink_on = False
        self._deploy_blink_timer = QTimer(self)
        self._deploy_blink_timer.setInterval(500)
        self._deploy_blink_timer.timeout.connect(self._on_deploy_blink_tick)
        self.scene.canvas_changed.connect(self._update_deploy_alert)
        self.scene.connection_rejected.connect(self._on_connection_rejected)

        # Connect client to Engine
        self.client.start()
        # Node Library: filled from the Engine as soon as it answers (timer owned by the
        # window, so it stops with it)
        self._library_sync_timer = QTimer(self)
        self._library_sync_timer.setSingleShot(True)
        self._library_sync_timer.timeout.connect(self._initial_library_sync)
        if self.AUTO_SYNC_LIBRARY:
            self._library_sync_timer.start(200)

    # ------------------------------------------------------------------
    # Look & feel
    # ------------------------------------------------------------------

    def _apply_ui_scale(self) -> None:
        """Larger, text-only chrome (menu bar, toolbar, status bar, tabs)."""
        font = QFont(self.font())
        font.setPointSize(UI_FONT_PT)
        self.setFont(font)
        self.setStyleSheet(f"""
            QMenuBar {{ font-size: {UI_FONT_PT}pt; padding: 4px 6px; }}
            QMenuBar::item {{ padding: 6px 12px; }}
            QMenu {{ font-size: {UI_FONT_PT}pt; }}
            QMenu::item {{ padding: 7px 28px 7px 20px; }}
            QToolBar {{ spacing: 6px; padding: 4px 6px; }}
            QToolBar QToolButton {{
                font-size: {UI_FONT_PT}pt; padding: 7px 16px;
                border-radius: 4px; min-height: 22px;
            }}
            QToolBar QToolButton:checked {{ background-color: #37474F; color: #FFFFFF; }}
            QStatusBar {{ font-size: {UI_FONT_PT}pt; }}
            QStatusBar QLabel {{ padding: 2px 8px; }}
            QTabBar::tab {{ font-size: {UI_FONT_PT}pt; padding: 8px 18px; }}
        """)

    # Tighter paddings so the content fits the 75%-height bars
    _COMPACT_BARS_QSS = """
        QMenuBar { padding: 0px 4px; }
        QMenuBar::item { padding: 2px 10px; }
        QToolBar { padding: 1px 4px; spacing: 4px; }
        QToolBar QToolButton { padding: 2px 14px; min-height: 0px; }
    """

    def _compact_top_bars(self) -> None:
        """Shrink the top menu bar and toolbar to TOP_BAR_SCALE of their natural height."""
        menubar, toolbar = self.menuBar(), self.toolbar
        natural_menu = menubar.sizeHint().height()
        natural_tool = toolbar.sizeHint().height()

        self.setStyleSheet(self.styleSheet() + self._COMPACT_BARS_QSS)

        menu_h = max(18, round(natural_menu * self.TOP_BAR_SCALE))
        tool_h = max(20, round(natural_tool * self.TOP_BAR_SCALE))
        menubar.setFixedHeight(menu_h)
        toolbar.setFixedHeight(tool_h)
        self._top_bar_heights = {
            "menu": (natural_menu, menu_h),
            "toolbar": (natural_tool, tool_h),
        }

    # ------------------------------------------------------------------
    # Actions / menus / toolbar  (all text-only - no icons)
    # ------------------------------------------------------------------

    def _setup_actions(self) -> None:
        # File
        self.action_save = QAction("Save Flow", self)
        self.action_save.setShortcut(QKeySequence.Save)
        self.action_save.triggered.connect(lambda: self.save_flow())

        self.action_load = QAction("Load Flow", self)
        self.action_load.setShortcut(QKeySequence.Open)
        self.action_load.triggered.connect(lambda: self.load_flow())

        # Flow
        self.action_deploy = QAction("Deploy Flow", self)
        self.action_deploy.setShortcut("Ctrl+D")
        self.action_deploy.triggered.connect(self.deploy_flow)

        # Start/Stop is ONE toggle button labelled "On" <-> "Off"
        self.action_start = QAction(self.FLOW_ON_TEXT, self)
        self.action_start.setCheckable(True)
        self.action_start.setShortcut("F5")
        self.action_start.setToolTip("On: authorize the flow  /  Off: revoke it (F5)")
        self.action_start.triggered.connect(self._toggle_flow)
        self.action_run = self.action_start  # alias

        # View: pin/unpin is not allowed, but the library can be shown/hidden
        self.action_toggle_library = QAction("Node Library", self)
        self.action_toggle_library.setCheckable(True)
        self.action_toggle_library.setChecked(True)
        self.action_toggle_library.setShortcut("Ctrl+L")
        self.action_toggle_library.setToolTip("Show / hide the Node Library (Ctrl+L)")
        self.action_toggle_library.toggled.connect(self.library_dock.setVisible)

        # Edit (scoped to the canvas so text fields keep their own shortcuts)
        def _canvas_action(text, shortcut, slot) -> QAction:
            act = QAction(text, self)
            act.setShortcuts(shortcut if isinstance(shortcut, list) else [shortcut])
            act.setShortcutContext(Qt.WidgetWithChildrenShortcut)
            act.triggered.connect(slot)
            self.view.addAction(act)
            return act

        self.action_delete = _canvas_action(
            "Delete",
            [QKeySequence(QKeySequence.Delete), QKeySequence(Qt.Key_Backspace)],
            self._delete_selected,
        )
        self.action_cut = _canvas_action("Cut", QKeySequence(QKeySequence.Cut), self._cut)
        self.action_copy = _canvas_action("Copy", QKeySequence(QKeySequence.Copy), self._copy)
        self.action_paste = _canvas_action("Paste", QKeySequence(QKeySequence.Paste), self._paste)
        self.action_duplicate = _canvas_action(
            "Duplicate", QKeySequence("Ctrl+Shift+D"), self._duplicate
        )
        self.action_select_all = _canvas_action(
            "Select All", QKeySequence(QKeySequence.SelectAll), self._select_all
        )

    def _setup_menubar(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        file_menu.addAction(self.action_save)
        file_menu.addAction(self.action_load)

        edit_menu = menubar.addMenu("&Edit")
        for act in (self.action_cut, self.action_copy, self.action_paste,
                    self.action_duplicate):
            edit_menu.addAction(act)
        edit_menu.addSeparator()
        edit_menu.addAction(self.action_delete)
        edit_menu.addAction(self.action_select_all)

        flow_menu = menubar.addMenu("F&low")
        flow_menu.addAction(self.action_deploy)
        flow_menu.addAction(self.action_start)

        view_menu = menubar.addMenu("&View")
        view_menu.addAction(self.action_toggle_library)

        plugins_menu = menubar.addMenu("&Plugins")
        act = plugins_menu.addAction("New box… (Node Builder)")
        act.setShortcut(QKeySequence("Ctrl+Shift+N"))
        act.triggered.connect(lambda: self.open_node_builder())
        act = plugins_menu.addAction("Reload plugins")
        act.triggered.connect(lambda: self.reload_plugins())
        plugins_menu.addSeparator()
        act = plugins_menu.addAction("Open plugin folder")
        act.triggered.connect(self._open_plugin_folder)

        tools_menu = menubar.addMenu("&Tools")
        act = tools_menu.addAction("Database Connections…")
        act.triggered.connect(lambda: self.open_db_connections())

        # Help: everything a user / support needs without hunting for folders
        help_menu = menubar.addMenu("&Help")
        act = help_menu.addAction("Open Plugin Folder")
        act.triggered.connect(self._open_plugin_folder)
        act = help_menu.addAction("Open Log Folder")
        act.triggered.connect(self._open_log_folder)
        help_menu.addSeparator()
        act = help_menu.addAction("About AiTawan Platform")
        act.triggered.connect(self._show_about)

    def _setup_toolbar(self) -> None:
        toolbar = QToolBar("Main Controls", self)
        toolbar.setObjectName("MainToolbar")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonTextOnly)
        toolbar.toggleViewAction().setVisible(False)  # cannot be hidden via context menu
        self.addToolBar(toolbar)
        self.toolbar = toolbar

        toolbar.addAction(self.action_toggle_library)
        toolbar.addSeparator()
        toolbar.addAction(self.action_save)
        toolbar.addAction(self.action_load)
        toolbar.addSeparator()
        toolbar.addAction(self.action_deploy)
        toolbar.addAction(self.action_start)

        self.btn_deploy: Optional[QToolButton] = toolbar.widgetForAction(self.action_deploy)
        self.btn_start: Optional[QToolButton] = toolbar.widgetForAction(self.action_start)
        self._deploy_default_style = ""
        self._update_start_button_style()

    # ------------------------------------------------------------------
    # Help actions
    # ------------------------------------------------------------------

    @staticmethod
    def _open_folder(path: str) -> bool:
        from pathlib import Path as _Path

        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        folder = _Path(path)
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _open_plugin_folder(self) -> None:
        if not self.plugin_dir or not self._open_folder(self.plugin_dir):
            self.lbl_status.setText(f"Cannot open plugin folder: {self.plugin_dir}")

    def open_db_connections(self) -> None:
        """Tools > Database Connections… (profiles used by database boxes, e.g. PostgreSQL)."""
        from AiTawan.ui.db_connections_dialog import DbConnectionsDialog

        DbConnectionsDialog(client=self.client, parent=self).exec()

    def _open_log_folder(self) -> None:
        from AiTawan.app_config import log_dir

        if not self._open_folder(str(log_dir())):
            self.lbl_status.setText(f"Cannot open log folder: {log_dir()}")

    def about_text(self) -> str:
        from AiTawan.app_config import (
            APP_DISPLAY_NAME,
            APP_VERSION,
            COMPANY_NAME,
            log_dir,
            machine_config_dir,
            user_config_dir,
        )

        return (
            f"<b>{APP_DISPLAY_NAME}</b> version {APP_VERSION}<br>"
            f"© {COMPANY_NAME}<br><br>"
            f"Plugin folder: {self.plugin_dir or '-'}<br>"
            f"Log folder: {log_dir()}<br>"
            f"Settings: {machine_config_dir() / 'config.json'}<br>"
            f"User settings: {user_config_dir() / 'config.json'}<br><br>"
            "When reporting a problem, please attach the files from the log folder."
        )

    def _show_about(self) -> None:
        QMessageBox.about(self, "About AiTawan Platform", self.about_text())

    # ------------------------------------------------------------------
    # Edit actions
    # ------------------------------------------------------------------

    # Ctrl+C / Ctrl+X / Ctrl+V / Ctrl+A / Delete are CONTEXTUAL:
    # - focus in a text field (incl. text areas embedded in canvas nodes, e.g.
    #   the Debug node's payload view) -> act on the TEXT
    # - otherwise (canvas) -> act on the selected NODES

    _TEXT_WIDGET_TYPES = (QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox, QComboBox)

    def _text_target(self) -> Optional[QWidget]:
        """The text-editing widget that currently has keyboard focus, if any."""
        widget = QApplication.focusWidget()
        if widget is self.view or widget is self.view.viewport():
            # Widgets embedded in the scene receive focus through a proxy item
            item = self.scene.focusItem()
            if isinstance(item, QGraphicsProxyWidget) and item.widget() is not None:
                inner = item.widget().focusWidget() or item.widget()
                widget = inner
            else:
                return None
        if widget is None:
            return None
        if isinstance(widget, QComboBox):
            widget = widget.lineEdit()
        elif isinstance(widget, QAbstractSpinBox):
            widget = widget.findChild(QLineEdit)
        if isinstance(widget, (QLineEdit, QPlainTextEdit, QTextEdit)):
            return widget
        return None

    @staticmethod
    def _text_delete(widget: QWidget) -> None:
        if isinstance(widget, QLineEdit):
            if not widget.isReadOnly():
                widget.del_()
        elif isinstance(widget, (QPlainTextEdit, QTextEdit)):
            if not widget.isReadOnly():
                widget.textCursor().deleteChar()

    def _delete_selected(self) -> None:
        text = self._text_target()
        if text is not None:
            self._text_delete(text)
            return
        count = self.scene.delete_selected()
        if count:
            self.lbl_status.setText(f"Deleted {count} item(s)")

    def _copy(self) -> None:
        text = self._text_target()
        if text is not None:
            text.copy()
            return
        count = self.scene.copy_selected()
        if count:
            self.lbl_status.setText(f"Copied {count} node(s)")

    def _cut(self) -> None:
        text = self._text_target()
        if text is not None:
            if text.isReadOnly():
                text.copy()
            else:
                text.cut()
            return
        count = self.scene.cut_selected()
        if count:
            self.lbl_status.setText(f"Cut {count} node(s)")

    def _paste(self) -> None:
        text = self._text_target()
        if text is not None:
            if not text.isReadOnly():
                text.paste()
            return
        created = self.scene.paste()
        if created:
            self.lbl_status.setText(f"Pasted {len(created)} node(s)")

    def _select_all(self) -> None:
        text = self._text_target()
        if text is not None:
            text.selectAll()
            return
        self.scene.select_all()

    def _duplicate(self) -> None:
        created = self.scene.duplicate_selected()
        if created:
            self.lbl_status.setText(f"Duplicated {len(created)} node(s)")

    def _add_node_at_view_center(self, spec: NodeSpec) -> None:
        """Double-click in the Node Library -> place the node in the canvas center."""
        center = self.view.mapToScene(self.view.viewport().rect().center())
        node = self.scene.add_node_item(spec, QPointF(center.x() - 90, center.y() - 55))
        for item in self.scene.selectedItems():
            item.setSelected(False)
        node.setSelected(True)
        self.view.setFocus()

    def _on_connection_rejected(self, reason: str) -> None:
        self.lbl_status.setText(reason)

    # ------------------------------------------------------------------
    # Deploy alert (blinking red Deploy button)
    # ------------------------------------------------------------------

    def has_undeployed_changes(self) -> bool:
        nodes, edges = self._build_deploy_payload(self.scene.to_dict())
        current = self._flow_signature(nodes, edges)
        if self._deployed_signature is None:
            # Nothing deployed yet: an empty canvas is not "dirty"
            return bool(nodes)
        return current != self._deployed_signature

    def _update_deploy_alert(self) -> None:
        dirty = self.has_undeployed_changes()
        if dirty and not self._deploy_blink_timer.isActive():
            self.action_deploy.setToolTip("Un-deployed changes - click to deploy (Ctrl+D)")
            self._deploy_blink_on = True
            self._apply_deploy_style()
            self._deploy_blink_timer.start()
        elif not dirty:
            self._deploy_blink_timer.stop()
            self._deploy_blink_on = False
            self.action_deploy.setToolTip("Canvas is deployed")
            self._apply_deploy_style()

    def _on_deploy_blink_tick(self) -> None:
        self._deploy_blink_on = not self._deploy_blink_on
        self._apply_deploy_style()

    def _apply_deploy_style(self) -> None:
        if self.btn_deploy is None:
            return
        if self._deploy_blink_on:
            self.btn_deploy.setStyleSheet(
                "QToolButton { background-color: #D32F2F; color: #FFFFFF; font-weight: bold; }"
            )
        elif self._deploy_blink_timer.isActive():
            self.btn_deploy.setStyleSheet(
                "QToolButton { background-color: #5D1F1F; color: #FFCDD2; font-weight: bold; }"
            )
        else:
            self.btn_deploy.setStyleSheet(self._deploy_default_style)

    @property
    def deploy_alert_active(self) -> bool:
        return self._deploy_blink_timer.isActive()

    def save_flow(self, file_path: Optional[str] = None) -> Optional[str]:
        """Save current canvas workflow to a .aiflow JSON file."""
        if not file_path:
            file_path, _ = QFileDialog.getSaveFileName(
                self, "Save Flow", "", "AiTawan Flow (*.aiflow);;All Files (*)"
            )
        if not file_path:
            return None

        if not file_path.endswith(".aiflow"):
            file_path += ".aiflow"

        flow_dict = self.scene.to_dict()
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(flow_dict, f, indent=2)
            self.lbl_status.setText(f"Saved: {file_path}")
            return file_path
        except Exception as exc:
            self.lbl_status.setText(f"Save failed: {exc}")
            return None

    def load_flow(self, file_path: Optional[str] = None) -> Optional[dict]:
        """Load workflow from a .aiflow JSON file, reconstruct canvas, and deploy to Engine."""
        if not file_path:
            file_path, _ = QFileDialog.getOpenFileName(
                self, "Load Flow", "", "AiTawan Flow (*.aiflow);;All Files (*)"
            )
        if not file_path:
            return None

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                flow_dict = json.load(f)

            # 1. Rebuild UI Canvas
            self.scene.load_dict(flow_dict)

            # 2. Deploy to Engine
            nodes, edges = self._build_deploy_payload(flow_dict)
            resp = self.client.deploy_flow(nodes=nodes, edges=edges)
            if resp.get("status") == "ok":
                self._deployed_signature = self._flow_signature(nodes, edges)
                self._update_deploy_alert()
                self.lbl_status.setText(
                    f"Loaded & Deployed: {file_path} ({len(nodes)} nodes, {len(edges)} edges)"
                )
            else:
                self.lbl_status.setText(
                    f"Loaded canvas, deploy warning: {resp.get('error')}"
                )

            return flow_dict
        except Exception as exc:
            self.lbl_status.setText(f"Load failed: {exc}")
            return None

    @staticmethod
    def _build_deploy_payload(
        flow_dict: dict,
    ) -> tuple[list[dict], list[dict]]:
        """Convert a canvas/.aiflow dict into DeployFlow nodes & edges."""
        nodes = [
            {
                "node_id": nd["node_id"],
                "node_type": nd["node_type"],
                "params": nd.get("params", {}),
            }
            for nd in flow_dict.get("nodes", [])
        ]
        edges = [
            {
                "source": ed["source"],
                "target": ed["target"],
                "source_port": int(ed.get("source_port", 0) or 0),
            }
            for ed in flow_dict.get("edges", [])
        ]
        return nodes, edges

    @staticmethod
    def _flow_signature(nodes: list[dict], edges: list[dict]) -> str:
        """Topology fingerprint (node ids/types + edges).

        Params are excluded on purpose: they are synced live via UpdateParams,
        and a param tweak must not force a redeploy that interrupts the flow.
        """
        topo = {
            "nodes": sorted((n["node_id"], n["node_type"]) for n in nodes),
            "edges": sorted((e["source"], e["target"], e.get("source_port", 0)) for e in edges),
        }
        return json.dumps(topo, sort_keys=True)

    def deploy_flow(self) -> dict:
        """Serialize current canvas workflow and deploy directly to Engine over ZMQ."""
        nodes, edges = self._build_deploy_payload(self.scene.to_dict())

        resp = self.client.deploy_flow(nodes=nodes, edges=edges)
        if resp.get("status") == "ok":
            self._deployed_signature = self._flow_signature(nodes, edges)
            self.lbl_status.setText(f"Flow deployed ({len(nodes)} nodes, {len(edges)} edges)")
        else:
            self._deployed_signature = None
            self.lbl_status.setText(f"Deploy error: {resp.get('error')}")
        self._update_deploy_alert()
        return resp

    def sync_flow_to_engine(self, force: bool = False) -> bool:
        """Deploy the canvas to the Engine if it changed since the last deploy.

        Called automatically before Start Flow and before every Trigger click.
        Returns True when the Engine holds the current canvas topology.
        """
        nodes, edges = self._build_deploy_payload(self.scene.to_dict())
        if not force and self._flow_signature(nodes, edges) == self._deployed_signature:
            return True
        return self.deploy_flow().get("status") == "ok"

    def refresh_library_from_engine(self, timeout_ms: Optional[int] = None) -> bool:
        """Rebuild both library tabs from the Engine's registered NodeSpecs.

        The library is replaced (not merged) so removed / disabled plugins disappear.
        Returns True when the Engine answered.
        """
        if timeout_ms is None:
            resp = self.client.get_available_nodes()
        else:  # startup polling: one short attempt, never block the UI for long
            resp = self.client.get_available_nodes(timeout_ms=timeout_ms, max_retries=1)
        if resp.get("status") == "ok":
            self.library_tree.clear_nodes()
            self.plugin_tree.clear_nodes()
            self.scene.known_specs.clear()  # removed / disabled plugins are no longer known
            self.library_tree.empty_text = "The Engine reported no nodes"
            for spec_dict in resp.get("nodes", []):
                origin = spec_dict.get("origin", "builtin")
                spec = NodeSpec(**spec_dict)
                # Plugin icons: explicit path resolved by the Engine (NodeSpec.icon)
                if spec.icon:
                    icon_registry.set_explicit_icon(spec.node_type, spec.icon)
                target = self.plugin_tree if origin == "plugin" else self.library_tree
                target.add_node_spec(spec)
                # Authoritative port layout used when loading older .aiflow files
                self.scene.known_specs[spec.node_type] = spec
            self.scene.update()  # repaint canvas nodes with any newly resolved icons
            self.refresh_plugin_status()
            self.library_tree._update_placeholder()
            return True
        return False

    def _initial_library_sync(self) -> None:
        """Fill the library as soon as the Engine answers (it starts in its own process).

        Retries every second for 60 s; the "plugins_loaded" event refreshes it again later.
        """
        self._library_sync_attempts = getattr(self, "_library_sync_attempts", 0) + 1
        try:
            done = self.refresh_library_from_engine(timeout_ms=250)
        except Exception:
            done = False
        if not done and self._library_sync_attempts < 60:
            self._library_sync_timer.start(1000)
        elif not done:
            self.library_tree.empty_text = "Engine not reachable - restart the program"
            self.library_tree._update_placeholder()

    def refresh_plugin_status(self) -> None:
        """Show plugins that failed to load (with reasons) in the Plugins tab."""
        try:
            resp = self.client.get_plugin_status()
        except Exception:
            resp = {}
        plugins = resp.get("plugins", []) if isinstance(resp, dict) and resp.get("status") == "ok" else []
        self.plugin_statuses = {p.get("id"): p for p in plugins if isinstance(p, dict) and p.get("id")}
        problems = [p for p in plugins if p.get("state") in ("failed", "incompatible", "disabled")]
        self.plugin_tree.set_problem_plugins(problems)

        count = self.plugin_tree.node_count()
        label = f"Plugins ({count})" if count else "Plugins"
        failed = sum(1 for p in problems if p.get("state") != "disabled")
        if failed:
            label += f" ⚠{failed}"
            self.lbl_status.setText(
                f"{failed} plugin(s) failed to load - see the Plugins tab for details"
            )
        self.library_tabs.setTabText(1, label)

    # ------------------------------------------------------------------
    # Plugins: Node Builder, reload, switch on / off, delete, export
    # ------------------------------------------------------------------

    # Message boxes of the plugin actions (methods so tests can replace them)
    def _warn(self, title: str, text: str) -> None:
        QMessageBox.warning(self, title, text)

    def _info(self, title: str, text: str) -> None:
        QMessageBox.information(self, title, text)

    def _ask(self, title: str, text: str) -> bool:
        return QMessageBox.question(self, title, text) == QMessageBox.Yes

    def plugin_root(self) -> Path:
        from AiTawan.app_config import DEFAULT_PLUGIN_DIR

        return Path(self.plugin_dir or DEFAULT_PLUGIN_DIR)

    def _plugin_folder(self, plugin_id: str) -> Optional[Path]:
        path = (self.plugin_statuses.get(plugin_id) or {}).get("path")
        folder = Path(path) if path else self.plugin_root() / plugin_id
        return folder if folder.exists() else None

    def open_node_builder(self, plugin_id: Optional[str] = None) -> Optional[Path]:
        """New box (no plugin_id) or Edit box; loads the result without restarting."""
        from AiTawan.nodebuilder import BuilderError, load_design
        from AiTawan.ui.node_builder_dialog import NodeBuilderDialog

        folder = design = None
        if plugin_id:
            folder = self._plugin_folder(plugin_id)
            if folder is None or not folder.is_dir():
                self._warn("Edit box", f"Plugin folder of '{plugin_id}' not found.")
                return None
            try:
                design = load_design(folder)
            except BuilderError as exc:
                self._warn("Edit box", str(exc))
                return None
            if design is None:
                self._info(
                    "Edit box",
                    f"'{plugin_id}' was not made with the Node Builder - edit its files by hand:\n{folder}",
                )
                return None
        categories = sorted({s.category for s in self.scene.known_specs.values() if s.category})
        dialog = NodeBuilderDialog(
            plugin_root=self.plugin_root(), existing_node_types=set(self.scene.known_specs),
            categories=categories, folder=folder, design=design, parent=self,
        )
        accepted = bool(dialog.exec())  # 1 = accepted, 0 = cancelled
        result_folder = dialog.result_folder
        node_type = dialog.result_node_type
        export_after = dialog.export_requested
        dialog.deleteLater()
        if not accepted or result_folder is None:
            return None
        if self._flow_running and self._ask(
            "Node Builder",
            f"Saved in {result_folder}.\n\nThe flow is On; plugins are loaded only while it is Off.\n"
            "Switch the flow Off now and load the box?",
        ):
            self._stop_flow()
            if self._flow_running:  # stop failed: keep its error in the status bar
                return result_folder
        if self._flow_running:
            self.lbl_status.setText(f"Saved {result_folder} - switch the flow Off and click ⟳ Reload to load it")
            return result_folder
        if self.reload_plugins():
            self.show_plugin_box(node_type, result_folder.name, result_folder)
        if export_after:
            self.export_plugin_as_builtin(result_folder.name)
        return result_folder

    def show_plugin_box(self, node_type: str, plugin_id: str, folder: Optional[Path] = None) -> bool:
        """Open the Plugins tab and select the box; say why if it did not load."""
        self.library_dock.setVisible(True)
        if self.action_toggle_library.isCheckable():
            self.action_toggle_library.setChecked(True)
        self.library_tabs.setCurrentIndex(1)
        item = self.plugin_tree.find_node_item(node_type) if node_type else None
        if item is not None:
            self.plugin_tree.setCurrentItem(item)
            self.plugin_tree.scrollToItem(item)
            ready = f"Box '{item.text(0).lstrip('⚙ ')}' is ready in the Plugins tab - drag it onto the canvas"
            previous = self.lbl_status.text()
            self.lbl_status.setText(f"{ready} · {previous}" if previous.startswith("Plugins reloaded") else ready)
            return True
        status = self.plugin_statuses.get(plugin_id) or {}
        state = status.get("state") or "not reported by the Engine"
        errors = status.get("errors") or []
        details = "\n".join(f"- {e}" for e in errors[:8]) or (
            "Click ⟳ Reload, or restart the program. If it still does not appear, check that the plugin "
            f"folder of the program is {self.plugin_root()} (Help > About).")
        self._warn("Node Builder", f"The box was saved in {folder or plugin_id} but is not loaded ({state}).\n\n{details}")
        return False

    @staticmethod
    def _spec_shape(spec: NodeSpec) -> tuple:
        """What a box on the canvas shows (values the user set are not part of it)."""
        params = tuple(
            (p.name, p.type, p.label, p.description, repr(p.default), tuple(p.options or ()),
             p.min_value, p.max_value, p.step, p.widget, repr(getattr(p, "file_filter", None)))
            for p in spec.params
        )
        ports = (repr(getattr(spec, "inputs_info", None)), repr(getattr(spec, "outputs_info", None)))
        return (spec.name, spec.category, spec.description, spec.inputs, spec.outputs, params, ports)

    def reload_plugins(self) -> bool:
        """Engine re-reads the plugin folder; library and canvas boxes follow. Flow must be Off."""
        if self._flow_running:
            self.lbl_status.setText("Switch the flow Off before reloading plugins")
            return False
        before = {nt: self._spec_shape(spec) for nt, spec in self.scene.known_specs.items()}
        resp = self.client.reload_plugins()
        if resp.get("status") != "ok":
            self.lbl_status.setText(f"Reload failed: {resp.get('error')}")
            return False
        self._deployed_signature = None  # the Engine dropped its flow: deploy again on next On
        self._update_deploy_alert()
        self.refresh_library_from_engine()

        changed = {
            nt: spec for nt, spec in self.scene.known_specs.items()
            if nt in before and before[nt] != self._spec_shape(spec)
        }
        result = self.scene.replace_node_specs(changed) if changed else {"replaced": [], "dropped_wires": []}
        unknown = sorted({n.spec.node_type for n in self.scene.nodes.values()
                          if n.spec.node_type not in self.scene.known_specs})

        text = (f"Plugins reloaded: {resp.get('loaded', 0)} loaded, {resp.get('failed', 0)} failed, "
                f"{resp.get('disabled', 0)} off")
        if result["replaced"]:
            text += f" · {len(result['replaced'])} box(es) on the canvas updated"
        if result["dropped_wires"]:
            text += f" · {len(result['dropped_wires'])} wire(s) removed (output no longer exists)"
        if unknown:
            text += " · boxes that cannot run (plugin removed / off): " + ", ".join(unknown)
        self.lbl_status.setText(text)
        return True

    def _plugin_context_menu(self, pos) -> None:
        from AiTawan.nodebuilder import load_design

        item = self.plugin_tree.itemAt(pos)
        plugin_id = None
        if item is not None:
            data = item.data(0, Qt.UserRole)
            if isinstance(data, dict):
                plugin_id = data.get("plugin_id")
            plugin_id = plugin_id or item.data(0, Qt.UserRole + 2)

        menu = QMenu(self)
        if plugin_id:
            status = self.plugin_statuses.get(plugin_id) or {}
            folder = self._plugin_folder(plugin_id)
            is_package = status.get("kind", "package") == "package" and folder is not None and folder.is_dir()
            try:
                made_by_builder = is_package and load_design(folder) is not None
            except Exception:
                made_by_builder = False
            title = menu.addAction(f"Plugin: {status.get('name') or plugin_id}")
            title.setEnabled(False)
            act = menu.addAction("Edit box…")
            act.setEnabled(made_by_builder)
            if not made_by_builder:
                act.setToolTip("Only boxes made with the Node Builder")
            act.triggered.connect(lambda: self.open_node_builder(plugin_id))
            is_off = status.get("state") == "disabled"
            act = menu.addAction("Switch on" if is_off else "Switch off")
            act.setEnabled(is_package)
            act.triggered.connect(lambda: self.set_plugin_enabled(plugin_id, is_off))
            act = menu.addAction("Delete (move to Recycle Bin)…")
            act.setEnabled(folder is not None)
            act.triggered.connect(lambda: self.delete_plugin(plugin_id))
            act = menu.addAction("Open its folder")
            act.setEnabled(folder is not None)
            act.triggered.connect(lambda: folder is not None and self._open_folder(str(folder if folder.is_dir() else folder.parent)))
            menu.addSeparator()
            act = menu.addAction("Export as built-in node (source code)…")
            act.setEnabled(made_by_builder)  # always listed; explains itself when it cannot run
            act.triggered.connect(lambda: self.export_plugin_as_builtin(plugin_id))
            menu.addSeparator()
        menu.addAction("+ New box…").triggered.connect(lambda: self.open_node_builder())
        menu.addAction("Reload plugins").triggered.connect(lambda: self.reload_plugins())
        menu.exec(self.plugin_tree.viewport().mapToGlobal(pos))

    def set_plugin_enabled(self, plugin_id: str, enabled: bool) -> bool:
        from AiTawan.nodebuilder import BuilderError, set_plugin_enabled

        if self._flow_running:
            self.lbl_status.setText("Switch the flow Off first")
            return False
        folder = self._plugin_folder(plugin_id)
        if folder is None or not folder.is_dir():
            self.lbl_status.setText(f"Plugin folder of '{plugin_id}' not found")
            return False
        try:
            set_plugin_enabled(folder, enabled)
        except (BuilderError, OSError) as exc:
            self._warn("Plugins", str(exc))
            return False
        return self.reload_plugins()

    def delete_plugin(self, plugin_id: str, confirm: bool = True) -> bool:
        """Move the plugin folder (or legacy .py file) to the Recycle Bin, then reload."""
        if self._flow_running:
            self.lbl_status.setText("Switch the flow Off first")
            return False
        folder = self._plugin_folder(plugin_id)
        if folder is None:
            self.lbl_status.setText(f"Plugin '{plugin_id}' not found")
            return False
        if confirm and not self._ask(
            "Delete plugin",
            f"Move '{folder}' to the Recycle Bin?\n\n"
            "Boxes of this plugin on the canvas will not run any more. "
            "You can restore the folder from the Recycle Bin.",
        ):
            return False
        if not move_to_trash(folder):  # never delete for good: tell the user instead
            self._warn("Delete plugin",
                       f"Could not move '{folder}' to the Recycle Bin. Close programs that "
                       "use its files, or delete the folder in Explorer.")
            return False
        return self.reload_plugins()

    def export_plugin_as_builtin(self, plugin_id: str) -> Optional[Path]:
        """Developers (running from source): copy a Node Builder box into builtin_nodes."""
        from AiTawan.nodebuilder import BuilderError, builtin_export_problem, builtin_nodes_dir, export_builtin

        folder = self._plugin_folder(plugin_id)
        problem = builtin_export_problem()
        target = builtin_nodes_dir()
        if problem or target is None:
            self._info("Export as built-in node", problem or "Not available in this program.")
            return None
        if folder is None:
            self._warn("Export as built-in node", f"Plugin folder of '{plugin_id}' not found.")
            return None
        if not self._ask(
            "Export as built-in node",
            f"Copy '{plugin_id}' into the source code as a built-in node?\n\n{target}\n\n"
            "It is then compiled into the program at the next build. The plugin is switched off "
            "so the two do not clash. Restart the platform to use the built-in node.",
        ):
            return None
        try:
            module = export_builtin(folder, target)
        except (BuilderError, OSError) as exc:
            self._warn("Export as built-in node", str(exc))
            return None
        self.set_plugin_enabled(plugin_id, False)
        self._info(
            "Export as built-in node",
            f"Written: {module}\nRegistered in builtin_nodes/__init__.py (BUILTIN_NODES).\n\n"
            "Restart the platform to load it; add tests, then rebuild the program to ship it.",
        )
        return module

    def _setup_dock_library(self) -> None:
        """Left Node Library: pinned in place (not movable / floatable / closable),
        shown or hidden only via the "Node Library" toggle. Tabs: Original | Plugins."""
        dock = QDockWidget("Node Library", self)
        dock.setObjectName("NodeLibraryDock")
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea)
        dock.setTitleBarWidget(QWidget(dock))  # no title bar -> cannot be dragged
        dock.setMinimumWidth(260)

        self.library_tabs = QTabWidget(dock)
        self.library_tabs.setDocumentMode(True)

        # Tab 1: Original (built-in nodes shipped with the platform)
        # Filled from the Engine (the only list of built-in nodes is builtin_nodes.BUILTIN_NODES)
        self.library_tree = NodeLibraryTree(self.library_tabs, empty_text="Loading nodes from the Engine…")
        self.library_tabs.addTab(self.library_tree, "Original")

        # Tab 2: Plugins (nodes from the external plugin folder, via the Engine)
        plugin_page = QWidget(self.library_tabs)
        plugin_layout = QVBoxLayout(plugin_page)
        plugin_layout.setContentsMargins(0, 4, 0, 0)
        plugin_layout.setSpacing(4)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(4, 0, 4, 0)
        self.btn_new_box = QToolButton(plugin_page)
        self.btn_new_box.setText("+ New box")
        self.btn_new_box.setToolTip("Create a plugin box from a template (Node Builder)")
        self.btn_new_box.clicked.connect(lambda: self.open_node_builder())
        self.btn_reload_plugins = QToolButton(plugin_page)
        self.btn_reload_plugins.setText("⟳ Reload")
        self.btn_reload_plugins.setToolTip("Read the plugin folder again (flow must be Off)")
        self.btn_reload_plugins.clicked.connect(lambda: self.reload_plugins())
        buttons.addWidget(self.btn_new_box)
        buttons.addWidget(self.btn_reload_plugins)
        buttons.addStretch(1)
        plugin_layout.addLayout(buttons)
        self.plugin_tree = NodeLibraryTree(
            plugin_page,
            empty_text="No plugins yet - click + New box",
        )
        self.plugin_tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.plugin_tree.customContextMenuRequested.connect(self._plugin_context_menu)
        plugin_layout.addWidget(self.plugin_tree, 1)
        self.library_tabs.addTab(plugin_page, "Plugins")

        for tree in (self.library_tree, self.plugin_tree):
            tree.node_activated.connect(self._add_node_at_view_center)

        dock.setWidget(self.library_tabs)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.library_dock = dock

    def _setup_statusbar(self) -> None:
        status_bar = QStatusBar(self)
        self.setStatusBar(status_bar)

        self.lbl_status = QLabel("Ready")
        status_bar.addWidget(self.lbl_status)

        self.lbl_engine_indicator = QLabel("Engine: Connecting...")
        self.lbl_engine_indicator.setStyleSheet("color: #FFA000; font-weight: bold;")
        status_bar.addPermanentWidget(self.lbl_engine_indicator)

    def _toggle_flow(self) -> None:
        """Single Start/Stop button: runs Start or Stop depending on the state."""
        if self._flow_running:
            self._stop_flow()
        else:
            self._start_flow()

    def _set_flow_running(self, running: bool) -> None:
        self._flow_running = running
        self.action_start.setChecked(running)
        # Shows the action the button performs next: "On" when off, "Off" when on
        self.action_start.setText(self.FLOW_OFF_TEXT if running else self.FLOW_ON_TEXT)
        self._update_start_button_style()

    def _update_start_button_style(self) -> None:
        btn = getattr(self, "btn_start", None)
        if btn is None:
            return
        if self._flow_running:
            btn.setStyleSheet(
                "QToolButton { background-color: #C62828; color: #FFFFFF; font-weight: bold; }"
            )
        else:
            btn.setStyleSheet(
                "QToolButton { background-color: #2E7D32; color: #FFFFFF; font-weight: bold; }"
            )

    def _start_flow(self) -> None:
        # Make sure the Engine has the current canvas before authorizing
        if not self.sync_flow_to_engine():
            self.lbl_status.setText(
                f"Start aborted: {self.lbl_status.text()}"
            )
            self._set_flow_running(False)
            return
        resp = self.client.start_flow()
        if resp.get("status") == "ok":
            self._set_flow_running(True)
            self.lbl_status.setText("Flow authorized - waiting for Trigger / AutoTrigger")
            self.lbl_engine_indicator.setText("Engine: Running")
            self.lbl_engine_indicator.setStyleSheet("color: #4CAF50; font-weight: bold;")
        else:
            self._set_flow_running(False)
            self.lbl_status.setText(f"Start error: {resp.get('error')}")

    def _stop_flow(self) -> None:
        resp = self.client.stop_flow()
        if resp.get("status") == "ok":
            self._set_flow_running(False)
            self.lbl_status.setText("Flow stopped")
            self.lbl_engine_indicator.setText("Engine: Stopped")
            self.lbl_engine_indicator.setStyleSheet("color: #B0BEC5; font-weight: bold;")
        else:
            # Engine did not confirm: keep showing "Off"
            self._set_flow_running(True)
            self.lbl_status.setText(f"Stop error: {resp.get('error')}")

    def _on_status_received(
        self,
        node_id: str,
        status: str,
        error: Optional[str],
        data: Optional[dict] = None,
    ) -> None:
        """Route ZMQ PUB status event to corresponding node on canvas."""
        if node_id == "__engine__":
            if status == "plugins_loaded":
                # Plugins are loaded in the background after the Engine starts
                self.refresh_library_from_engine()
            return
        self.scene.update_node_status(node_id, status, error, data)
        if error:
            self.lbl_status.setText(f"Node '{node_id}' Error: {error}")
        else:
            self.lbl_status.setText(f"Node '{node_id}': {status}")

    def _on_trigger_rejected(self, node_id: str, reason: str) -> None:
        """Show why a Play-button trigger was refused (e.g. flow not started)."""
        self.lbl_status.setText(f"Trigger '{node_id}' not executed: {reason}")

    def closeEvent(self, event) -> None:
        """Cleanup ZMQ client background threads on application close."""
        self.client.stop()
        super().closeEvent(event)


__all__ = ["MainWindow"]
