"""Node Builder dialog: design a plugin box (name, ports, settings dialog) and generate it.

Tabs
  1. Box       template, name, node type, folder, category, description, icon
  2. Ports     inputs / outputs: name used in code, label, what each one receives / sends
  3. Settings  the settings of the box; the right side shows the REAL settings dialog live
  4. Code      nodes.py (yours, editable here) + node_spec.py (generated, read-only);
               list of variables (settings s.<name>, outputs, msg) to insert

The dialog only edits a ``NodeDesign`` and calls ``AiTawan.nodebuilder`` (pure Python): the UI
never imports Engine or plugin code (AGENTS.md rule 2). The caller reloads the plugins afterwards.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from AiTawan.messages.schemas import NodeSpec, ParamSpec
from AiTawan.nodebuilder import (
    MAX_INPUTS,
    MAX_OUTPUTS,
    OUTPUT_CONTENTS,
    PARAM_TYPES,
    TEMPLATES,
    BuilderError,
    NodeDesign,
    PortDesign,
    check_user_code,
    create_plugin,
    render_nodes_module,
    render_spec_module,
    suggest_node_type,
    suggest_param_name,
    suggest_plugin_id,
    update_plugin,
    validate_design,
)
from AiTawan.nodebuilder.codegen import settings_variables
from AiTawan.nodebuilder.design import coerce_default, fit_ports, normalized
from AiTawan.ui.style import checkbox_qss


def _preview_dialog_class():
    """SettingsDialog that never closes itself (Esc / OK inside the preview do nothing)."""
    from AiTawan.ui.settings.settings_dialog import SettingsDialog

    class PreviewSettingsDialog(SettingsDialog):
        def done(self, result: int) -> None:  # noqa: D401 - Qt API
            return  # the base class would hide AND deleteLater() the embedded preview

        def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
            if event.key() == Qt.Key_Escape:
                event.ignore()  # Esc closes the Node Builder, not the preview
                return
            super().keyPressEvent(event)

    return PreviewSettingsDialog


class CodeEditor(QPlainTextEdit):
    """Plain-text Python editor: monospace, Tab = 4 spaces (no tab characters)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.setFont(mono)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setTabStopDistance(4 * self.fontMetrics().horizontalAdvance(" "))

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.key() == Qt.Key_Tab and not self.isReadOnly():
            self.insertPlainText("    ")
            return
        super().keyPressEvent(event)

    def go_to_line(self, line: int) -> None:
        block = self.document().findBlockByLineNumber(max(0, line - 1))
        cursor = QTextCursor(block)
        self.setTextCursor(cursor)
        self.centerCursor()
        self.setFocus()


def _float_or_none(text: str) -> Optional[float]:
    text = (text or "").strip()
    if not text:
        return None
    return float(text)


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return ""
    return str(int(value)) if float(value).is_integer() else str(value)


class NodeBuilderDialog(QDialog):
    """Create a new plugin box, or edit one made with the Node Builder (``folder`` given)."""

    def __init__(
        self,
        plugin_root: Path,
        existing_node_types: Optional[set[str]] = None,
        categories: Optional[list[str]] = None,
        folder: Optional[Path] = None,
        design: Optional[NodeDesign] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.plugin_root = Path(plugin_root)
        self.folder = Path(folder) if folder else None
        self.editing = self.folder is not None
        self.existing_node_types = set(existing_node_types or set())
        self.result_folder: Optional[Path] = None
        self.icon_source: Optional[str] = None
        self._loading = False
        self._auto_type = ""
        self._auto_id = ""
        # Settings added in this window: their key follows the label until the user types a key.
        # Keys of saved settings never change by themselves (the user's code uses s.<key>).
        self._auto_keys: dict[int, str] = {}  # id(ParamSpec) -> key it got automatically

        start = design or NodeDesign(template="image", category="Image Processing")
        if self.editing:
            self.existing_node_types.discard(start.node_type)
        self.params: list[ParamSpec] = [p.model_copy(deep=True) for p in start.params]
        self._current_param = -1
        self.in_ports: list[PortDesign] = start.fitted_inputs()
        self.out_ports: list[PortDesign] = start.fitted_outputs()
        self.result_node_type: str = ""
        self.export_requested = False  # "Save + export as built-in node" was clicked
        # Code tab: nodes.py text. New box: follows the template until the user types in it.
        self._code_edited = False
        self._code_loaded: Optional[str] = None  # editing: nodes.py as read from disk
        self._code_mtime_ns: Optional[int] = None
        self._code_read_error = ""

        self.setWindowTitle(f"Edit box: {start.name}" if self.editing else "New box (Node Builder)")
        self.setModal(True)
        self.resize(1060, 700)
        self.setStyleSheet(checkbox_qss())

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(250)
        self._preview_timer.timeout.connect(self._refresh_outputs)
        self._preview_dialog: Optional[QDialog] = None

        self._build_ui(categories or [])
        self._load_design(start)
        self._refresh_outputs()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_ui(self, categories: list[str]) -> None:
        root = QVBoxLayout(self)
        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_box_tab(categories), "1. Box")
        self.tabs.addTab(self._build_ports_tab(), "2. Ports")
        self.tabs.addTab(self._build_settings_tab(), "3. Settings (dialog)")
        self.tabs.addTab(self._build_code_tab(), "4. Code")
        root.addWidget(self.tabs, 1)

        self.lbl_errors = QLabel("")
        self.lbl_errors.setWordWrap(True)
        self.lbl_errors.setStyleSheet("color: #E53935;")
        root.addWidget(self.lbl_errors)

        where = QLabel(
            f"Saved in: {self.folder}" if self.editing
            else f"Created in: {self.plugin_root}\\<folder name>  (then loaded without restarting)"
        )
        where.setStyleSheet("color: #78909C;")
        root.addWidget(where)

        buttons = QHBoxLayout()
        self.btn_export = QPushButton(("Save" if self.editing else "Create") + " + export as built-in node…")
        self.btn_export.setToolTip("Developers: also copy the box into the source code as a built-in node "
                                   "(compiled into the program at the next build)")
        self.btn_export.clicked.connect(self._on_export)
        buttons.addWidget(self.btn_export)
        buttons.addStretch(1)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_ok = QPushButton("Save changes" if self.editing else "Create box")
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self._on_ok)
        buttons.addWidget(self.btn_cancel)
        buttons.addWidget(self.btn_ok)
        root.addLayout(buttons)

    def _build_box_tab(self, categories: list[str]) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)

        self.cmb_template = QComboBox()
        for kind, info in TEMPLATES.items():
            self.cmb_template.addItem(info.title, kind)
        self.cmb_template.currentIndexChanged.connect(self._on_template_changed)
        self.lbl_template = QLabel("")
        self.lbl_template.setWordWrap(True)
        self.lbl_template.setStyleSheet("color: #78909C;")
        if self.editing:
            self.cmb_template.setEnabled(False)
            self.cmb_template.setToolTip("The template only decides the first nodes.py; edit nodes.py directly.")
        form.addRow("Template", self.cmb_template)
        form.addRow("", self.lbl_template)

        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("Shown on the box, e.g. Edge Detect")
        self.ed_name.textChanged.connect(self._on_name_changed)
        form.addRow("Name", self.ed_name)

        self.ed_type = QLineEdit()
        self.ed_type.setPlaceholderText("English, e.g. EdgeDetectNode (saved flows refer to it)")
        self.ed_type.textChanged.connect(self._changed)
        self.ed_id = QLineEdit()
        self.ed_id.setPlaceholderText("lowercase, e.g. edge_detect")
        self.ed_id.textChanged.connect(self._changed)
        if self.editing:
            for ed in (self.ed_type, self.ed_id):
                ed.setReadOnly(True)
                ed.setToolTip("Cannot change: saved flows use it. Create a new box instead.")
        form.addRow("Node type", self.ed_type)
        form.addRow("Folder name", self.ed_id)

        self.cmb_category = QComboBox()
        self.cmb_category.setEditable(True)
        for cat in sorted(set(categories) | {"Image Processing", "Logic", "Plugins"}):
            self.cmb_category.addItem(cat)
        self.cmb_category.editTextChanged.connect(self._changed)
        form.addRow("Library group", self.cmb_category)

        self.ed_desc = QPlainTextEdit()
        self.ed_desc.setPlaceholderText("Tooltip in the library and header of the settings dialog")
        self.ed_desc.setFixedHeight(64)
        self.ed_desc.textChanged.connect(self._changed)
        form.addRow("Description", self.ed_desc)

        row = QHBoxLayout()
        self.ed_author = QLineEdit()
        self.ed_author.textChanged.connect(self._changed)
        self.ed_version = QLineEdit()
        self.ed_version.setFixedWidth(90)
        self.ed_version.textChanged.connect(self._changed)
        row.addWidget(self.ed_author, 1)
        row.addWidget(QLabel("Version"))
        row.addWidget(self.ed_version)
        form.addRow("Author", row)

        icon_row = QHBoxLayout()
        self.lbl_icon = QLabel("generated (initials)")
        btn_icon = QPushButton("Choose .svg / .png…")
        btn_icon.clicked.connect(self._choose_icon)
        btn_icon_default = QPushButton("Keep current" if self.editing else "Generated")
        btn_icon_default.clicked.connect(self._default_icon)
        icon_row.addWidget(self.lbl_icon, 1)
        icon_row.addWidget(btn_icon)
        icon_row.addWidget(btn_icon_default)
        form.addRow("Icon", icon_row)
        return page

    def _build_settings_tab(self) -> QWidget:
        page = QWidget()
        outer = QHBoxLayout(page)
        splitter = QSplitter(Qt.Horizontal, page)
        outer.addWidget(splitter)

        # Left: list + buttons
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(QLabel("Settings of the box (top to bottom as in the dialog)"))
        self.lst_params = QListWidget()
        self.lst_params.currentRowChanged.connect(self._select_param)
        lv.addWidget(self.lst_params, 1)
        brow = QHBoxLayout()
        self.btn_add = QPushButton("+ Add")
        self.btn_add.clicked.connect(self._add_param)
        self.btn_remove = QPushButton("Remove")
        self.btn_remove.clicked.connect(self._remove_param)
        self.btn_up = QPushButton("▲")
        self.btn_up.clicked.connect(lambda: self._move_param(-1))
        self.btn_down = QPushButton("▼")
        self.btn_down.clicked.connect(lambda: self._move_param(1))
        for b in (self.btn_add, self.btn_remove, self.btn_up, self.btn_down):
            brow.addWidget(b)
        lv.addLayout(brow)
        splitter.addWidget(left)

        # Middle: editor of the selected setting
        self.grp_param = QGroupBox("Selected setting")
        pf = QFormLayout(self.grp_param)
        self.ed_p_label = QLineEdit()
        self.ed_p_label.setPlaceholderText("Text in front of the field, e.g. Threshold")
        self.ed_p_label.textChanged.connect(self._on_param_label)
        self.ed_p_key = QLineEdit()
        self.ed_p_key.setPlaceholderText("used in code: settings[\"threshold\"]")
        self.ed_p_key.textChanged.connect(self._store_param)
        self.cmb_p_type = QComboBox()
        for ptype, title in PARAM_TYPES.items():
            self.cmb_p_type.addItem(f"{title}  ({ptype})", ptype)
        self.cmb_p_type.currentIndexChanged.connect(self._on_param_type)
        self.ed_p_default = QLineEdit()
        self.ed_p_default.textChanged.connect(self._store_param)
        self.chk_p_default = QCheckBox("On")
        self.chk_p_default.toggled.connect(self._store_param)
        self.cmb_p_default = QComboBox()
        self.cmb_p_default.currentIndexChanged.connect(self._store_param)
        drow = QHBoxLayout()
        for w in (self.ed_p_default, self.chk_p_default, self.cmb_p_default):
            drow.addWidget(w)
        self.ed_p_min = QLineEdit()
        self.ed_p_max = QLineEdit()
        self.ed_p_step = QLineEdit()
        for w in (self.ed_p_min, self.ed_p_max, self.ed_p_step):
            w.setPlaceholderText("(none)")
            w.textChanged.connect(self._store_param)
        nrow = QHBoxLayout()
        for title, w in (("min", self.ed_p_min), ("max", self.ed_p_max), ("step", self.ed_p_step)):
            nrow.addWidget(QLabel(title))
            nrow.addWidget(w)
        self.ed_p_options = QPlainTextEdit()
        self.ed_p_options.setPlaceholderText("One choice per line")
        self.ed_p_options.setFixedHeight(80)
        self.ed_p_options.textChanged.connect(self._store_param)
        self.ed_p_filter = QLineEdit()
        self.ed_p_filter.setPlaceholderText("e.g. Images (*.png *.jpg)")
        self.ed_p_filter.textChanged.connect(self._store_param)
        self.ed_p_desc = QLineEdit()
        self.ed_p_desc.setPlaceholderText("Tooltip of the field")
        self.ed_p_desc.textChanged.connect(self._store_param)
        pf.addRow("Label", self.ed_p_label)
        pf.addRow("Key", self.ed_p_key)
        pf.addRow("Type", self.cmb_p_type)
        pf.addRow("Default", drow)
        self.row_numbers = QWidget()
        self.row_numbers.setLayout(nrow)
        pf.addRow("Range", self.row_numbers)
        pf.addRow("Choices", self.ed_p_options)
        pf.addRow("File filter", self.ed_p_filter)
        pf.addRow("Help text", self.ed_p_desc)
        self._param_form = pf
        splitter.addWidget(self.grp_param)

        # Right: live preview of the real settings dialog
        self.grp_preview = QGroupBox("Preview: the settings dialog of the box")
        self.preview_layout = QVBoxLayout(self.grp_preview)
        splitter.addWidget(self.grp_preview)
        splitter.setSizes([240, 380, 400])
        return page

    def _build_ports_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        intro = QLabel("Name each input / output and write what it receives / sends. The label and the text "
                       "are shown when the mouse is over the port on the canvas; the name is used in the code: "
                       "return pack_outputs(original=..., result=msg).")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #78909C;")
        lay.addWidget(intro)

        row = QHBoxLayout()
        row.addWidget(QLabel("Inputs"))
        self.sp_inputs = QSpinBox()
        self.sp_inputs.setRange(0, MAX_INPUTS)
        self.sp_inputs.valueChanged.connect(self._on_port_count)
        row.addWidget(self.sp_inputs)
        row.addStretch(1)
        lay.addLayout(row)
        self.tbl_in = self._make_port_table(["Name in code", "Label", "What it receives"])
        lay.addWidget(self.tbl_in, 1)

        row = QHBoxLayout()
        row.addWidget(QLabel("Outputs"))
        self.sp_outputs = QSpinBox()
        self.sp_outputs.setRange(0, MAX_OUTPUTS)
        self.sp_outputs.valueChanged.connect(self._on_port_count)
        row.addWidget(self.sp_outputs)
        row.addStretch(1)
        lay.addLayout(row)
        self.tbl_out = self._make_port_table(["Name in code", "Label", "What it sends", "Sends"])
        lay.addWidget(self.tbl_out, 2)
        return page

    def _make_port_table(self, headers: list[str]) -> QTableWidget:
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().setVisible(True)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(len(headers) == 3)
        if len(headers) == 4:
            header.setSectionResizeMode(2, QHeaderView.Stretch)
        table.setColumnWidth(0, 140)
        table.setColumnWidth(1, 160)
        table.itemChanged.connect(self._on_port_edited)
        return table

    def _fill_port_tables(self) -> None:
        router = self.cmb_template.currentData() == "router"
        was_loading, self._loading = self._loading, True
        try:
            for table, ports, is_out in ((self.tbl_in, self.in_ports, False), (self.tbl_out, self.out_ports, True)):
                self._fill_port_table(table, ports, is_out, router)
        finally:
            self._loading = was_loading

    def _fill_port_table(self, table: QTableWidget, ports: list, is_out: bool, router: bool) -> None:
        table.blockSignals(True)
        try:
            table.setRowCount(len(ports))
            table.setVerticalHeaderLabels([f"{'Output' if is_out else 'Input'} {i + 1}"
                                           for i in range(len(ports))])
            for row, port in enumerate(ports):
                for col, value in enumerate((port.key, port.label, port.description)):
                    table.setItem(row, col, QTableWidgetItem(value))
                if is_out:
                    combo = QComboBox()
                    for content, text in OUTPUT_CONTENTS.items():
                        combo.addItem(text, content)
                    combo.setCurrentIndex(max(0, combo.findData(port.content)))
                    combo.setEnabled(not router)
                    if router:
                        combo.setToolTip("Routing: the message goes to ONE output (choose_output in the code)")
                    combo.currentIndexChanged.connect(
                        lambda _i, r=row, c=combo: self._on_port_content(r, c.currentData()))
                    table.setCellWidget(row, 3, combo)
        finally:
            table.blockSignals(False)

    def _on_port_count(self, *_args: Any) -> None:
        if self._loading:
            return
        template = self.cmb_template.currentData()
        self.in_ports = fit_ports(template, self.in_ports, self.sp_inputs.value(), inputs=True)
        self.out_ports = fit_ports(template, self.out_ports, self.sp_outputs.value())
        self._fill_port_tables()
        self._changed()

    def _on_port_edited(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        table = item.tableWidget()
        ports = self.in_ports if table is self.tbl_in else self.out_ports
        row, col = item.row(), item.column()
        if not 0 <= row < len(ports):
            return
        field = ("key", "label", "description")[col] if col < 3 else None
        if field:
            setattr(ports[row], field, item.text().strip())
            self._changed()

    def _on_port_content(self, row: int, content: str) -> None:
        if not self._loading and 0 <= row < len(self.out_ports):
            self.out_ports[row].content = content
            self._changed()

    def _build_code_tab(self) -> QWidget:
        page = QWidget()
        self._code_page = page
        outer = QHBoxLayout(page)
        splitter = QSplitter(Qt.Horizontal, page)
        outer.addWidget(splitter)

        left = QWidget()
        lay = QVBoxLayout(left)
        self.code_tabs = QTabWidget()
        self.txt_code = CodeEditor()  # nodes.py - the user's code
        self.txt_code.textChanged.connect(self._on_code_typed)
        self.txt_spec = CodeEditor()  # node_spec.py - generated, read-only
        self.txt_spec.setReadOnly(True)
        self.code_tabs.addTab(self.txt_code, "nodes.py (your code)")
        self.code_tabs.addTab(self.txt_spec, "node_spec.py (generated, read-only)")
        lay.addWidget(self.code_tabs, 1)
        row = QHBoxLayout()
        self.btn_check = QPushButton("Check code")
        self.btn_check.clicked.connect(self._check_code)
        self.btn_reset_code = QPushButton("Reload file" if self.editing else "Reset to template")
        self.btn_reset_code.clicked.connect(self._reset_code)
        self.lbl_code = QLabel("")
        self.lbl_code.setWordWrap(True)
        row.addWidget(self.btn_check)
        row.addWidget(self.btn_reset_code)
        row.addWidget(self.lbl_code, 1)
        lay.addLayout(row)
        splitter.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.addWidget(QLabel("Variables (double-click to insert)"))
        self.lst_vars = QListWidget()
        self.lst_vars.itemDoubleClicked.connect(self._insert_variable)
        rv.addWidget(self.lst_vars, 1)
        hint = QLabel("Settings: s = self.settings() then s.<name>. Outputs: return pack_outputs(<name>=msg). "
                      "Changes to name / ports / settings are applied to node_spec.py when you save; "
                      "nodes.py is written only from this editor.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #78909C;")
        rv.addWidget(hint)
        splitter.addWidget(right)
        splitter.setSizes([700, 320])
        return page

    # ------------------------------------------------------------------
    # Design <-> widgets
    # ------------------------------------------------------------------

    def _load_design(self, d: NodeDesign) -> None:
        self._loading = True
        idx = self.cmb_template.findData(d.template)
        self.cmb_template.setCurrentIndex(max(0, idx))
        self.ed_name.setText(d.name)
        self.ed_type.setText(d.node_type)
        self.ed_id.setText(d.plugin_id)
        self._auto_type, self._auto_id = d.node_type, d.plugin_id
        self.cmb_category.setEditText(d.category)
        self.ed_desc.setPlainText(d.description)
        self.ed_author.setText(d.author)
        self.ed_version.setText(d.version)
        self._apply_template_limits()  # minimum outputs first, then the values
        self.sp_inputs.setValue(d.inputs)
        self.sp_outputs.setValue(d.outputs)
        self.out_ports = fit_ports(d.template, self.out_ports, self.sp_outputs.value())
        self._fill_port_tables()
        if d.icon:
            self.lbl_icon.setText(d.icon)
        self._apply_template_limits()
        self.lst_params.clear()
        for p in self.params:
            self.lst_params.addItem(QListWidgetItem(self._param_title(p)))
        self._load_code_from_file()
        self._loading = False
        self.lst_params.setCurrentRow(0 if self.params else -1)
        self._select_param(self.lst_params.currentRow())

    def _load_code_from_file(self) -> None:
        """Editing: nodes.py as it is on disk (and its time, to detect edits in other programs)."""
        if not self.editing:
            return
        path = self.folder / "nodes.py"
        try:
            self._code_loaded = path.read_text(encoding="utf-8")
            self._code_mtime_ns = path.stat().st_mtime_ns
        except OSError as exc:
            self._code_loaded, self._code_mtime_ns = None, None
            self._code_read_error = f"Cannot read nodes.py: {exc} (it will be created from the template)"
        was = self._loading
        self._loading = True
        self.txt_code.setPlainText(self._code_loaded or "")
        self._loading = was
        self._code_edited = False

    def design(self) -> NodeDesign:
        return NodeDesign(
            template=self.cmb_template.currentData(),
            name=self.ed_name.text(),
            node_type=self.ed_type.text().strip(),
            plugin_id=self.ed_id.text().strip(),
            category=self.cmb_category.currentText(),
            description=self.ed_desc.toPlainText(),
            author=self.ed_author.text(),
            version=self.ed_version.text().strip(),
            inputs=self.sp_inputs.value(),
            outputs=self.sp_outputs.value(),
            params=[p.model_copy(deep=True) for p in self.params],
            input_ports=[p.model_copy(deep=True) for p in self.in_ports],
            output_ports=[p.model_copy(deep=True) for p in self.out_ports],
        )

    def errors(self) -> list[str]:
        existing_ids = set()
        if not self.editing and self.plugin_root.is_dir():
            existing_ids = {p.name for p in self.plugin_root.iterdir() if p.is_dir()}
        return validate_design(self.design(), existing_node_types=self.existing_node_types,
                               existing_plugin_ids=existing_ids)

    # ------------------------------------------------------------------
    # Box tab events
    # ------------------------------------------------------------------

    def _apply_template_limits(self) -> None:
        info = TEMPLATES[self.cmb_template.currentData()]
        self.lbl_template.setText(info.summary)
        self.sp_outputs.setMinimum(info.min_outputs)

    def _on_template_changed(self) -> None:
        if self._loading:
            return
        info = TEMPLATES[self.cmb_template.currentData()]
        self._apply_template_limits()
        # New box: start from the ports of the chosen template
        self.in_ports, self.out_ports = [], []
        self._loading = True
        self.sp_inputs.setValue(info.inputs)
        self.sp_outputs.setValue(max(info.outputs, info.min_outputs))
        self._loading = False
        self._on_port_count()
        self._changed()

    def _on_name_changed(self, text: str) -> None:
        if self._loading:
            return
        if not self.editing:
            # Follow the name until the user typed their own node type / folder name
            if self.ed_type.text() == self._auto_type:
                self._auto_type = suggest_node_type(text)
                self.ed_type.setText(self._auto_type)
            if self.ed_id.text() == self._auto_id:
                self._auto_id = suggest_plugin_id(text)
                self.ed_id.setText(self._auto_id)
        self._changed()

    def _choose_icon(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Icon of the box", "", "Icons (*.svg *.png)")
        if path:
            self.icon_source = path
            self.lbl_icon.setText(path)

    def _default_icon(self) -> None:
        self.icon_source = None
        self.lbl_icon.setText("(unchanged)" if self.editing else "generated (initials)")

    # ------------------------------------------------------------------
    # Settings tab events
    # ------------------------------------------------------------------

    @staticmethod
    def _param_title(p: ParamSpec) -> str:
        return f"{p.label or p.name}   [{p.type}]"

    def _add_param(self) -> None:
        taken = {p.name for p in self.params}
        name = suggest_param_name("setting", taken)
        self.params.append(ParamSpec(name=name, type="float", default=0.0, label=f"Setting {len(self.params) + 1}"))
        self._auto_keys[id(self.params[-1])] = name
        self.lst_params.addItem(QListWidgetItem(self._param_title(self.params[-1])))
        self.lst_params.setCurrentRow(len(self.params) - 1)
        self._changed()

    def _remove_param(self) -> None:
        row = self.lst_params.currentRow()
        if 0 <= row < len(self.params):
            self.params.pop(row)
            self._current_param = -1
            # Qt moves the current row while the item is removed (with the OLD numbering):
            # block that signal and select the right row ourselves.
            self.lst_params.blockSignals(True)
            try:
                self.lst_params.takeItem(row)
                self.lst_params.setCurrentRow(min(row, len(self.params) - 1))
            finally:
                self.lst_params.blockSignals(False)
            self._select_param(self.lst_params.currentRow())
            self._changed()

    def _move_param(self, step: int) -> None:
        row = self.lst_params.currentRow()
        new = row + step
        if 0 <= row < len(self.params) and 0 <= new < len(self.params):
            self.params[row], self.params[new] = self.params[new], self.params[row]
            for i in (row, new):
                self.lst_params.item(i).setText(self._param_title(self.params[i]))
            self._current_param = new
            self.lst_params.setCurrentRow(new)
            self._changed()

    def _select_param(self, row: int) -> None:
        self._current_param = row
        has = 0 <= row < len(self.params)
        self.grp_param.setEnabled(has)
        self.btn_remove.setEnabled(has)
        self.btn_up.setEnabled(has and row > 0)
        self.btn_down.setEnabled(has and row < len(self.params) - 1)
        if not has:
            return
        p = self.params[row]
        self._loading = True
        self.ed_p_label.setText(p.label or "")
        self.ed_p_key.setText(p.name)
        self.cmb_p_type.setCurrentIndex(max(0, self.cmb_p_type.findData(p.type)))
        self.ed_p_min.setText(_fmt(p.min_value))
        self.ed_p_max.setText(_fmt(p.max_value))
        self.ed_p_step.setText(_fmt(p.step))
        self.ed_p_options.setPlainText("\n".join(str(o) for o in (p.options or [])))
        self.ed_p_filter.setText(str(getattr(p, "file_filter", "") or ""))
        self.ed_p_desc.setText(p.description or "")
        self._fill_default_widgets(p)
        self._loading = False
        self._show_type_fields(p.type)

    def _fill_default_widgets(self, p: ParamSpec) -> None:
        if p.type == "bool":
            try:
                self.chk_p_default.setChecked(bool(coerce_default(p)))
            except ValueError:
                self.chk_p_default.setChecked(False)
        elif p.type == "select":
            self.cmb_p_default.clear()
            self.cmb_p_default.addItems([str(o) for o in (p.options or [])])
            i = self.cmb_p_default.findText(str(p.default))
            self.cmb_p_default.setCurrentIndex(max(0, i))
        else:
            self.ed_p_default.setText("" if p.default is None else str(p.default))

    def _show_type_fields(self, ptype: str) -> None:
        self.ed_p_default.setVisible(ptype not in ("bool", "select"))
        self.chk_p_default.setVisible(ptype == "bool")
        self.cmb_p_default.setVisible(ptype == "select")
        for widget, visible in (
            (self.row_numbers, ptype in ("int", "float")),
            (self.ed_p_options, ptype == "select"),
            (self.ed_p_filter, ptype == "file"),
        ):
            widget.setVisible(visible)
            label = self._param_form.labelForField(widget)
            if label is not None:
                label.setVisible(visible)

    def _on_param_label(self, text: str) -> None:
        if self._loading:
            return
        row = self._current_param
        if 0 <= row < len(self.params):
            # The key follows the label only for a setting added in this window, and only
            # until the user typed their own key
            p = self.params[row]
            auto = self._auto_keys.get(id(p))
            if auto is not None and self.ed_p_key.text() == auto:
                taken = {q.name for i, q in enumerate(self.params) if i != row}
                new_key = suggest_param_name(text, taken)
                self._auto_keys[id(p)] = new_key
                self._loading = True
                self.ed_p_key.setText(new_key)
                self._loading = False
        self._store_param()

    def _on_param_type(self) -> None:
        if self._loading:
            return
        row = self._current_param
        if not 0 <= row < len(self.params):
            return
        ptype = self.cmb_p_type.currentData()
        p = self.params[row]
        p.type = ptype
        p.widget = "code_editor" if ptype == "code" else None
        if ptype != "select":
            p.options = None  # the settings dialog shows a dropdown whenever options exist
        p.default = {"int": 0, "float": 0.0, "bool": False, "select": ""}.get(ptype, "")
        if ptype == "select" and not p.options:
            p.options = ["Option 1", "Option 2"]
            p.default = "Option 1"
        self._loading = True
        self.ed_p_options.setPlainText("\n".join(p.options or []))
        self._fill_default_widgets(p)
        self._loading = False
        self._show_type_fields(ptype)
        self._store_param()

    def _store_param(self) -> None:
        if self._loading:
            return
        row = self._current_param
        if not 0 <= row < len(self.params):
            return
        p = self.params[row]
        p.label = self.ed_p_label.text().strip() or None
        p.name = self.ed_p_key.text().strip()
        p.description = self.ed_p_desc.text().strip() or None
        ptype = p.type
        if ptype == "select":
            options = [o.strip() for o in self.ed_p_options.toPlainText().splitlines() if o.strip()]
            p.options = options
            current = self.cmb_p_default.currentText()
            if [self.cmb_p_default.itemText(i) for i in range(self.cmb_p_default.count())] != options:
                self._loading = True
                self.cmb_p_default.clear()
                self.cmb_p_default.addItems(options)
                i = self.cmb_p_default.findText(current)
                self.cmb_p_default.setCurrentIndex(max(0, i))
                self._loading = False
            p.default = self.cmb_p_default.currentText() or (options[0] if options else "")
        elif ptype == "bool":
            p.default = self.chk_p_default.isChecked()
        else:
            p.default = self.ed_p_default.text()
        if ptype in ("int", "float"):
            try:
                p.min_value = _float_or_none(self.ed_p_min.text())
                p.max_value = _float_or_none(self.ed_p_max.text())
                p.step = _float_or_none(self.ed_p_step.text())
            except ValueError:
                pass  # the range shows the error through validate_design (default outside range)
        if ptype == "file":
            setattr(p, "file_filter", self.ed_p_filter.text().strip())
        item = self.lst_params.item(row)
        if item is not None:
            item.setText(self._param_title(p))
        self._changed()

    # ------------------------------------------------------------------
    # Validation, preview, code
    # ------------------------------------------------------------------

    def _changed(self, *_args: Any) -> None:
        if self._loading:
            return
        self._preview_timer.start()

    def _preview_spec(self) -> NodeSpec:
        d = self.design()
        params = []
        for p in d.params:
            q = p.model_copy(deep=True)
            try:
                q.default = coerce_default(q)
            except (TypeError, ValueError):
                q.default = None
            q.value = q.default
            params.append(q)
        return NodeSpec(node_type=d.node_type or "PreviewNode", name=d.name or "(no name)",
                        category=d.category or "Plugins", description=d.description,
                        inputs=d.inputs, outputs=d.outputs, params=params)

    def _refresh_outputs(self) -> None:
        errors = self.errors()
        self.lbl_errors.setText("\n".join(f"• {e}" for e in errors[:6])
                                + (f"\n… {len(errors) - 6} more" if len(errors) > 6 else ""))
        self.btn_ok.setEnabled(not errors)

        # Live preview: the same SettingsDialog the box will open on the canvas
        old, self._preview_dialog = self._preview_dialog, None
        if old is not None:
            try:
                self.preview_layout.removeWidget(old)
                old.deleteLater()
            except RuntimeError:  # already deleted by Qt
                pass
        try:
            dlg = _preview_dialog_class()(node_id="preview", spec=self._preview_spec(), client=None,
                                          parent=self.grp_preview)
            dlg.setWindowFlags(Qt.Widget)
            for b in (dlg.btn_apply, dlg.btn_ok, dlg.btn_cancel):
                b.setEnabled(False)
            self.preview_layout.addWidget(dlg)
            dlg.show()
            self._preview_dialog = dlg
        except Exception as exc:  # never let the preview break the builder
            label = QLabel(f"Preview not available: {exc}")
            label.setWordWrap(True)
            self.preview_layout.addWidget(label)
            self._preview_dialog = label  # type: ignore[assignment]

        # Code tab: generated node_spec.py always follows the design; nodes.py follows the
        # template only for a new box the user has not typed in yet.
        nd = normalized(self.design()) if not errors else None
        self.txt_spec.setPlainText(
            render_spec_module(nd) if nd is not None
            else "# Fix the problems shown below the tabs to see the generated file.\n"
        )
        if not self.editing and not self._code_edited and nd is not None:
            self._set_code(render_nodes_module(nd))
        self._fill_variables(nd)
        self._update_code_label()

    # ------------------------------------------------------------------
    # Code tab
    # ------------------------------------------------------------------

    def _set_code(self, text: str) -> None:
        if self.txt_code.toPlainText() == text:
            return
        was, self._loading = self._loading, True
        self.txt_code.setPlainText(text)
        self._loading = was

    def _on_code_typed(self) -> None:
        if self._loading:
            return
        self._code_edited = (self.txt_code.toPlainText() != self._code_loaded) if self.editing else True
        self._update_code_label()

    def _update_code_label(self) -> None:
        if self._code_read_error and not self._code_edited:
            self.lbl_code.setStyleSheet("color: #E53935;")
            self.lbl_code.setText(self._code_read_error)
            return
        if self.editing:
            text = ("nodes.py changed here - it is saved with Save changes (old file kept as nodes.py.bak)"
                    if self._code_edited else "nodes.py as on disk - edit it here or in your editor")
        else:
            text = ("Your code - the template no longer follows the other tabs (Reset to template)"
                    if self._code_edited else "Template - follows the other tabs until you type in it")
        self.lbl_code.setStyleSheet("color: #FB8C00;" if self._code_edited else "color: #78909C;")
        self.lbl_code.setText(text)

    def code_to_save(self) -> Optional[str]:
        """nodes.py text to write, or None = keep the file (edit) / use the template (new box)."""
        if not self._code_edited:
            return None
        return self.txt_code.toPlainText()

    def _check_code(self) -> bool:
        problem = check_user_code(self.txt_code.toPlainText())
        if problem is None:
            self.lbl_code.setStyleSheet("color: #43A047;")
            self.lbl_code.setText("Code OK (no syntax errors)")
            return True
        self.lbl_code.setStyleSheet("color: #E53935;")
        self.lbl_code.setText(problem)
        match = re.search(r"line (\d+)", problem)
        self.tabs.setCurrentWidget(self._code_page)
        self.code_tabs.setCurrentWidget(self.txt_code)
        if match:
            self.txt_code.go_to_line(int(match.group(1)))
        return False

    def _reset_code(self) -> None:
        if self._code_edited and QMessageBox.question(
            self, "Code", "Discard the changes typed in nodes.py?"
        ) != QMessageBox.Yes:
            return
        if self.editing:
            self._load_code_from_file()
        else:
            self._code_edited = False
            if self.errors():
                self._set_code("# The template appears here when the problems below the tabs are fixed.\n")
            else:
                self._set_code(render_nodes_module(normalized(self.design())))
        self._update_code_label()

    def reject(self) -> None:  # noqa: D401 - Qt API (Cancel / Esc / window close)
        if self._code_edited and QMessageBox.question(
            self, "Node Builder", "Close without saving? The code typed in nodes.py will be lost."
        ) != QMessageBox.Yes:
            return
        super().reject()

    def _fill_variables(self, nd: Optional[NodeDesign]) -> None:
        """Things the user can insert into nodes.py: settings, outputs, message fields, helpers."""
        design = nd or self.design()
        rows: list[tuple[str, str]] = [("s = self.settings()", "all settings as variables (s.<name>)")]
        rows += settings_variables(design) if nd is not None else [
            (f"s.{p.name}", p.label or p.name) for p in self.params if p.name]
        outs = [p for p in self.out_ports if p.key]
        if outs:
            all_args = ", ".join(f"{p.key}=msg" for p in outs)
            rows.append((f"return pack_outputs({all_args})", "send on every output"))
            for i, p in enumerate(outs, start=1):
                rows.append((f"return pack_outputs({p.key}=msg)",
                             f"output {i} only - {p.label}" + (f": {p.description}" if p.description else "")))
        rows += [
            ("msg.payload", "data dict of the message (results of earlier boxes)"),
            ("msg.img", "name of the image in shared memory"),
            ("frame = images.read(msg.img)", "the image as numpy array (BGR)"),
            ("msg.img = images.write(result, owner=self)", "send a new image"),
            ("original = msg.model_copy(deep=True)", "keep the message as it arrived"),
            ('raise NodeUserError("reason")', "show a red error on the box"),
            ('self.logger.info("text")', "write to the log file"),
            ("result = await self.run_blocking(func, frame, s)", "slow work in a worker thread"),
        ]
        self.lst_vars.clear()
        for code, text in rows:
            item = QListWidgetItem(f"{code}    — {text}")
            item.setData(Qt.UserRole, code)
            item.setToolTip(text)
            self.lst_vars.addItem(item)

    def _insert_variable(self, item: QListWidgetItem) -> None:
        code = item.data(Qt.UserRole)
        if not code:
            return
        self.code_tabs.setCurrentWidget(self.txt_code)
        self.txt_code.insertPlainText(code)
        self.txt_code.setFocus()

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def _on_export(self) -> None:
        from AiTawan.nodebuilder import builtin_export_problem

        problem = builtin_export_problem()
        if problem:
            QMessageBox.information(self, "Export as built-in node", problem)
            return
        self.export_requested = True
        self._on_ok()
        if self.result_folder is None:  # not saved (errors): no export either
            self.export_requested = False

    def _on_ok(self) -> None:
        errors = self.errors()
        if errors:
            self.lbl_errors.setText("\n".join(f"• {e}" for e in errors))
            return
        code = self.code_to_save()
        if code is not None and not self._check_code():
            return
        try:
            if self.editing:
                self.result_folder = update_plugin(
                    self.folder, self.design(), icon_source=self.icon_source,
                    nodes_text=code, nodes_mtime_ns=self._code_mtime_ns if code is not None else None,
                )
            else:
                self.result_folder = create_plugin(
                    self.design(), self.plugin_root, icon_source=self.icon_source,
                    existing_node_types=self.existing_node_types, nodes_text=code,
                )
        except (BuilderError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "Node Builder", str(exc))
            return
        self.result_node_type = self.design().node_type
        self.accept()


__all__ = ["NodeBuilderDialog"]
