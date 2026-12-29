"""Schema-driven non-modal settings dialog.

Generated dynamically from NodeSpec and ParamSpec.
Follows docs/node-settings-ui.md:
- Non-modal: Allows continuous canvas interaction while open.
- Auto-generates form widgets (SpinBox, DoubleSpinBox, LineEdit, CheckBox, ComboBox, FileBrowser, CodeEditor).
- Sends UpdateParams command over ZMQ to Engine on Apply/OK.
"""

from typing import Any, Callable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from AiTawan.ui.style import checkbox_qss, on_off_checkbox
from AiTawan.messages.schemas import NodeSpec, ParamSpec
from AiTawan.ui.zmq_client import ZmqClient


class SettingsDialog(QDialog):
    """Non-modal settings dialog dynamically generated from a node's NodeSpec."""

    # Registry tracking open dialogs per node_id: {node_id: dialog_instance}
    _open_dialogs: dict[str, "SettingsDialog"] = {}

    params_applied = Signal(str, dict)  # (node_id, updated_params)

    @classmethod
    def open_for_node(
        cls,
        node_id: str,
        spec: NodeSpec,
        client: Optional[ZmqClient] = None,
        on_applied: Optional[Callable[[dict[str, Any]], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> "SettingsDialog":
        """Open or bring existing settings dialog for a given node to the front.

        A registered dialog that is no longer visible (e.g. hidden by OK/Esc on
        an older build) is discarded and a fresh one - showing the node's
        CURRENT values - is created, so settings can always be edited again.
        """
        existing = cls._open_dialogs.get(node_id)
        if existing is not None:
            if existing.isVisible():
                existing.raise_()
                existing.activateWindow()
                return existing
            cls._open_dialogs.pop(node_id, None)
            existing.deleteLater()

        dialog = cls(
            node_id=node_id,
            spec=spec,
            client=client,
            on_applied=on_applied,
            parent=parent,
        )
        cls._open_dialogs[node_id] = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def __init__(
        self,
        node_id: str,
        spec: NodeSpec,
        client: Optional[ZmqClient] = None,
        on_applied: Optional[Callable[[dict[str, Any]], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.node_id = str(node_id)
        self.spec = spec
        self.client = client
        self.on_applied = on_applied

        self._field_widgets: dict[str, QWidget] = {}

        self.setWindowTitle(f"Settings: {self.spec.name} ({self.node_id})")
        self.setModal(False)
        self.resize(460, 480)

        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setStyleSheet(checkbox_qss())
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        # Header with node type and description
        header_label = QLabel(f"<b>{self.spec.name}</b> [{self.spec.category}]")
        header_label.setStyleSheet("font-size: 14px; color: #2196F3;")
        main_layout.addWidget(header_label)

        if self.spec.description:
            desc_label = QLabel(self.spec.description)
            desc_label.setWordWrap(True)
            desc_label.setStyleSheet("color: #666; font-size: 11px;")
            main_layout.addWidget(desc_label)

        # Scrollable form area
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        form_layout = QFormLayout(scroll_content)
        form_layout.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form_layout.setContentsMargins(6, 6, 6, 6)
        form_layout.setSpacing(8)

        # Generate widgets dynamically from NodeSpec.params
        for param in self.spec.params:
            widget = self._create_param_widget(param)
            self._field_widgets[param.name] = widget

            label_text = param.label or param.name
            form_layout.addRow(QLabel(label_text), widget)

        scroll.setWidget(scroll_content)
        main_layout.addWidget(scroll, 1)

        # Inline validation message (e.g. Python SyntaxError with line number)
        self.lbl_error = QLabel("")
        self.lbl_error.setWordWrap(True)
        self.lbl_error.setStyleSheet("color: #F44336; font-weight: bold;")
        self.lbl_error.setVisible(False)
        main_layout.addWidget(self.lbl_error)

        # Dialog Buttons: Apply, OK, Cancel
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self.btn_apply = QPushButton("Apply")
        self.btn_apply.clicked.connect(self.apply_changes)
        btn_layout.addWidget(self.btn_apply)

        self.btn_ok = QPushButton("OK")
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self._on_ok_clicked)
        btn_layout.addWidget(self.btn_ok)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.close)
        btn_layout.addWidget(self.btn_cancel)

        main_layout.addLayout(btn_layout)

    def _create_param_widget(self, param: ParamSpec) -> QWidget:
        """Dynamically instantiate the appropriate Qt widget based on ParamSpec."""
        ptype = (param.type or "str").lower()
        widget_override = (param.widget or "").lower()
        val = param.value if param.value is not None else param.default

        # 1. Integer SpinBox
        if ptype == "int" or widget_override == "spinbox":
            spin = QSpinBox()
            min_v = int(param.min_value) if param.min_value is not None else -999999
            max_v = int(param.max_value) if param.max_value is not None else 999999
            step_v = int(param.step) if param.step is not None else 1
            spin.setRange(min_v, max_v)
            spin.setSingleStep(step_v)
            try:
                spin.setValue(int(val) if val is not None else 0)
            except (ValueError, TypeError):
                spin.setValue(0)
            return spin

        # 2. Float DoubleSpinBox
        elif ptype == "float" or widget_override == "doublespinbox":
            dspin = QDoubleSpinBox()
            min_v = float(param.min_value) if param.min_value is not None else -999999.0
            max_v = float(param.max_value) if param.max_value is not None else 999999.0
            step_v = float(param.step) if param.step is not None else 0.1
            dspin.setRange(min_v, max_v)
            dspin.setSingleStep(step_v)
            dspin.setDecimals(4)
            try:
                dspin.setValue(float(val) if val is not None else 0.0)
            except (ValueError, TypeError):
                dspin.setValue(0.0)
            return dspin

        # 3. Boolean CheckBox
        elif ptype == "bool" or widget_override == "checkbox":
            cb = QCheckBox()
            cb.setChecked(bool(val) if val is not None else False)
            cb.setCursor(Qt.PointingHandCursor)
            on_off_checkbox(cb)
            return cb

        # 4. Select / ComboBox
        elif ptype == "select" or param.options or widget_override == "combobox":
            combo = QComboBox()
            options = self.select_options(param, val)
            if options:
                combo.addItems(options)
            if val is not None:
                combo.setCurrentText(str(val))
            if str(getattr(param, "options_from", "") or "").startswith("connections:"):
                combo.setToolTip("Connections of this PC - create / edit them in menu "
                                 "Tools > Database Connections…")
            return combo

        # 5a. Multi-line text (e.g. SQL) - monospace, NOT checked as Python (SDK 1.2)
        elif ptype == "text" or widget_override == "text_editor":
            text_edit = QPlainTextEdit()
            font = QFont("Consolas", 10)
            font.setStyleHint(QFont.Monospace)
            text_edit.setFont(font)
            text_edit.setPlainText(str(val) if val is not None else "")
            text_edit.setMinimumHeight(110)
            return text_edit

        # 5. Code Editor (Monospace QPlainTextEdit)
        elif ptype == "code" or widget_override == "code_editor":
            code_edit = QPlainTextEdit()
            font = QFont("Consolas", 10)
            font.setStyleHint(QFont.Monospace)
            code_edit.setFont(font)
            code_edit.setPlainText(str(val) if val is not None else "")
            code_edit.setMinimumHeight(150)
            return code_edit

        # 6a. Folder Browser
        elif ptype == "folder" or widget_override == "folderbrowser":
            folder_widget = QWidget()
            h_layout = QHBoxLayout(folder_widget)
            h_layout.setContentsMargins(0, 0, 0, 0)
            line = QLineEdit(str(val) if val is not None else "")
            btn = QPushButton("Browse...")

            def _browse_folder():
                folder = QFileDialog.getExistingDirectory(
                    self, f"Select {param.label or param.name}", line.text().strip()
                )
                if folder:
                    line.setText(folder)

            btn.clicked.connect(_browse_folder)
            h_layout.addWidget(line)
            h_layout.addWidget(btn)
            folder_widget.setProperty("_inner_line_edit", line)
            return folder_widget

        # 6. File Browser
        elif ptype == "file" or widget_override == "filebrowser":
            file_widget = QWidget()
            h_layout = QHBoxLayout(file_widget)
            h_layout.setContentsMargins(0, 0, 0, 0)
            line = QLineEdit(str(val) if val is not None else "")
            btn = QPushButton("Browse...")

            file_filter = str(getattr(param, "file_filter", "") or "")
            if file_filter and "All files" not in file_filter:
                file_filter += ";;All files (*)"

            def _browse():
                start = line.text().strip()
                file_path, _ = QFileDialog.getOpenFileName(
                    self, f"Select {param.label or param.name}", start, file_filter
                )
                if file_path:
                    line.setText(file_path)

            btn.clicked.connect(_browse)
            h_layout.addWidget(line)
            h_layout.addWidget(btn)
            # Store inner line edit so _extract_value can read it
            file_widget.setProperty("_inner_line_edit", line)
            return file_widget

        # 7. Default: LineEdit for string / text
        else:
            line = QLineEdit(str(val) if val is not None else "")
            return line

    @staticmethod
    def select_options(param: ParamSpec, current: Any = None) -> list[str]:
        """Choices of a select. ``options_from="connections:<kind>"`` (SDK 1.2) = the database connection
        profiles of this PC (read from the profile file, no Engine call); the current value is kept even
        when that profile does not exist here (shown as is, so opening + OK never changes the flow)."""
        source = str(getattr(param, "options_from", "") or "")
        if source.startswith("connections:"):
            from AiTawan.messages.connection_profiles import profile_names

            options = [""] + profile_names(source.split(":", 1)[1] or None)
        else:
            options = [str(opt) for opt in (param.options or [])]
        if current not in (None, "") and str(current) not in options and source:
            options.append(str(current))
        return options

    def _extract_value(self, widget: QWidget) -> Any:
        """Extract current value from a dynamic form widget."""
        if isinstance(widget, QSpinBox):
            return widget.value()
        elif isinstance(widget, QDoubleSpinBox):
            return widget.value()
        elif isinstance(widget, QCheckBox):
            return widget.isChecked()
        elif isinstance(widget, QComboBox):
            return widget.currentText()
        elif isinstance(widget, QPlainTextEdit):
            return widget.toPlainText()
        elif isinstance(widget, QLineEdit):
            return widget.text()
        elif widget.property("_inner_line_edit") is not None:
            inner = widget.property("_inner_line_edit")
            return inner.text()
        return None

    def get_current_values(self) -> dict[str, Any]:
        """Collect current parameter values from all form widgets."""
        values = {}
        for param_name, widget in self._field_widgets.items():
            values[param_name] = self._extract_value(widget)
        return values

    @staticmethod
    def validate_code(code: str) -> Optional[str]:
        """Syntax-check a Python Script parameter the same way the Engine wraps it.

        Returns a human-readable error (with the user's line number) or None.
        (Pure syntax check - the UI never imports Engine code; AGENTS.md rule 2.)
        """
        if not code or not code.strip():
            return None
        body = "\n".join("    " + line for line in code.splitlines()) or "    pass"
        wrapped = f"def _user_script_func(msg, np):\n{body}\n    return msg\n"
        try:
            compile(wrapped, "<script>", "exec")
        except SyntaxError as exc:
            line = max(1, (exc.lineno or 2) - 1)
            text = (exc.text or "").strip()
            return f"Line {line}: {exc.msg}" + (f"  →  {text}" if text else "")
        return None

    def _validate(self, values: dict[str, Any]) -> Optional[str]:
        """Validate all 'code' params; return the first error message or None."""
        for param in self.spec.params:
            is_code = (param.type or "").lower() == "code" or (
                (param.widget or "").lower() == "code_editor"
            )
            if is_code:
                err = self.validate_code(str(values.get(param.name) or ""))
                if err:
                    return f"{param.label or param.name}: {err}"
        return None

    def apply_changes(self) -> Optional[dict[str, Any]]:
        """Apply current form values, update NodeSpec, and notify Engine via ZMQ.

        Returns the applied values, or None if validation failed (nothing is
        applied or sent to the Engine in that case).
        """
        new_values = self.get_current_values()

        error = self._validate(new_values)
        # Only touch the label when its state changes (keeps apply_changes cheap
        # and safe to call from helper threads when nothing is wrong).
        if error or self.lbl_error.text():
            self.lbl_error.setText(error or "")
            self.lbl_error.setVisible(bool(error))
        if error:
            return None

        # Update local NodeSpec
        self.spec.update_params(new_values)

        # Notify via ZMQ client if available
        if self.client is not None:
            self.client.update_params(self.node_id, new_values)

        # Callback hook
        if self.on_applied is not None:
            self.on_applied(new_values)

        self.params_applied.emit(self.node_id, new_values)
        return new_values

    def _on_ok_clicked(self) -> None:
        if self.apply_changes() is None:
            return  # validation failed - keep dialog open so the user can fix it
        self.accept()

    def _unregister(self) -> None:
        if self._open_dialogs.get(self.node_id) is self:
            self._open_dialogs.pop(self.node_id, None)

    def done(self, result: int) -> None:
        """accept()/reject()/Esc only HIDE a QDialog (closeEvent is NOT called).
        Unregister here too, otherwise the node's settings could never be
        reopened after pressing OK."""
        self._unregister()
        super().done(result)
        # Free the hidden dialog (it may be parented to the main window);
        # the next open_for_node() creates a fresh one with current values.
        self.deleteLater()

    def closeEvent(self, event) -> None:
        # Remove from open dialogs registry
        self._unregister()
        super().closeEvent(event)


__all__ = ["SettingsDialog"]
