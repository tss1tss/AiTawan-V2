"""Tools > Database Connections…: create / edit / delete / test the connection profiles of this PC.

Boxes (e.g. PostgreSQL Insert) store only the profile NAME; the profile (host, user, password, ...) is kept in
``%PROGRAMDATA%\\AiTawan\\db\\connections.json`` with the password encrypted (DPAPI). See
``AiTawan.messages.connection_profiles``. "Test" asks the Engine, which uses the driver of the loaded plugin
(the UI never imports plugin or driver code - AGENTS.md rule 2).
"""

from __future__ import annotations

from typing import Any, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from AiTawan.messages.connection_profiles import (
    KINDS,
    ConnectionProfile,
    ProfileError,
    check_name,
    get_profile,
    load_profiles,
    profiles_path,
    save_profiles,
)

SSL_MODES = ["prefer", "disable", "allow", "require", "verify-ca", "verify-full"]
DEFAULT_PORTS = {"postgres": 5432}


class DbConnectionsDialog(QDialog):
    """Modal editor of all profiles; nothing is written before **Save**."""

    def __init__(self, client: Any = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.client = client
        self.setWindowTitle("Database Connections")
        self.resize(720, 460)
        self._profiles: dict[str, ConnectionProfile] = {}
        self._current: Optional[str] = None          # name in the list currently shown in the form
        self._dirty = False
        self._loading = False
        self._build()
        self.reload()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        root = QVBoxLayout(self)
        info = QLabel(
            "Boxes keep only the connection <b>name</b>. Create the same name on every PC that runs the flow. "
            f"Saved in <code>{profiles_path()}</code> (password encrypted for this PC)."
        )
        info.setWordWrap(True)
        info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        root.addWidget(info)

        body = QHBoxLayout()
        left = QVBoxLayout()
        self.list = QListWidget()
        self.list.currentTextChanged.connect(self._on_select)
        left.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.btn_new = QPushButton("New")
        self.btn_new.clicked.connect(self.new_profile)
        self.btn_delete = QPushButton("Delete")
        self.btn_delete.clicked.connect(self.delete_profile)
        row.addWidget(self.btn_new)
        row.addWidget(self.btn_delete)
        left.addLayout(row)
        body.addLayout(left, 1)

        form_box = QWidget()
        form = QFormLayout(form_box)
        self.ed_name = QLineEdit()
        self.cb_kind = QComboBox()
        for kind, label in KINDS.items():
            self.cb_kind.addItem(label, kind)
        self.ed_host = QLineEdit()
        self.sp_port = QSpinBox()
        self.sp_port.setRange(1, 65535)
        self.ed_db = QLineEdit()
        self.ed_user = QLineEdit()
        self.ed_password = QLineEdit()
        self.ed_password.setEchoMode(QLineEdit.Password)
        self.cb_ssl = QComboBox()
        self.cb_ssl.addItems(SSL_MODES)
        self.sp_connect_timeout = QSpinBox()
        self.sp_connect_timeout.setRange(1, 120)
        self.sp_connect_timeout.setSuffix(" s")
        self.sp_statement_timeout = QSpinBox()
        self.sp_statement_timeout.setRange(0, 3_600_000)
        self.sp_statement_timeout.setSingleStep(1000)
        self.sp_statement_timeout.setSuffix(" ms")
        self.sp_statement_timeout.setToolTip("Longest time one SQL command may run (0 = no limit)")
        self.ed_desc = QLineEdit()
        for label, widget in (("Name", self.ed_name), ("Type", self.cb_kind), ("Host", self.ed_host),
                              ("Port", self.sp_port), ("Database", self.ed_db), ("User", self.ed_user),
                              ("Password", self.ed_password), ("SSL mode", self.cb_ssl),
                              ("Connect timeout", self.sp_connect_timeout),
                              ("Statement timeout", self.sp_statement_timeout), ("Description", self.ed_desc)):
            form.addRow(label, widget)
        for w in (self.ed_name, self.ed_host, self.ed_db, self.ed_user, self.ed_password, self.ed_desc):
            w.textEdited.connect(self._mark_dirty)
        for w in (self.sp_port, self.sp_connect_timeout, self.sp_statement_timeout):
            w.valueChanged.connect(self._mark_dirty)
        for w in (self.cb_kind, self.cb_ssl):
            w.currentIndexChanged.connect(self._mark_dirty)
        self.form_box = form_box
        body.addWidget(form_box, 2)
        root.addLayout(body, 1)

        self.lbl_result = QLabel("")
        self.lbl_result.setWordWrap(True)
        root.addWidget(self.lbl_result)

        buttons = QHBoxLayout()
        self.btn_test = QPushButton("Test connection")
        self.btn_test.clicked.connect(self.test_current)
        buttons.addWidget(self.btn_test)
        buttons.addStretch()
        self.btn_save = QPushButton("Save")
        self.btn_save.clicked.connect(self.save)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.reject)
        buttons.addWidget(self.btn_save)
        buttons.addWidget(self.btn_close)
        root.addLayout(buttons)

    # ------------------------------------------------------------------ data <-> form
    def reload(self) -> None:
        self._profiles = {}
        problems: list[str] = []
        try:
            raw = load_profiles(decrypt=False)
        except ProfileError as exc:
            raw = {}
            problems.append(str(exc))
        for name, profile in raw.items():
            try:
                profile = get_profile(name)
            except ProfileError as exc:   # password unreadable here: keep the rest, password empty
                problems.append(str(exc))
            self._profiles[name] = profile
        self._dirty = False
        self._refresh_list(next(iter(sorted(self._profiles)), None))
        self._show_result("\n".join(problems), error=bool(problems))

    def _refresh_list(self, select: Optional[str]) -> None:
        self._loading = True
        self.list.clear()
        self.list.addItems(sorted(self._profiles))
        self._loading = False
        self._current = None
        if select and select in self._profiles:
            self.list.setCurrentRow(sorted(self._profiles).index(select))
        else:
            self._fill_form(None)

    def _fill_form(self, profile: Optional[ConnectionProfile]) -> None:
        self._loading = True
        self.form_box.setEnabled(profile is not None)
        self.btn_test.setEnabled(profile is not None)
        self.btn_delete.setEnabled(profile is not None)
        p = profile or ConnectionProfile(name="")
        opts = p.options or {}
        self.ed_name.setText(p.name)
        idx = self.cb_kind.findData(p.kind)
        self.cb_kind.setCurrentIndex(max(0, idx))
        self.ed_host.setText(p.host)
        self.sp_port.setValue(int(p.port))
        self.ed_db.setText(p.database)
        self.ed_user.setText(p.user)
        self.ed_password.setText(p.password)
        self.cb_ssl.setCurrentText(str(opts.get("sslmode", "prefer")))
        self.sp_connect_timeout.setValue(int(opts.get("connect_timeout", 5)))
        self.sp_statement_timeout.setValue(int(opts.get("statement_timeout_ms", 30000)))
        self.ed_desc.setText(p.description)
        self._loading = False

    def form_profile(self) -> ConnectionProfile:
        """The profile as typed in the form (no checks of the name)."""
        return ConnectionProfile(
            name=self.ed_name.text().strip(),
            kind=self.cb_kind.currentData() or "postgres",
            host=self.ed_host.text().strip(),
            port=self.sp_port.value(),
            database=self.ed_db.text().strip(),
            user=self.ed_user.text().strip(),
            password=self.ed_password.text(),
            options={"sslmode": self.cb_ssl.currentText(),
                     "connect_timeout": self.sp_connect_timeout.value(),
                     "statement_timeout_ms": self.sp_statement_timeout.value()},
            description=self.ed_desc.text().strip(),
        )

    def _commit_form(self) -> bool:
        """Copy the form into the list (rename allowed). False + message when the name is not usable."""
        if self._current is None:
            return True
        profile = self.form_profile()
        try:
            check_name(profile.name)
        except ProfileError as exc:
            self._show_result(str(exc), error=True)
            return False
        if profile.name != self._current and profile.name in self._profiles:
            self._show_result(f"A connection named '{profile.name}' already exists.", error=True)
            return False
        if profile.name != self._current:
            self._profiles.pop(self._current, None)
        self._profiles[profile.name] = profile
        self._current = profile.name
        return True

    # ------------------------------------------------------------------ actions
    def _mark_dirty(self, *_: Any) -> None:
        if not self._loading:
            self._dirty = True

    def _on_select(self, name: str) -> None:
        if self._loading:
            return
        if self._current is not None and self._current != name and not self._commit_form():
            self._loading = True
            self.list.setCurrentRow(sorted(self._profiles).index(self._current))
            self._loading = False
            return
        self._current = name or None
        self._fill_form(self._profiles.get(name))

    def new_profile(self) -> None:
        if not self._commit_form():
            return
        base, i = "new_connection", 1
        name = base
        while name in self._profiles:
            i += 1
            name = f"{base}_{i}"
        self._profiles[name] = ConnectionProfile(name=name, kind="postgres", port=DEFAULT_PORTS["postgres"],
                                                 options={"sslmode": "prefer", "connect_timeout": 5,
                                                          "statement_timeout_ms": 30000})
        self._dirty = True
        self._refresh_list(name)
        self.ed_name.setFocus()
        self.ed_name.selectAll()

    def delete_profile(self) -> None:
        if self._current is None:
            return
        answer = QMessageBox.question(
            self, "Delete connection",
            f"Delete connection '{self._current}'?\nBoxes that use it stop working until a connection "
            "with this name exists again. (Nothing is written before Save.)")
        if answer != QMessageBox.Yes:
            return
        self._profiles.pop(self._current, None)
        self._current = None
        self._dirty = True
        self._refresh_list(next(iter(sorted(self._profiles)), None))

    def save(self) -> bool:
        if not self._commit_form():
            return False
        try:
            path = save_profiles(self._profiles)
        except ProfileError as exc:
            self._show_result(str(exc), error=True)
            return False
        self._dirty = False
        self._refresh_list(self._current)
        self._show_result(f"Saved {len(self._profiles)} connection(s) to {path}")
        return True

    def test_current(self) -> None:
        if self._current is None:
            return
        if self.client is None:
            self._show_result("Not connected to the Engine.", error=True)
            return
        profile = self.form_profile()
        self._show_result("Testing…")
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            resp = self.client.test_connection(profile.model_dump())
        finally:
            QGuiApplication.restoreOverrideCursor()
        if resp.get("status") == "ok":
            self._show_result("✔ " + str(resp.get("message", "Connected")))
        else:
            self._show_result("✘ " + str(resp.get("error", "failed")), error=True)

    def _show_result(self, text: str, error: bool = False) -> None:
        self.lbl_result.setText(text)
        self.lbl_result.setStyleSheet("color: #F44336;" if error else "color: #2E7D32;")

    def done(self, result: int) -> None:
        """Close button, Esc and the window's X all end here: ask about unsaved changes first."""
        if self._dirty:
            answer = QMessageBox.question(
                self, "Database Connections", "Save the changes?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if answer == QMessageBox.Cancel or (answer == QMessageBox.Save and not self.save()):
                return
            self._dirty = False
        super().done(result)


__all__ = ["DbConnectionsDialog"]
