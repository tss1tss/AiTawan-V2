"""Label page (classification): browse the images of each class.

The class of an image is its folder, so organising the folders is the user's job. This page shows one class
at a time (no images of other classes), so wrong images are easy to spot; 'เปิดตำแหน่งไฟล์' opens Explorer at
the file to move it. The grid is virtual: 100 000 images cost only the list, thumbnails load in the background
for the visible part only.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from aitawan_dataset.class_folders import ClassFolderProject
from aitawan_trainer.gui import logic
from aitawan_trainer.gui.widgets import ERROR, ImageView, ThumbGrid, muted, reveal_in_explorer, set_level, title

STRAY = "__stray__"


class LabelPage(QWidget):
    state_changed = Signal()            # selected class / image changed (autosave)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project: ClassFolderProject | None = None
        self.scan = None
        self.current_class: str | None = None
        self.rels: list[str] = []            # relative paths shown in the grid (after the filter)
        self.keys: list[str] = []            # class list rows

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split)

        # classes
        left_w = QWidget()
        left = QVBoxLayout(left_w)
        left.setContentsMargins(0, 0, 0, 0)
        left.addWidget(title(QLabel("Classes")))
        self.class_list = QListWidget()
        self.class_list.currentRowChanged.connect(self._class_selected)
        left.addWidget(self.class_list, 1)
        self.class_info = muted(QLabel("class = ชื่อโฟลเดอร์ย่อย\nแก้ class ของภาพ: ย้ายไฟล์ไปโฟลเดอร์ที่ถูก\n"
                                       "แล้วกด 'สแกนใหม่' ที่หน้า Project"))
        self.class_info.setWordWrap(True)
        left.addWidget(self.class_info)
        split.addWidget(left_w)

        # grid
        mid_w = QWidget()
        mid = QVBoxLayout(mid_w)
        mid.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.grid_title = title(QLabel(""))
        top.addWidget(self.grid_title, 1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("ค้นหาชื่อไฟล์ในเฉพาะ class นี้")
        self.search.setClearButtonEnabled(True)
        self.search_timer = QTimer(self)                 # filter 250 ms after the last key (100k names)
        self.search_timer.setSingleShot(True)
        self.search_timer.setInterval(250)
        self.search_timer.timeout.connect(self._fill_grid)
        self.search.textChanged.connect(lambda _t: self.search_timer.start())
        top.addWidget(self.search)
        mid.addLayout(top)
        self.grid = ThumbGrid(128)
        self.grid.selectionModel().currentChanged.connect(lambda cur, _prev: self._show(cur.row()))
        mid.addWidget(self.grid, 1)
        split.addWidget(mid_w)

        # preview
        right_w = QWidget()
        right = QVBoxLayout(right_w)
        right.setContentsMargins(0, 0, 0, 0)
        self.name = QLabel("")
        self.name.setWordWrap(True)
        self.name.setStyleSheet("font-family: Consolas, monospace; color: #B0BEC5;")
        self.name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        right.addWidget(self.name)
        self.view = ImageView()
        right.addWidget(self.view, 1)
        nav = QHBoxLayout()
        b_prev = QPushButton("‹ ก่อนหน้า (A)")
        b_prev.clicked.connect(lambda: self._move(-1))
        b_next = QPushButton("ถัดไป (D) ›")
        b_next.clicked.connect(lambda: self._move(1))
        self.pos_label = QLabel("")
        self.pos_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        nav.addWidget(b_prev)
        nav.addWidget(self.pos_label, 1)
        nav.addWidget(b_next)
        right.addLayout(nav)
        self.b_reveal = QPushButton("เปิดตำแหน่งไฟล์ใน Explorer")
        self.b_reveal.clicked.connect(self._reveal)
        right.addWidget(self.b_reveal)
        split.addWidget(right_w)
        split.setSizes([240, 700, 520])

        for key, step in (("A", -1), ("D", 1)):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda s=step: self._move(s))

    # ------------------------------------------------------------------ data
    def set_project(self, project: ClassFolderProject | None) -> None:
        self.project = project
        self.scan = None
        self.current_class = None
        self.keys = []
        self.class_list.clear()
        self.grid.set_items([])

    def set_scan(self, scan, keep_class: str | None = None, keep_image: str | None = None) -> None:
        self.scan = scan
        keep_class = keep_class or self.current_class
        keep_image = keep_image or self.current_rel()
        self.class_list.blockSignals(True)
        self.class_list.clear()
        self.keys = []
        for c, n in logic.class_rows(self.project, scan):
            item = QListWidgetItem(f"{c}   ({n:,})")
            if n == 0:
                item.setForeground(QColor(ERROR))
            self.class_list.addItem(item)
            self.keys.append(c)
        if scan is not None and scan.stray_count:
            item = QListWidgetItem(f"✖ ภาพนอก class   ({scan.stray_count:,})")
            item.setForeground(QColor(ERROR))
            item.setToolTip("ภาพที่อยู่ในโฟลเดอร์หลักโดยตรง ไม่อยู่ในโฟลเดอร์ class ใด จึงไม่ถูกใช้ train")
            self.class_list.addItem(item)
            self.keys.append(STRAY)
        self.class_list.blockSignals(False)
        row = self.keys.index(keep_class) if keep_class in self.keys else (0 if self.keys else -1)
        self.current_class = None
        self.class_list.setCurrentRow(row)
        if row >= 0 and self.current_class is None:
            self._class_selected(row)
        if keep_image:
            self.select_rel(keep_image)

    def _class_selected(self, row: int):
        if not (0 <= row < len(self.keys)):
            return
        self.current_class = self.keys[row]
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self._fill_grid()
        self.state_changed.emit()

    def _all_rels(self) -> list[str]:
        if self.scan is None or self.current_class is None:
            return []
        if self.current_class == STRAY:
            return list(self.scan.stray)
        return self.scan.files.get(self.current_class, [])

    def _fill_grid(self):
        rels = self._all_rels()
        q = self.search.text().strip().casefold()
        if q:
            rels = [r for r in rels if q in r.casefold()]
        self.rels = rels
        self.grid.set_rels(str(self.project.source_root) if self.project else "", rels)
        total = len(self._all_rels())
        name = "ภาพนอก class" if self.current_class == STRAY else f"class: {self.current_class}"
        shown = f"{len(rels):,} จาก {total:,} ภาพ" if q else f"{total:,} ภาพ"
        if self.current_class == STRAY:
            set_level(self.grid_title, f"{name} · {shown} (ไม่ถูกใช้ train - ย้ายเข้าโฟลเดอร์ class)", "error")
        else:
            set_level(self.grid_title, f"{name} · {shown}", "info")
        if rels:
            self.grid.select_row(0)          # currentChanged -> _show(0)
        else:
            self._show(-1)

    def _show(self, row: int):
        path = self.grid.path_at(row)
        self.view.set_image(path)
        if path:
            try:
                size = Path(path).stat().st_size
                extra = f" · {size / 1024:,.0f} KB"
            except OSError:
                extra = " · ไม่พบไฟล์ (ถูกย้าย/ลบ?) กดสแกนใหม่"
            self.name.setText(self.rels[row] + extra)
            self.pos_label.setText(f"{row + 1:,} / {len(self.rels):,}")
        else:
            self.name.setText("")
            self.pos_label.setText("")
        self.b_reveal.setEnabled(bool(path))

    def _move(self, step: int):
        if not self.rels:
            return
        row = min(max(0, self.grid.current_row() + step), len(self.rels) - 1)
        self.grid.select_row(row)

    def _reveal(self):
        path = self.grid.path_at(self.grid.current_row())
        if path:
            reveal_in_explorer(path)

    # ------------------------------------------------------------------ navigation from other pages
    def select_rel(self, rel: str) -> None:
        cls = rel.split("/", 1)[0]
        if self.search.text() and rel not in self.rels:
            self.search.blockSignals(True)
            self.search.clear()
            self.search.blockSignals(False)
            self._fill_grid()
        if cls in self.keys and cls != self.current_class:
            row = self.keys.index(cls)
            self.class_list.blockSignals(True)
            self.class_list.setCurrentRow(row)
            self.class_list.blockSignals(False)
            self._class_selected(row)
        if rel in self.rels:
            self.grid.select_row(self.rels.index(rel))

    def select_path(self, path: str) -> bool:
        if self.project is None:
            return False
        found = logic.locate_image(self.project, path)
        if found is None:
            return False
        self.select_rel(found[1])
        return True

    def current_rel(self) -> str | None:
        row = self.grid.current_row()
        return self.rels[row] if 0 <= row < len(self.rels) else None
