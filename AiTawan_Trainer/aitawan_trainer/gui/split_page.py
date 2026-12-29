"""Split page: train / val / test split per class, optionally continuing an earlier split."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from aitawan_dataset.class_folders import ClassFolderProject, Issue, ProjectError, find_issues, make_class_split
from aitawan_dataset.detection import DetectProject, make_detect_split
from aitawan_trainer.gui import logic
from aitawan_trainer.gui.widgets import fill_issue_list, muted, primary, set_level, title


class SplitPage(QWidget):
    splits_changed = Signal()
    state_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project: ClassFolderProject | None = None
        self.scan = None
        root = QHBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(20)

        left = QVBoxLayout()
        left.addWidget(title(QLabel("แบ่ง train / val / test")))
        box = QGroupBox("Split ใหม่")
        f = QFormLayout(box)
        self.name = QLineEdit("split_v1")
        f.addRow("ชื่อ", self.name)
        self.train = self._pct(70)
        self.val = self._pct(15)
        self.test = self._pct(15)
        f.addRow("train %", self.train)
        f.addRow("val %", self.val)
        f.addRow("test %", self.test)
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(42)
        f.addRow("seed", self.seed)
        self.base = QComboBox()
        self.base.setToolTip("ภาพที่เคยอยู่ใน split เดิมจะอยู่ที่ subset เดิม (test เดิมยังเป็น test)\n"
                             "แบ่งเฉพาะภาพใหม่ ผล test จึงเทียบกับ run เก่าได้")
        f.addRow("ต่อจาก split", self.base)
        for w in (self.train, self.val, self.test, self.seed):
            w.valueChanged.connect(lambda _v: self.state_changed.emit())
        b = primary(QPushButton("สร้าง split"))
        b.clicked.connect(self._create)
        f.addRow("", b)
        left.addWidget(box)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        left.addWidget(self.status)
        left.addWidget(muted(QLabel("val ใช้เลือก epoch ที่ดีที่สุด · test ใช้วัดผลครั้งเดียวตอนจบ\n"
                                    "เพิ่มภาพแล้ว: สแกนใหม่ แล้วสร้าง split ใหม่ 'ต่อจาก split' เดิม")))
        left.addStretch(1)
        root.addLayout(left, 1)

        right = QVBoxLayout()
        row = QHBoxLayout()
        row.addWidget(QLabel("ดู split:"))
        self.existing = QComboBox()
        self.existing.currentIndexChanged.connect(self._show)
        row.addWidget(self.existing, 1)
        right.addLayout(row)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["class", "train", "val", "test"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        right.addWidget(self.table, 1)
        right.addWidget(QLabel("คำเตือน"))
        self.warn = QListWidget()
        self.warn.setWordWrap(True)
        self.warn.setMaximumHeight(160)
        right.addWidget(self.warn)
        root.addLayout(right, 2)

    @staticmethod
    def _pct(v: int) -> QSpinBox:
        s = QSpinBox()
        s.setRange(0, 100)
        s.setValue(v)
        return s

    # ------------------------------------------------------------------ state
    def form_state(self) -> dict:
        return {"ratios": [self.train.value(), self.val.value(), self.test.value()], "seed": self.seed.value()}

    def restore_state(self, state: dict) -> None:
        try:
            r = state.get("ratios")
            if r and len(r) == 3:
                self.train.setValue(int(r[0]))
                self.val.setValue(int(r[1]))
                self.test.setValue(int(r[2]))
            if "seed" in state:
                self.seed.setValue(int(state["seed"]))
        except (TypeError, ValueError):
            pass

    def set_project(self, project: ClassFolderProject | None):
        self.project = project
        self.scan = None
        self.refresh()

    def set_scan(self, scan):
        self.scan = scan
        self._show_blocking()

    def _show_blocking(self):
        if self.scan is None:
            set_level(self.status, "ยังไม่ได้สแกนโฟลเดอร์ภาพ", "warning")
            return
        if isinstance(self.project, DetectProject):
            set_level(self.status, "ใช้เฉพาะภาพที่ label แล้ว (รวมภาพที่ยืนยันว่าไม่มีวัตถุ) · แบ่งให้ทุก class "
                                   "มีใน train / val / test ตามสัดส่วน", "info")
            return
        blocking = [i for i in find_issues(self.scan) if i.blocking]
        if blocking:
            set_level(self.status, "สร้าง split ไม่ได้จนกว่าจะแก้:\n" + "\n".join(i.message for i in blocking),
                      "error")
        else:
            set_level(self.status, f"พร้อม: {self.scan.total:,} ภาพ ใน {len(self.project.classes)} class", "ok")

    def refresh(self, select: str | None = None):
        if self.project is None:
            return
        names = logic.list_splits(self.project)
        self.existing.blockSignals(True)
        self.existing.clear()
        self.existing.addItems(names)
        self.existing.blockSignals(False)
        had = self.base.count() > 0
        chosen = self.base.currentData()
        self.base.clear()
        self.base.addItem("(ไม่ใช้ - แบ่งใหม่ทั้งหมด)", None)
        for n in names:
            self.base.addItem(n, n)
        if had and (chosen is None or chosen in names) and select is None:
            self.base.setCurrentIndex(max(0, self.base.findData(chosen)))    # keep the user's choice
        elif names:
            self.base.setCurrentIndex(self.base.count() - 1)
        if not self.name.text().strip() or self.name.text().strip() in names:
            n = 1
            while f"split_v{n}" in names:
                n += 1
            self.name.setText(f"split_v{n}")
        if names:
            self.existing.setCurrentIndex(names.index(select) if select in names else len(names) - 1)
            self._show()
        else:
            self.table.setRowCount(0)
            fill_issue_list(self.warn, [], "ยังไม่มี split")

    def _create(self):
        if self.project is None:
            return
        ratios = (self.train.value(), self.val.value(), self.test.value())
        name = self.name.text().strip()
        try:
            if isinstance(self.project, DetectProject):
                make_detect_split(self.project, name, ratios, self.seed.value(), base=self.base.currentData())
            else:
                make_class_split(self.project, name, ratios, self.seed.value(), base=self.base.currentData(),
                                 scan=self.scan)
        except (ProjectError, OSError, ValueError) as exc:
            set_level(self.status, str(exc), "error")
            QMessageBox.critical(self, "สร้าง split ไม่ได้", str(exc))
            return
        set_level(self.status, f"สร้าง split '{name}' แล้ว", "ok")
        self.refresh(select=name)
        self.splits_changed.emit()

    def _show(self, *_):
        name = self.existing.currentText()
        if not name or self.project is None:
            return
        try:
            summ = logic.split_summary(self.project, name)
            classes = self.project.split_classes(name)
        except (ProjectError, OSError, ValueError, KeyError) as exc:
            fill_issue_list(self.warn, [Issue("error", "SPLIT", f"อ่าน split ไม่ได้: {exc}")])
            return
        subsets = summ["subsets"]
        unit = "object" if isinstance(self.project, DetectProject) else "ภาพ"
        self.table.setHorizontalHeaderLabels(["class", f"train ({unit})", f"val ({unit})", f"test ({unit})"])
        self.table.setRowCount(len(classes) + 1)
        for r, c in enumerate([*classes, "รวม (ภาพ)"]):
            self.table.setItem(r, 0, QTableWidgetItem(c))
            for col, s in enumerate(("train", "val", "test"), start=1):
                st = subsets.get(s, {"images": 0, "classes": {}})
                v = st["images"] if r == len(classes) else st["classes"].get(c, 0)
                self.table.setItem(r, col, QTableWidgetItem(f"{v:,}"))
        self.table.resizeColumnsToContents()
        fill_issue_list(self.warn, [Issue("warning", "SPLIT", w) for w in summ["warnings"]], "ไม่มีคำเตือน")
