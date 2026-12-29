"""Project page: create / open a project on the user's own class folders, scan, check, show problems.

Images are never copied. Scanning and the image check run in a background thread with a progress bar and
a cancel button, so 100 000+ images do not freeze the window.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from aitawan_dataset.class_folders import Issue, check_images, find_issues, in_cloud_sync_folder
from aitawan_dataset.detection import (
    DetectProject,
    export_labels_coco,
    export_labels_file,
    export_yolo,
    find_detect_issues,
    import_coco,
    import_labels_file,
    import_yolo,
)
from aitawan_trainer.gui import logic
from aitawan_trainer.gui.widgets import (
    ERROR,
    BackgroundTask,
    fill_issue_list,
    last_dir,
    muted,
    primary,
    remember_dir,
    reveal_in_explorer,
    set_level,
    title,
)


class ProjectPage(QWidget):
    project_opened = Signal(object)          # ClassFolderProject
    scan_changed = Signal(object)            # ScanResult (after a scan / check)
    annotations_locked = Signal(bool)        # True while a YOLO import writes annotation files

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = None                       # ClassFolderProject | DetectProject
        self.scan = None
        self.task: BackgroundTask | None = None
        self.recent: list[str] = []

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split)

        # ---------------------------------------------------------------- left
        left_w = QWidget()
        left = QVBoxLayout(left_w)
        left.setContentsMargins(0, 0, 8, 0)
        left.addWidget(title(QLabel("Project")))
        box_new = QGroupBox("สร้าง project ใหม่")
        f = QFormLayout(box_new)
        self.task_combo = QComboBox()
        self.task_combo.addItem("Classification (จัดภาพเป็นโฟลเดอร์ตาม class)", "classify")
        self.task_combo.addItem("Object detection (วาด box / polygon ในโปรแกรม)", "detect")
        self.task_combo.currentIndexChanged.connect(self._task_changed)
        f.addRow("ประเภทงาน", self.task_combo)
        self.src_dir = QLineEdit()
        self.src_dir.setPlaceholderText(r"เช่น D:\images  (ข้างในมีโฟลเดอร์ apple\, banana\ …)")
        b_src = QPushButton("เลือก…")
        b_src.clicked.connect(self._browse_source)
        row = QHBoxLayout()
        row.addWidget(self.src_dir, 1)
        row.addWidget(b_src)
        f.addRow("โฟลเดอร์ภาพ", row)
        self.proj_dir = QLineEdit()
        self.proj_dir.setPlaceholderText("ที่เก็บ split / run / model (ภาพไม่ถูกคัดลอก)")
        b_proj = QPushButton("เลือก…")
        b_proj.clicked.connect(self._browse_project)
        row2 = QHBoxLayout()
        row2.addWidget(self.proj_dir, 1)
        row2.addWidget(b_proj)
        f.addRow("โฟลเดอร์ project", row2)
        self.new_name = QLineEdit()
        f.addRow("ชื่อ", self.new_name)
        self.new_classes = QLineEdit()
        self.new_classes.setPlaceholderText("เช่น scratch, dent, stain (เพิ่ม/แก้ทีหลังได้)")
        self.classes_label = QLabel("Classes")
        f.addRow(self.classes_label, self.new_classes)
        b_create = primary(QPushButton("สร้าง project"))
        b_create.clicked.connect(self._create)
        f.addRow("", b_create)
        self.hint = muted(QLabel(""))
        self.hint.setWordWrap(True)
        f.addRow("", self.hint)
        left.addWidget(box_new)

        box_open = QGroupBox("เปิด project")
        v = QVBoxLayout(box_open)
        b_open = QPushButton("เปิด project…")
        b_open.clicked.connect(self._open_dialog)
        v.addWidget(b_open)
        v.addWidget(muted(QLabel("ล่าสุด (ดับเบิลคลิกเพื่อเปิด)")))
        self.recent_list = QListWidget()
        self.recent_list.itemDoubleClicked.connect(lambda it: self.open_path(it.text()))
        v.addWidget(self.recent_list, 1)
        left.addWidget(box_open, 1)
        split.addWidget(left_w)

        # ---------------------------------------------------------------- right
        right_w = QWidget()
        right = QVBoxLayout(right_w)
        right.setContentsMargins(8, 0, 0, 0)
        self.info = QLabel("ยังไม่ได้เปิด project")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        right.addWidget(self.info)
        btns = QHBoxLayout()
        self.b_scan = primary(QPushButton("สแกนใหม่"))
        self.b_scan.setToolTip("อ่านรายชื่อไฟล์ใหม่ หลังเพิ่ม/ลบ/ย้ายภาพในโฟลเดอร์")
        self.b_scan.clicked.connect(self.start_scan)
        self.b_check = QPushButton("ตรวจไฟล์ภาพเสีย")
        self.b_check.setToolTip("เปิดหัวไฟล์ทุกภาพเพื่อหาไฟล์เสีย (ไฟล์เสียจะถูกตัดออกจาก split)")
        self.b_check.clicked.connect(self.start_check)
        self.b_reveal = QPushButton("เปิดโฟลเดอร์ภาพ")
        self.b_reveal.clicked.connect(lambda: self.project and reveal_in_explorer(self.project.source_root))
        self.b_move = QPushButton("ย้ายตำแหน่งโฟลเดอร์ภาพ…")
        self.b_move.setToolTip("ใช้เมื่อย้ายโฟลเดอร์ภาพไปไดรฟ์/ที่อื่น (โครงสร้างข้างในต้องเหมือนเดิม)")
        self.b_move.clicked.connect(self._relocate)
        for b in (self.b_scan, self.b_check, self.b_reveal, self.b_move):
            btns.addWidget(b)
        btns.addStretch(1)
        right.addLayout(btns)
        self.det_row = QWidget()
        drow = QHBoxLayout(self.det_row)
        drow.setContentsMargins(0, 0, 0, 0)
        self.b_export_labels = QPushButton("Export label (1 ไฟล์)…")
        self.b_export_labels.setToolTip("label ทุกภาพ (box + polygon) ในไฟล์เดียว: .txt (แก้ด้วย Notepad ได้) "
                                        "หรือ COCO JSON")
        self.b_export_labels.clicked.connect(self._export_labels)
        self.b_import_labels = QPushButton("Import label (1 ไฟล์)…")
        self.b_import_labels.setToolTip("Browse ไฟล์ .txt (aitawan-labels) หรือ COCO .json แล้วใส่ label ให้ภาพที่ path ตรงกัน")
        self.b_import_labels.clicked.connect(self._import_labels)
        self.b_yolo = QPushButton("YOLO ▾")
        self.b_yolo.setToolTip("label แบบ YOLO (1 ไฟล์ .txt ต่อภาพ)")
        yolo_menu = QMenu(self.b_yolo)
        yolo_menu.addAction("นำเข้าโฟลเดอร์ label YOLO…", self._import_yolo)
        yolo_menu.addAction("Export เป็นโฟลเดอร์ YOLO…", self._export_yolo)
        self.b_yolo.setMenu(yolo_menu)
        self.b_ann = QPushButton("เปิดโฟลเดอร์ annotation")
        self.b_ann.clicked.connect(lambda: self.project and reveal_in_explorer(self.project.ann_dir))
        for b in (self.b_export_labels, self.b_import_labels, self.b_yolo, self.b_ann):
            drow.addWidget(b)
        drow.addStretch(1)
        right.addWidget(self.det_row)
        self.det_row.setVisible(False)
        prow = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.progress_text = muted(QLabel(""))
        self.b_cancel = QPushButton("ยกเลิก")
        self.b_cancel.setVisible(False)
        self.b_cancel.clicked.connect(self._cancel)
        prow.addWidget(self.progress, 1)
        prow.addWidget(self.progress_text)
        prow.addWidget(self.b_cancel)
        right.addLayout(prow)

        body = QSplitter(Qt.Orientation.Vertical)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["class (ชื่อโฟลเดอร์)", "จำนวนภาพ"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        body.addWidget(self.table)
        prob = QWidget()
        pv = QVBoxLayout(prob)
        pv.setContentsMargins(0, 6, 0, 0)
        self.problem_title = QLabel("ปัญหา")
        pv.addWidget(self.problem_title)
        self.problems = QListWidget()
        self.problems.setWordWrap(True)
        pv.addWidget(self.problems, 1)
        body.addWidget(prob)
        body.setSizes([300, 200])
        right.addWidget(body, 1)
        split.addWidget(right_w)
        split.setSizes([420, 900])
        self.stats = None
        self.stats_dirty = True
        self._task_changed()
        self._update_enabled()

    # ------------------------------------------------------------------ state
    def _update_enabled(self):
        on = self.project is not None
        busy = self.task is not None
        for b in (self.b_scan, self.b_check, self.b_reveal, self.b_move, self.b_export_labels, self.b_import_labels,
                  self.b_yolo, self.b_ann):
            b.setEnabled(on and not busy)

    def set_recent(self, paths: list[str]) -> None:
        self.recent = list(paths)
        self.recent_list.clear()
        self.recent_list.addItems(self.recent)

    def refresh(self):
        if self.project is None:
            self.info.setText("ยังไม่ได้เปิด project")
            return
        try:
            data = self.project.load()
        except (OSError, ValueError) as exc:
            set_level(self.info, f"อ่าน project.json ไม่ได้: {exc}", "error")
            return
        source = Path(data["source"]["root"])
        exists = source.is_dir()
        src_txt = str(source) if exists else \
            f"<span style='color:{ERROR}; font-weight:600'>{source} (ไม่พบโฟลเดอร์)</span>"
        scan = self.scan
        scanned = f"สแกนล่าสุด {scan.scanned[:19].replace('T', ' ')} · {scan.total:,} ภาพ ({scan.seconds} วินาที)" \
            if scan else "ยังไม่ได้สแกน"
        set_level(self.info, f"<b style='font-size:16px'>{data.get('name', '')}</b><br>"
                  f"โฟลเดอร์ภาพ: {src_txt}<br>project: {self.project.root}<br>{scanned}", "info")
        if self.detect:
            self._fill_detect_table()
            if self.stats_dirty and scan is not None and self.task is None:
                self.start_stats()
        else:
            rows = logic.class_rows(self.project, scan)
            self.table.setColumnCount(2)
            self.table.setHorizontalHeaderLabels(["class (ชื่อโฟลเดอร์)", "จำนวนภาพ"])
            self.table.setRowCount(len(rows))
            for r, (c, n) in enumerate(rows):
                self.table.setItem(r, 0, QTableWidgetItem(c))
                item = QTableWidgetItem(f"{n:,}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if n == 0:
                    item.setForeground(Qt.GlobalColor.red)
                self.table.setItem(r, 1, item)
        self.table.resizeColumnsToContents()
        issues = self.issues()
        if not exists:
            issues = [Issue("error", "SOURCE_MISSING", f"ไม่พบโฟลเดอร์ภาพ {source} - "
                            "กด 'ย้ายตำแหน่งโฟลเดอร์ภาพ…' ถ้าย้ายไปที่อื่น", True), *issues]
        if in_cloud_sync_folder(self.project.root):
            issues = [*issues, Issue("warning", "CLOUD_PROJECT",
                                     "โฟลเดอร์ project อยู่ใน OneDrive: การ sync อาจล็อกไฟล์ checkpoint ระหว่าง train "
                                     "แนะนำสร้าง project ในโฟลเดอร์ที่ไม่ sync เช่น D:\\AiTawan-Projects\\")]
        errors = sum(1 for i in issues if i.level == "error")
        set_level(self.problem_title, f"ปัญหา: {errors} error" if errors else "ปัญหา",
                  "error" if errors else "info")
        fill_issue_list(self.problems, issues, "ไม่พบปัญหา พร้อมสร้าง split")

    @property
    def detect(self) -> bool:
        return isinstance(self.project, DetectProject)

    def issues(self):
        if self.project is None:
            return []
        if self.detect:
            return find_detect_issues(self.project, self.scan, self.stats)
        if self.scan is None:
            return []
        return find_issues(self.scan, self.project.bad_images())

    def _fill_detect_table(self):
        classes = self.project.classes
        st = self.stats or {"objects": {}, "images": {}}
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["class", "จำนวน object", "จำนวนภาพที่มี"])
        self.table.setRowCount(len(classes) + 2)
        for r, c in enumerate(classes):
            self.table.setItem(r, 0, QTableWidgetItem(c))
            for col, key in ((1, "objects"), (2, "images")):
                n = st[key].get(c, 0)
                item = QTableWidgetItem(f"{n:,}" if self.stats else "…")
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if self.stats and n == 0:
                    item.setForeground(Qt.GlobalColor.red)
                self.table.setItem(r, col, item)
        total = len(self.scan.images) if self.scan else 0
        done = self.stats["annotated"] if self.stats else 0
        self.table.setItem(len(classes), 0, QTableWidgetItem("ภาพที่ label แล้ว"))
        self.table.setItem(len(classes), 1, QTableWidgetItem(f"{done:,} / {total:,}"))
        self.table.setItem(len(classes) + 1, 0, QTableWidgetItem("ภาพว่าง (ไม่มีวัตถุ)"))
        self.table.setItem(len(classes) + 1, 1, QTableWidgetItem(f"{self.stats['empty']:,}" if self.stats else "…"))

    def mark_stats_dirty(self):
        self.stats_dirty = True

    def start_stats(self):
        if self.project is None or not self.detect:
            return
        project = self.project
        if self._run_task(lambda progress, cancel: project.statistics(), "กำลังนับ object…", self._stats_done):
            self.stats_dirty = False

    def _stats_done(self, stats):
        self.stats = stats
        self.refresh()

    def _task_changed(self, *_):
        det = self.task_combo.currentData() == "detect"
        self.classes_label.setVisible(det)
        self.new_classes.setVisible(det)
        self.src_dir.setPlaceholderText(r"เช่น D:\images  (ภาพทั้งหมด อยู่ในโฟลเดอร์ย่อยก็ได้)" if det else
                                        r"เช่น D:\images  (ข้างในมีโฟลเดอร์ apple\, banana\ …)")
        self.hint.setText("ภาพไม่ถูกคัดลอก · annotation เก็บใน <project>\\annotations\\ (1 ไฟล์ text ต่อ 1 ภาพ)"
                          if det else "จัดภาพเข้าโฟลเดอร์ย่อยตามชื่อ class เอง เช่น D:\\images\\apple\\*.jpg\n"
                                      "ชื่อโฟลเดอร์ย่อย = ชื่อ class · ภาพไม่ถูกคัดลอก")

    # ------------------------------------------------------------------ detection import / export
    def _import_yolo(self):
        if self.project is None:
            return
        d = QFileDialog.getExistingDirectory(self, "โฟลเดอร์ label YOLO (.txt)", last_dir("yolo"))
        if not d:
            return
        remember_dir("yolo", d)
        names_file = Path(d) / "classes.txt"
        if not names_file.is_file():
            names_file = Path(d).parent / "classes.txt"
        if names_file.is_file():
            names = [ln.strip() for ln in names_file.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        else:
            text, ok = QInputDialog.getText(self, "รายชื่อ class", "ไม่พบ classes.txt - ใส่ชื่อ class ตามลำดับ index "
                                            "(คั่นด้วยจุลภาค)")
            if not ok:
                return
            names = [c.strip() for c in text.split(",") if c.strip()]
        names = [n.replace(" ", "_") for n in names]
        overwrite = QMessageBox.question(self, "นำเข้า", "ถ้าภาพไหนมี annotation อยู่แล้ว ให้เขียนทับไหม?") == \
            QMessageBox.StandardButton.Yes
        project = self.project
        self.annotations_locked.emit(True)               # the Label page saves its edit and stops editing
        if not self._run_task(lambda progress, cancel: import_yolo(project, Path(d), names, overwrite=overwrite),
                              "กำลังนำเข้า…", self._imported):
            self.annotations_locked.emit(False)

    def _imported(self, result):
        self.stats_dirty = True
        self.refresh()
        self.scan_changed.emit(self.scan)
        msg = f"นำเข้า {result['imported']:,} ภาพ · ข้าม (มี label อยู่แล้ว) {result['skipped_existing']:,}"
        if result.get("classes_added"):
            msg += "\nเพิ่ม class: " + ", ".join(result["classes_added"])
        problems = list(result["errors"])
        if result.get("not_found"):
            problems.insert(0, f"ไม่พบภาพในโฟลเดอร์ภาพของ project {len(result['not_found']):,} ภาพ เช่น "
                               + ", ".join(result["not_found"][:3]))
        if problems:
            msg += f"\n\nปัญหา {len(problems):,} รายการ เช่น:\n" + "\n".join(problems[:6])
            QMessageBox.warning(self, "นำเข้า label", msg)
            set_level(self.progress_text, msg.splitlines()[0] + f" · ปัญหา {len(problems):,} รายการ", "error")
        else:
            QMessageBox.information(self, "นำเข้า label", msg)
            set_level(self.progress_text, msg.splitlines()[0], "ok")

    def _export_labels(self):
        if self.project is None:
            return
        name = f"{self.project.name}_labels"
        path, chosen = QFileDialog.getSaveFileName(
            self, "Export label ทุกภาพเป็น 1 ไฟล์", str(Path(last_dir("export_labels")) / f"{name}.txt"),
            "AiTawan labels (*.txt);;COCO JSON (*.json)")
        if not path:
            return
        coco = path.lower().endswith(".json") or (chosen.startswith("COCO") and not path.lower().endswith(".txt"))
        if Path(path).suffix.lower() not in (".txt", ".json"):
            path += ".json" if coco else ".txt"
        remember_dir("export_labels", path)
        project = self.project
        fn = export_labels_coco if coco else export_labels_file

        def done(r):
            text = f"export แล้ว {r['images']:,} ภาพ, {r['objects']:,} object → {path}"
            if r["errors"]:
                QMessageBox.warning(self, "Export label", text + f"\n\nไม่ได้ export {len(r['errors']):,} ภาพ "
                                    "(ไฟล์ annotation อ่านไม่ได้) เช่น:\n" + "\n".join(r["errors"][:5]))
                set_level(self.progress_text, text + f" · ข้าม {len(r['errors']):,} ภาพที่มีปัญหา", "error")
            else:
                set_level(self.progress_text, text, "ok")

        self._run_task(lambda progress, cancel: fn(project, Path(path)), "กำลัง export…", done)

    def _import_labels(self):
        if self.project is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "เลือกไฟล์ label (1 ไฟล์)", last_dir("export_labels"),
                                              "Label file (*.txt *.json);;AiTawan labels (*.txt);;COCO JSON (*.json)")
        if not path:
            return
        remember_dir("export_labels", path)
        overwrite = QMessageBox.question(self, "นำเข้า", "ถ้าภาพไหนมี label อยู่แล้ว ให้เขียนทับด้วยข้อมูลจากไฟล์ไหม?") == \
            QMessageBox.StandardButton.Yes
        project = self.project
        fn = import_coco if path.lower().endswith(".json") else import_labels_file
        self.annotations_locked.emit(True)
        if not self._run_task(lambda progress, cancel: fn(project, Path(path), overwrite=overwrite),
                              "กำลังนำเข้า…", self._imported):
            self.annotations_locked.emit(False)

    def _export_yolo(self):
        if self.project is None:
            return
        d = QFileDialog.getExistingDirectory(self, "เลือกโฟลเดอร์ที่จะ export (YOLO)", last_dir("export_labels"))
        if not d:
            return
        remember_dir("export_labels", d)
        project = self.project
        self._run_task(lambda progress, cancel: export_yolo(project, Path(d)), "กำลัง export…",
                       lambda n: set_level(self.progress_text, f"export แล้ว {n:,} ภาพ → {d}", "ok"))

    def set_project(self, project):
        self._stop_task()
        self.project = project
        self.stats = None
        self.stats_dirty = True
        self.det_row.setVisible(self.detect)
        self.scan = project.load_index()
        self._update_enabled()
        self.refresh()
        self.project_opened.emit(project)
        if self.scan is None:
            self.start_scan()
        else:
            self.scan_changed.emit(self.scan)

    # ------------------------------------------------------------------ create / open
    def _browse_source(self):
        d = QFileDialog.getExistingDirectory(self, "โฟลเดอร์ภาพ (มีโฟลเดอร์ย่อยเป็นชื่อ class)", last_dir("source"))
        remember_dir("source", d) if d else None
        if d:
            self.src_dir.setText(d)
            if not self.proj_dir.text().strip():
                self.proj_dir.setText(str(logic.suggest_project_dir(d)))
            if not self.new_name.text().strip():
                self.new_name.setText(Path(d).name)

    def _browse_project(self):
        d = QFileDialog.getExistingDirectory(self, "โฟลเดอร์สำหรับเก็บ project", last_dir("project"))
        remember_dir("project", d) if d else None
        if d:
            self.proj_dir.setText(d)

    def _create(self):
        try:
            project = logic.create_project(self.proj_dir.text().strip(), self.src_dir.text().strip(),
                                           self.new_name.text().strip(), self.task_combo.currentData(),
                                           self.new_classes.text().split(","))
        except ValueError as exc:
            QMessageBox.critical(self, "สร้าง project ไม่ได้", str(exc))
            return
        self.set_project(project)

    def _open_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "เลือกโฟลเดอร์ project (ที่มี project.json)", last_dir("project"))
        remember_dir("project", d) if d else None
        if d:
            self.open_path(d)

    def open_path(self, path: str) -> bool:
        try:
            project = logic.open_project(path)
        except ValueError as exc:
            QMessageBox.critical(self, "เปิด project ไม่ได้", str(exc))
            return False
        self.set_project(project)
        return True

    def _relocate(self):
        if self.project is None:
            return
        d = QFileDialog.getExistingDirectory(self, "ตำแหน่งใหม่ของโฟลเดอร์ภาพ", last_dir("source"))
        remember_dir("source", d) if d else None
        if not d:
            return
        self.project.set_source_root(d)
        self.start_scan()

    # ------------------------------------------------------------------ background work
    def _run_task(self, fn, text: str, done) -> bool:
        if self.task is not None:
            return False
        self._task_text, self._task_done = text, done
        self.task = BackgroundTask(fn, self)
        queued = Qt.ConnectionType.QueuedConnection          # always handled in the GUI thread
        self.task.progressed.connect(self._task_progress, queued)
        self.task.succeeded.connect(self._task_succeeded, queued)
        self.task.failed.connect(self._task_failed, queued)
        self.progress.setVisible(True)
        self.b_cancel.setVisible(True)
        set_level(self.progress_text, text, "info")
        self._update_enabled()
        self.task.start()
        return True

    def _task_progress(self, task, n: int):
        if task is self.task:
            self.progress_text.setText(f"{self._task_text} {n:,} ภาพ")

    def _task_succeeded(self, task, result):
        self._task_finished(task, result, None)

    def _task_failed(self, task, message: str):
        self._task_finished(task, None, message)

    def _stop_task(self) -> None:
        """Cancel the running task and wait for it (used before another project is opened / on close)."""
        task, self.task = self.task, None
        if task is not None:
            task.requestInterruption()
            task.wait()                  # the scan checks the cancel flag every few hundred entries
            task.deleteLater()
            self.annotations_locked.emit(False)
        self.progress.setVisible(False)
        self.b_cancel.setVisible(False)
        self._update_enabled()

    def _task_finished(self, task, result, error):
        if task is not self.task:        # late result of a task that was cancelled for another project
            return
        self.task = None
        task.wait()
        task.deleteLater()
        self.annotations_locked.emit(False)
        done = self._task_done
        self.progress.setVisible(False)
        self.b_cancel.setVisible(False)
        self.progress_text.setText("")
        self._update_enabled()
        if error:
            set_level(self.progress_text, error, "error")
            if error != "ยกเลิกแล้ว":
                QMessageBox.critical(self, "ทำงานไม่สำเร็จ", error)
            return
        done(result)

    def _cancel(self):
        if self.task is not None:
            self.task.requestInterruption()

    def start_scan(self):
        if self.project is None:
            return
        project = self.project
        self._run_task(lambda progress, cancel: project.scan(progress, cancel), "กำลังสแกน…", self._scanned)

    def _scanned(self, scan):
        self.scan = scan
        self.stats_dirty = True
        self.refresh()
        self.scan_changed.emit(scan)

    def start_check(self):
        if self.project is None or self.scan is None:
            return
        project, scan = self.project, self.scan
        rels = list(scan.images) if self.detect else [r for c in project.classes for r in scan.files.get(c, [])]
        source = project.source_root

        def work(progress, cancel):
            bad = check_images(source, rels, progress=progress, cancel=cancel)
            project.save_bad_images(bad)
            return bad

        self._run_task(work, "กำลังตรวจไฟล์…", self._checked)

    def _checked(self, bad):
        self.refresh()
        self.scan_changed.emit(self.scan)
        if bad:
            QMessageBox.warning(self, "ตรวจไฟล์ภาพ", f"พบไฟล์ที่เปิดไม่ได้ {len(bad)} ไฟล์ (แสดงในรายการปัญหา)\n"
                                "ไฟล์เหล่านี้จะถูกตัดออกเมื่อสร้าง split ใหม่")
        else:
            set_level(self.progress_text, "ตรวจแล้ว ไม่พบไฟล์เสีย", "ok")

    def busy(self) -> bool:
        return self.task is not None

    def shutdown(self):
        self._stop_task()
