"""Train page: runs list, new run (model + hyper-parameters + VRAM check), live monitor and controls.

Training runs in its own process (``python -m aitawan_trainer start <run>``, detached): closing the GUI does not
stop it, and the monitor only reads the run folder (status.json, train_log.jsonl).
"""

from __future__ import annotations

import html
import json
import os
import signal
import time
from contextlib import contextmanager
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from aitawan_dataset.class_folders import ClassFolderProject
from aitawan_trainer.engine.control import send_file_command
from aitawan_trainer.gui import logic
from aitawan_trainer.gui.widgets import (
    ImageView,
    LineChart,
    last_dir,
    level_html,
    muted,
    primary,
    remember_dir,
    reveal_in_explorer,
    set_level,
    set_pill,
    title,
)
from aitawan_trainer.model_export import copy_export, export_best
from aitawan_trainer.protocol.run import RunDir, effective_state, list_runs, pid_alive


class TrainPage(QWidget):
    open_results = Signal(str)       # run id
    state_changed = Signal()         # form edited (autosave)
    model_exported = Signal(str)     # path of model.json

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project: ClassFolderProject | None = None
        self.run: RunDir | None = None
        self.monitor: logic.RunMonitor | None = None
        self.fields: dict[tuple[str, ...], QWidget] = {}
        self.probe_proc: QProcess | None = None
        self.probe_out = ""
        self.pending_cfg = None
        self._failure_shown: set[str] = set()
        self._export_dest: dict[str, tuple[Path, float]] = {}
        self._launching: dict[str, tuple[float, str]] = {}
        self._filling = 0

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split)
        split.setChildrenCollapsible(False)
        left = self._build_left()
        left.setMinimumWidth(330)
        split.addWidget(left)
        mon = self._build_monitor()
        mon.setMinimumWidth(360)
        split.addWidget(mon)
        split.setSizes([560, 840])

        self._apply_task()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(800)
        self.runs_timer = QTimer(self)
        self.runs_timer.timeout.connect(self.refresh_runs)
        self.runs_timer.start(3000)

    # ------------------------------------------------------------------ layout
    def _build_left(self) -> QWidget:
        """Runs (top) and New run (bottom) in a vertical splitter; the New run buttons stay visible and the
        form scrolls, so everything is reachable in a small window."""
        split = QSplitter(Qt.Orientation.Vertical)
        split.setChildrenCollapsible(False)

        runs_w = QWidget()
        rv = QVBoxLayout(runs_w)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(title(QLabel("Runs")))
        self.runs = QTableWidget(0, 5)
        self.runs.setHorizontalHeaderLabels(["Run", "Model", "Split", "สถานะ", "Best (val)"])
        self.runs.verticalHeader().setVisible(False)
        self.runs.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.runs.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.runs.itemSelectionChanged.connect(self._run_selected)
        self.runs.setMinimumHeight(70)
        rv.addWidget(self.runs, 1)
        split.addWidget(runs_w)

        new_w = QWidget()
        v = QVBoxLayout(new_w)
        v.setContentsMargins(0, 6, 0, 0)
        v.addWidget(title(QLabel("New run")))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(110)
        form_w = QWidget()
        fv = QVBoxLayout(form_w)
        fv.setContentsMargins(0, 0, 6, 0)
        top = QGroupBox("ข้อมูลและ model")
        tf = QFormLayout(top)
        self.split_combo = QComboBox()
        self.split_combo.currentIndexChanged.connect(lambda _i: self._changed())
        tf.addRow("Split", self.split_combo)
        self.task = "classify"
        self.model_combo = QComboBox()
        self._fill_models()
        self.model_combo.currentIndexChanged.connect(self._model_changed)
        tf.addRow("Model", self.model_combo)
        # DINOv2 only: which parts of the pretrained model learn (model.mode / model.k)
        self.mode_combo = QComboBox()
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.k_spin = QSpinBox()
        self.k_spin.setRange(1, 23)
        self.k_spin.setPrefix("k = ")
        self.k_spin.setToolTip("จำนวน block สุดท้ายที่ train (ที่เหลือใช้ค่าจาก pretrained ไม่เปลี่ยน)")
        self.k_spin.valueChanged.connect(lambda _v: self._load_defaults())
        mrow = QHBoxLayout()
        mrow.addWidget(self.mode_combo, 1)
        mrow.addWidget(self.k_spin)
        self.mode_label = QLabel("วิธี train")
        self.mode_widget = QWidget()
        self.mode_widget.setLayout(mrow)
        mrow.setContentsMargins(0, 0, 0, 0)
        tf.addRow(self.mode_label, self.mode_widget)
        self._update_modes()
        self.preset_combo = QComboBox()
        for key, text in (("fast", "Fast (10 epoch)"), ("balanced", "Balanced (30 epoch)"),
                          ("accurate", "Accurate (60 epoch)")):
            self.preset_combo.addItem(text, key)
        self.preset_combo.setCurrentIndex(1)
        self.preset_combo.currentIndexChanged.connect(self._load_defaults)
        tf.addRow("Preset", self.preset_combo)
        self.aug_combo = QComboBox()
        for key, text in logic.AUGMENT_PRESET_CHOICES:
            self.aug_combo.addItem(text, key)
        self.aug_combo.setCurrentIndex(1)
        self.aug_combo.currentIndexChanged.connect(self._augment_preset_changed)
        b_prev = QPushButton("ดูตัวอย่าง")
        b_prev.setToolTip("แสดงภาพจาก split หลังผ่าน augmentation ด้วยค่าปัจจุบัน")
        b_prev.clicked.connect(self._preview_augment)
        arow = QHBoxLayout()
        arow.addWidget(self.aug_combo, 1)
        arow.addWidget(b_prev)
        tf.addRow("Augmentation", arow)
        self.advanced = QCheckBox("Advanced config (แก้ hyperparameter และ augmentation ละเอียด)")
        self.advanced.toggled.connect(self._toggle_advanced)
        tf.addRow("", self.advanced)
        fv.addWidget(top)

        self.adv_box = QWidget()
        av = QVBoxLayout(self.adv_box)
        av.setContentsMargins(0, 0, 0, 0)
        groups: dict[str, QFormLayout] = {}
        self.field_labels: dict[tuple[str, ...], QLabel] = {}
        for f in logic.HYPERPARAMETERS + logic.AUGMENT_FIELDS + logic.DETECT_AUGMENT_FIELDS:
            if f.group not in groups:
                box = QGroupBox(f.group)
                groups[f.group] = QFormLayout(box)
                av.addWidget(box)
            widget = self._make_field(f)
            widget.setToolTip(f.help)
            lab = QLabel(f.label)
            lab.setToolTip(f.help)
            groups[f.group].addRow(lab, widget)
            self.fields[f.path] = widget
            self.field_labels[f.path] = lab
            self._connect_field(f, widget)
        self.adv_box.setVisible(False)
        fv.addWidget(self.adv_box)
        fv.addStretch(1)
        scroll.setWidget(form_w)
        v.addWidget(scroll, 1)

        self.advice = QLabel("")
        self.advice.setWordWrap(True)
        self.advice.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.advice.setMaximumHeight(160)
        v.addWidget(self.advice)
        row = QHBoxLayout()
        self.b_probe = QPushButton("ตรวจ VRAM")
        self.b_probe.clicked.connect(lambda: self._start_probe(start_after=False))
        self.b_apply = QPushButton("ใช้ค่าที่แนะนำ")
        self.b_apply.setVisible(False)
        self.b_apply.clicked.connect(self._apply_suggestion)
        self.b_start = primary(QPushButton("เริ่ม train"))
        self.b_start.clicked.connect(lambda: self._start_probe(start_after=True))
        row.addWidget(self.b_probe)
        row.addWidget(self.b_apply)
        row.addStretch(1)
        row.addWidget(self.b_start)
        v.addLayout(row)
        split.addWidget(new_w)
        split.setSizes([180, 520])
        self._suggestion = None
        return split

    def _connect_field(self, f: logic.Field_, w: QWidget) -> None:
        is_aug = f.path[0] == "augment"

        def changed(*_):
            if is_aug and not self._filling:
                self.aug_combo.blockSignals(True)
                self.aug_combo.setCurrentIndex(self.aug_combo.findData("custom"))
                self.aug_combo.blockSignals(False)
            self._changed()

        if isinstance(w, (QSpinBox, QDoubleSpinBox)):
            w.valueChanged.connect(changed)
        elif isinstance(w, QComboBox):
            w.currentIndexChanged.connect(changed)
        elif isinstance(w, QCheckBox):
            w.toggled.connect(changed)

    def _toggle_advanced(self, on: bool):
        self.adv_box.setVisible(on)
        self._changed()

    def _augment_preset_changed(self, *_):
        key = self.aug_combo.currentData()
        if key == "custom":
            self.advanced.setChecked(True)
        elif key:
            with self._quiet():
                self._set_values(logic.augment_values(key, self.task))
        self._changed()

    def _changed(self):
        if not self._filling:
            self.state_changed.emit()

    def _make_field(self, f: logic.Field_) -> QWidget:
        if f.kind == "int":
            w = QSpinBox()
            w.setRange(int(f.minimum), int(f.maximum))
            w.setSingleStep(int(f.step or 1))
            return w
        if f.kind == "float":
            w = QDoubleSpinBox()
            w.setDecimals(f.decimals)
            w.setRange(float(f.minimum), float(f.maximum))
            w.setSingleStep(float(f.step or 0.1))
            return w
        if f.kind == "choice":
            w = QComboBox()
            w.addItems(list(f.choices))
            return w
        return QCheckBox()

    def _build_monitor(self) -> QWidget:
        outer = QScrollArea()
        outer.setWidgetResizable(True)
        w = QWidget()
        outer.setWidget(w)
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 0, 4, 0)
        v.setSpacing(8)

        card = QWidget()
        card.setObjectName("statusCard")
        card.setStyleSheet("#statusCard { background: #1E272C; border: 1px solid #2C3840; border-radius: 10px; }")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(14, 12, 14, 12)
        head = QHBoxLayout()
        self.run_title = title(QLabel("เลือก run ทางซ้าย"))
        self.run_title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        head.addWidget(self.run_title, 1)
        self.state_label = QLabel("")
        head.addWidget(self.state_label)
        cv.addLayout(head)
        self.run_sub = muted(QLabel(""))
        cv.addWidget(self.run_sub)
        self.headline = QLabel("")
        self.headline.setStyleSheet("font-size: 18px; font-weight: 600; padding: 4px 0;")
        self.headline.setWordWrap(True)
        cv.addWidget(self.headline)
        self.epoch_bar = self._bar()
        cv.addWidget(self.epoch_bar)
        self.total_bar = self._bar(thin=True)
        cv.addWidget(self.total_bar)
        self.failure = QLabel("")
        self.failure.setWordWrap(True)
        self.failure.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.failure.setVisible(False)
        cv.addWidget(self.failure)
        v.addWidget(card)

        tiles = QGridLayout()
        tiles.setSpacing(8)
        self.tiles: dict[str, QLabel] = {}
        for i, (key, text) in enumerate(logic.TILE_LABELS):
            box = QWidget()
            box.setObjectName("tile")
            box.setStyleSheet("#tile { background: #1E272C; border: 1px solid #2C3840; border-radius: 8px; }")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(10, 6, 10, 6)
            bl.setSpacing(0)
            bl.addWidget(muted(QLabel(text)))
            val = QLabel("-")
            val.setStyleSheet("font-size: 17px; font-family: Consolas, monospace; background: transparent;")
            val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            bl.addWidget(val)
            tiles.addWidget(box, i // 5, i % 5)
            self.tiles[key] = val
        v.addLayout(tiles)

        btns = QHBoxLayout()
        self.b_pause = QPushButton("⏸ Pause")
        self.b_pause.clicked.connect(lambda: self._command("pause"))
        self.b_continue = QPushButton("▶ ทำงานต่อ")
        self.b_continue.clicked.connect(lambda: self._command("resume"))
        self.b_stop = QPushButton("■ Stop")
        self.b_stop.clicked.connect(self._stop)
        self.b_save = QPushButton("บันทึก checkpoint")
        self.b_save.clicked.connect(lambda: self._command("save_now"))
        self.b_export = QPushButton("Export model…")
        self.b_export.setToolTip("เลือกโฟลเดอร์ที่จะเก็บ model\nระหว่าง train: ใช้ weights ปัจจุบัน (train ต่อไม่หยุด)\n"
                                 "หลัง train: ใช้ best model · ทดสอบได้ที่หน้า Predict")
        self.b_export.clicked.connect(self._export)
        self.b_resume = primary(QPushButton("Resume"))
        self.b_resume.clicked.connect(self._resume)
        self.b_more = QPushButton("Train more…")
        self.b_more.clicked.connect(self._train_more)
        self.b_results = QPushButton("ดูผล")
        self.b_results.clicked.connect(lambda: self.run and self.open_results.emit(self.run.run_id))
        self.b_folder = QPushButton("เปิดโฟลเดอร์ run")
        self.b_folder.clicked.connect(lambda: self.run and reveal_in_explorer(self.run.run_json))
        for group in ((self.b_pause, self.b_continue, self.b_stop), (self.b_save, self.b_export),
                      (self.b_resume, self.b_more, self.b_results, self.b_folder)):
            for b in group:
                btns.addWidget(b)
            btns.addSpacing(14)
        btns.addStretch(1)
        v.addLayout(btns)

        charts = QHBoxLayout()
        self.loss_chart = LineChart("Loss (train)")
        self.metric_chart = LineChart("val macro-F1")
        charts.addWidget(self.loss_chart)
        charts.addWidget(self.metric_chart)
        v.addLayout(charts, 2)
        v.addWidget(muted(QLabel("บันทึกการทำงาน (loss ทุก ~10 วินาที)")))
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(140)
        self.log.setStyleSheet("font-family: Consolas, monospace; font-size: 12px;")
        v.addWidget(self.log, 1)
        self._update_buttons("")
        return outer

    @staticmethod
    def _bar(thin: bool = False) -> QProgressBar:
        bar = QProgressBar()
        bar.setRange(0, 1000)
        bar.setTextVisible(True)
        h = 16 if thin else 26
        bar.setStyleSheet(f"QProgressBar {{ height: {h}px; border-radius: 6px; background: #263238; "
                          f"color: #ECEFF1; text-align: center; font-size: {11 if thin else 13}px; }}"
                          "QProgressBar::chunk { background: " + ("#546E7A" if thin else "#00BCD4") +
                          "; border-radius: 6px; }")
        return bar

    @staticmethod
    def _set_bar(bar: QProgressBar, pct: float | None, text: str) -> None:
        if pct is None:
            bar.setRange(0, 0)                  # busy animation: working, amount unknown
            bar.setFormat(text or "กำลังทำงาน…")
        else:
            bar.setRange(0, 1000)
            bar.setValue(int(pct * 10))
            bar.setFormat(f"{pct:.1f}%   {text}" if text else f"{pct:.1f}%")

    # ------------------------------------------------------------------ project
    def _fill_models(self):
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for arch, text in logic.model_choices(self.task):
            self.model_combo.addItem(text, arch)
        default = "yolov4-tiny" if self.task == "detect" else "resnet18"
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(default)))
        self.model_combo.blockSignals(False)

    def _update_modes(self, mode: str | None = None, k: int | None = None):
        """Fill the 'how to train' row for the selected model (DINOv2); hidden for the other models."""
        arch = self._arch()
        choices = logic.mode_choices(arch)
        current = mode or self._mode()
        self.mode_combo.blockSignals(True)
        self.k_spin.blockSignals(True)
        try:
            self.mode_combo.clear()
            for key, text in choices:
                self.mode_combo.addItem(text, key)
            idx = self.mode_combo.findData(current)
            self.mode_combo.setCurrentIndex(idx if idx >= 0 else 0)
            depth = logic.ARCHS.get(arch, {}).get("depth", 12)
            self.k_spin.setRange(1, max(1, depth - 1))
            self.k_spin.setValue(k or max(1, depth // 4))
        finally:
            self.mode_combo.blockSignals(False)
            self.k_spin.blockSignals(False)
        self.mode_label.setVisible(bool(choices))
        self.mode_widget.setVisible(bool(choices))
        self.k_spin.setVisible(self._mode() == "finetune_last_k")

    def _mode(self) -> str | None:
        if not hasattr(self, "mode_combo") or self.mode_combo.count() == 0:
            return None
        return self.mode_combo.currentData()

    def _k(self) -> int | None:
        return self.k_spin.value() if self._mode() == "finetune_last_k" else None

    def _model_changed(self, *_):
        self._update_modes()
        self._load_defaults()

    def _mode_changed(self, *_):
        self.k_spin.setVisible(self._mode() == "finetune_last_k")
        self._load_defaults()

    def _apply_task(self):
        """Show the augmentation fields of the task and its models."""
        self._fill_models()
        self._update_modes()
        used = {f.path for f in logic.HYPERPARAMETERS + logic.fields_for(self.task)}
        for path, w in self.fields.items():
            w.setVisible(path in used)
            self.field_labels[path].setVisible(path in used)

    def set_project(self, project: ClassFolderProject | None, state: dict | None = None):
        self.project = project
        task = logic.task_of(project) if project is not None else "classify"
        if task != self.task or self.model_combo.count() == 0:
            self.task = task
            self._apply_task()
        self.run = None
        self.monitor = None
        self.loss_chart.clear()
        self.metric_chart.clear()
        self.log.clear()
        self.run_title.setText("เลือก run ทางซ้าย")
        self.run_sub.setText("")
        self.headline.setText("")
        self.failure.setVisible(False)
        self.refresh_splits()
        self.refresh_runs()
        self._load_defaults()
        if state:
            self.restore_state(state)

    def refresh_splits(self):
        if self.project is None:
            return
        cur = self.split_combo.currentText()
        self.split_combo.clear()
        names = logic.list_splits(self.project)
        self.split_combo.addItems(names)
        if cur in names:
            self.split_combo.setCurrentText(cur)
        elif names:
            self.split_combo.setCurrentIndex(len(names) - 1)

    def refresh_runs(self):
        if self.project is None:
            return
        runs = list_runs(self.project.root)
        selected = self.run.run_id if self.run else None
        self.runs.blockSignals(True)
        self.runs.setRowCount(len(runs))
        for r, info in enumerate(reversed(runs)):
            best = info.get("best")
            vals = [info["run_id"], info.get("arch") or "", info.get("split") or "",
                    logic.STATE_TH.get(info["state"], info["state"]),
                    f"{best['value']:.4f}" if best else "-"]
            for c, text in enumerate(vals):
                self.runs.setItem(r, c, QTableWidgetItem(text))
            if info["run_id"] == selected:
                self.runs.selectRow(r)
        self.runs.resizeColumnsToContents()
        self.runs.blockSignals(False)

    # ------------------------------------------------------------------ form
    def _load_defaults(self, *_):
        """Model or preset changed: reload the preset values (augmentation keeps the user's choice)."""
        if self._filling:
            return
        aug = self._augment_preset()
        keep_aug = self._form_values_for("augment") if aug == "custom" else logic.augment_values(aug, self.task)
        arch = self._arch()
        split = self.split_combo.currentText() or "split_v1"
        cfg = logic.default_config(arch, split, self._level(), mode=self._mode(), k=self._k())
        with self._quiet():
            self._fill_form(cfg)
            self._set_values(keep_aug)
        self.advice.setText("")
        self.b_apply.setVisible(False)
        self._changed()

    def _arch(self) -> str:
        arch = self.model_combo.currentData()
        if isinstance(arch, str) and arch:
            return arch
        return "yolov4-tiny" if self.task == "detect" else "resnet18"

    def _level(self) -> str:
        level = self.preset_combo.currentData()
        return level if level in ("fast", "balanced", "accurate") else "balanced"

    def _augment_preset(self) -> str:
        key = self.aug_combo.currentData()
        return key if isinstance(key, str) and key else "light"

    def _fill_form(self, cfg):
        data = cfg.to_json_dict()
        self._set_values({path: logic.get_path(data, path) for path in self.fields})

    def _set_values(self, values: dict) -> None:
        for path, value in values.items():
            w = self.fields.get(path)
            if w is None:
                continue
            try:
                if isinstance(w, QSpinBox):
                    w.setValue(int(value))
                elif isinstance(w, QDoubleSpinBox):
                    w.setValue(float(value))
                elif isinstance(w, QComboBox):
                    w.setCurrentText(str(value))
                elif isinstance(w, QCheckBox):
                    w.setChecked(bool(value))
            except (TypeError, ValueError):
                continue

    def _form_values(self) -> dict:
        out = {}
        for path, w in self.fields.items():
            if isinstance(w, QSpinBox):
                out[path] = w.value()
            elif isinstance(w, QDoubleSpinBox):
                out[path] = w.value()
            elif isinstance(w, QComboBox):
                out[path] = w.currentText()
            elif isinstance(w, QCheckBox):
                out[path] = w.isChecked()
        return out

    def _form_values_for(self, group: str) -> dict:
        return {k: v for k, v in self._form_values().items() if k[0] == group}

    def _current_config(self):
        split = self.split_combo.currentText()
        if not split:
            raise ValueError("ยังไม่มี split - ไปที่หน้า Split แล้วกด 'สร้าง split' ก่อน")
        arch = self._arch()
        base = logic.default_config(arch, split, self._level(), mode=self._mode(), k=self._k())
        values = self._form_values()
        values[("augment", "preset")] = self._augment_preset()
        return logic.config_with(base, values, arch=arch, split=split)

    # ------------------------------------------------------------------ autosave
    def form_state(self) -> dict:
        return {"arch": self._arch(), "mode": self._mode(), "k": self._k(), "level": self._level(),
                "augment_preset": self._augment_preset(),
                "split": self.split_combo.currentText(), "advanced": self.advanced.isChecked(),
                "values": logic.form_to_json(self._form_values())}

    def restore_state(self, state: dict) -> None:
        if not state:
            return
        combos = (self.model_combo, self.preset_combo, self.aug_combo, self.split_combo)
        with self._quiet():
            for c in combos:
                c.blockSignals(True)
            try:
                for combo, key in ((self.model_combo, "arch"), (self.preset_combo, "level"),
                                   (self.aug_combo, "augment_preset")):
                    idx = combo.findData(state.get(key))
                    if idx >= 0:
                        combo.setCurrentIndex(idx)
                if state.get("split"):
                    idx = self.split_combo.findText(state["split"])
                    if idx >= 0:
                        self.split_combo.setCurrentIndex(idx)
                self._update_modes(state.get("mode"), state.get("k"))
                self._fill_form(logic.default_config(self._arch(), "s", self._level(), self._augment_preset()
                                                     if self._augment_preset() != "custom" else "light",
                                                     mode=self._mode(), k=self._k()))
                self._set_values(logic.form_from_json(state.get("values", {})))
                self.advanced.setChecked(bool(state.get("advanced")))
            finally:
                for c in combos:
                    c.blockSignals(False)

    @contextmanager
    def _quiet(self):
        """Programmatic form changes: no autosave, no switch of the augmentation preset to 'custom'."""
        self._filling += 1
        try:
            yield
        finally:
            self._filling -= 1

    # ------------------------------------------------------------------ augmentation preview
    def _preview_augment(self):
        if self.project is None:
            return
        paths = logic.split_images(self.project, self.split_combo.currentText(), "train", 500)
        if not paths:
            QMessageBox.information(self, "ตัวอย่าง augmentation", "ยังไม่มี split - สร้าง split ก่อน")
            return
        try:
            cfg = self._current_config()
        except ValueError as exc:
            QMessageBox.critical(self, "ค่าไม่ถูกต้อง", str(exc))
            return
        AugmentPreview(paths, cfg.augment.model_dump(), min(cfg.input.size, 256), self).exec()

    # ------------------------------------------------------------------ VRAM probe
    def _start_probe(self, start_after: bool):
        if self.project is None:
            return
        try:
            cfg = self._current_config()
        except ValueError as exc:
            self.advice.setText(level_html("error", str(exc)).replace("\n", "<br>"))
            QMessageBox.critical(self, "ค่าไม่ถูกต้อง", str(exc))
            return
        self.pending_cfg = cfg if start_after else None
        cfg_path = self.project.root / ".studio" / "probe-config.json"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(cfg.to_json_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        program, args = logic.trainer_command("probe", str(self.project.root), "--config", str(cfg_path))
        self.probe_out = ""
        self.probe_bytes = b""
        self.probe_proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        for k, val in logic.process_environment().items():
            env.insert(k, val)
        self.probe_proc.setProcessEnvironment(env)
        self.probe_proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.probe_proc.readyReadStandardOutput.connect(self._probe_read)
        self.probe_proc.finished.connect(self._probe_done)
        self.probe_proc.errorOccurred.connect(self._probe_error)
        self.advice.setText("กำลังตรวจ VRAM โดยลอง train จริง 2 step… (ครั้งแรกอาจใช้เวลาครึ่งนาที)")
        self.b_probe.setEnabled(False)
        self.b_start.setEnabled(False)
        self.probe_proc.start(program, args)

    def _probe_read(self):
        self.probe_bytes += bytes(self.probe_proc.readAllStandardOutput())

    def _probe_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.b_probe.setEnabled(True)
            self.b_start.setEnabled(True)
            self.pending_cfg = None
            QMessageBox.critical(self, "ตรวจ VRAM ไม่สำเร็จ", "เริ่ม process ของ trainer ไม่ได้")

    def _probe_done(self, code: int, _status=None):
        self.b_probe.setEnabled(True)
        self.b_start.setEnabled(True)
        self.probe_out = self.probe_bytes.decode("utf-8", errors="replace")
        result = None
        for line in reversed(self.probe_out.strip().splitlines()):
            if line.startswith("{"):
                try:
                    result = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
        if result is None:
            self.advice.setText(level_html("error", "ตรวจ VRAM ไม่สำเร็จ (ดูรายละเอียดในหน้าต่างข้อความ)"))
            QMessageBox.critical(self, "ตรวจ VRAM ไม่สำเร็จ", f"exit code {code}\n\n{self.probe_out[-3000:]}")
            self.pending_cfg = None
            return
        adv = logic.vram_advice(result)
        head = level_html("ok" if adv.ok else "error", adv.title)
        self.advice.setText(f"<b>{head}</b><br>" + "<br>".join(html.escape(x) for x in adv.lines))
        self._suggestion = adv.suggestion
        self.b_apply.setVisible(adv.suggestion is not None)
        if not adv.ok:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("ตรวจก่อน train ไม่ผ่าน")
            box.setText(adv.title)
            box.setInformativeText("\n".join(adv.lines))
            apply_btn = box.addButton("ใช้ค่าที่แนะนำ", QMessageBox.ButtonRole.AcceptRole) if adv.suggestion else None
            box.addButton("ปิด", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if apply_btn is not None and box.clickedButton() == apply_btn:
                self._apply_suggestion()
            self.pending_cfg = None
            return
        if self.pending_cfg is not None:
            cfg, self.pending_cfg = self.pending_cfg, None
            self._launch(cfg)

    def _apply_suggestion(self):
        if not self._suggestion:
            return
        if "precision" in self._suggestion:
            self.fields[("precision",)].setCurrentText(self._suggestion["precision"])
        if "batch" in self._suggestion:
            self.fields[("batch", "size")].setValue(self._suggestion["batch"])
            self.fields[("batch", "accumulate")].setValue(self._suggestion["accumulate"])
        self.b_apply.setVisible(False)
        self.advice.setText("ใช้ค่าที่แนะนำแล้ว กด 'ตรวจ VRAM' อีกครั้งเพื่อยืนยัน หรือ 'เริ่ม train'")

    # ------------------------------------------------------------------ processes
    def _detached(self, run: RunDir, *args: str) -> bool:
        """Start the trainer independent of the GUI; its console output goes to runs/<id>/logs/console.txt."""
        program, argv = logic.trainer_command(*args)
        run.logs.mkdir(parents=True, exist_ok=True)
        log = str(run.logs / "console.txt")
        proc = QProcess()
        proc.setProgram(program)
        proc.setArguments(argv)
        proc.setWorkingDirectory(str(self.project.root))
        proc.setStandardOutputFile(log, QProcess.OpenModeFlag.Append)
        proc.setStandardErrorFile(log, QProcess.OpenModeFlag.Append)
        env = QProcessEnvironment.systemEnvironment()
        for k, val in logic.process_environment().items():
            env.insert(k, val)
        proc.setProcessEnvironment(env)
        r = proc.startDetached()
        ok = bool(r[0]) if isinstance(r, tuple) else bool(r)
        if not ok:
            QMessageBox.critical(self, "เริ่ม process ไม่ได้", f"{program} {' '.join(argv)}")
        return ok

    def _launch(self, cfg):
        try:
            run = logic.prepare_run(self.project, cfg)
        except (ValueError, OSError) as exc:
            self.advice.setText(level_html("error", str(exc)))
            QMessageBox.critical(self, "เริ่ม train ไม่ได้", str(exc))
            return
        if self._start_process(run, "start", str(run.root)):
            self._select_run(run)
            self.refresh_runs()

    def _resume(self):
        if self.run:
            self._failure_shown.discard(self.run.run_id)
            self._start_process(self.run, "resume", str(self.run.root))

    def _start_process(self, run: RunDir, *args: str) -> bool:
        """Launch and block Resume / Train more until the trainer reports (no double start)."""
        state = effective_state(run.read_status())
        if self._detached(run, *args):
            self._launching[run.run_id] = (time.monotonic(), state)
            self._update_buttons(state)
            return True
        return False

    def _is_launching(self, state: str) -> bool:
        if not self.run or self.run.run_id not in self._launching:
            return False
        t0, before = self._launching[self.run.run_id]
        if state != before or time.monotonic() - t0 > 60:
            del self._launching[self.run.run_id]
            return False
        return True

    def _train_more(self):
        if not self.run:
            return
        epochs = self.run.load_config().schedule.epochs
        n, ok = QInputDialog.getInt(self, "Train more", "จำนวน epoch ทั้งหมดใหม่", epochs + 10, epochs + 1, 100000)
        if ok:
            self._start_process(self.run, "train-more", str(self.run.root), "--epochs", str(n))

    def _command(self, cmd: str):
        if self.run:
            try:
                send_file_command(self.run.control_json, cmd)
            except OSError as exc:
                QMessageBox.warning(self, "ส่งคำสั่งไม่ได้", f"{exc}\nลองกดอีกครั้ง")
                return
            self.log.appendPlainText(f"ส่งคำสั่ง '{cmd}' แล้ว (มีผลหลังจบ step ปัจจุบัน)")

    def _export(self):
        if not self.run:
            return
        dest = QFileDialog.getExistingDirectory(self, "เลือกโฟลเดอร์ที่จะเก็บ model",
                                                last_dir("export", str(self.run.root / "exports")))
        if not dest:
            return
        remember_dir("export", dest)
        state = effective_state(self.run.read_status())
        if state in ("running", "paused"):
            self._export_dest[self.run.run_id] = (Path(dest), time.time() - 2)
            self._command("export")
            self.log.appendPlainText(f"จะ export weights ปัจจุบันหลังจบ step นี้ แล้วคัดลอกไปที่ {dest}")
            return
        try:
            final = copy_export(export_best(self.run), Path(dest), self.run.run_id)
        except (OSError, ValueError) as exc:
            self.log.appendPlainText(f"[ERROR] export ไม่สำเร็จ: {exc}")
            QMessageBox.critical(self, "Export ไม่สำเร็จ", str(exc))
            return
        self._exported(final)

    def _exported(self, folder: Path):
        self.log.appendPlainText(f"export model แล้ว: {folder} (เลือกใช้ได้ที่หน้า Predict)")
        self.model_exported.emit(str(folder / "model.json"))

    def _stop(self):
        if not self.run:
            return
        status = self.run.read_status()
        if effective_state(status) == "preparing":
            ans = QMessageBox.question(self, "Stop", "ยกเลิกระหว่างเตรียม? (ยังไม่ได้เริ่ม train ใน process นี้)")
            if ans == QMessageBox.StandardButton.Yes:
                self._cancel_preparing(status)
            return
        ans = QMessageBox.question(self, "Stop", "หยุด train? ระบบบันทึก checkpoint ก่อนหยุด และ Resume ต่อได้ภายหลัง")
        if ans == QMessageBox.StandardButton.Yes:
            self._command("stop")

    def _cancel_preparing(self, status: dict):
        """The trainer does not read commands before training starts: end its process instead."""
        pid = status.get("pid")
        try:
            if pid and pid_alive(pid):
                os.kill(int(pid), signal.SIGTERM)          # TerminateProcess on Windows
        except OSError as exc:
            QMessageBox.critical(self, "Stop", f"หยุด process ไม่ได้: {exc}")
            return
        has_ckpt = (self.run.checkpoints / "last.pt").is_file()
        self.run.write_status(state="stopped" if has_ckpt else "failed", pid=None,
                              message=None if has_ckpt else "ยกเลิกโดยผู้ใช้ก่อนเริ่ม train")
        self.log.appendPlainText("ยกเลิกระหว่างเตรียมแล้ว")

    # ------------------------------------------------------------------ monitor
    def _run_selected(self):
        rows = self.runs.selectionModel().selectedRows()
        if not rows or self.project is None:
            return
        run_id = self.runs.item(rows[0].row(), 0).text()
        if self.run and self.run.run_id == run_id:
            return
        self._select_run(RunDir(self.project.root / "runs" / run_id))

    def _select_run(self, run: RunDir):
        self.run = run
        self.monitor = logic.RunMonitor(run)
        self.loss_chart.clear()
        self.metric_chart.clear()
        self.log.clear()
        cfg = run.load_config()
        self.run_title.setText(run.run_id)
        self.run_sub.setText(f"{logic.ARCHS.get(cfg.model.arch, {}).get('name', cfg.model.arch)} · split {cfg.split} · "
                             f"batch {cfg.batch.size}×{cfg.batch.accumulate} · ภาพ {cfg.input.size} px · "
                             f"{cfg.precision} · {cfg.device} · augmentation {cfg.augment.preset}")
        self.metric_chart.title = f"val {cfg.eval.metric}"
        self._poll()

    def _poll(self):
        if self.run is None or self.monitor is None or not self.run.run_json.is_file():
            return
        lines, events = self.monitor.poll()
        for line in lines:
            self.log.appendPlainText(line)
        m = self.monitor
        if any(e.get("type") == "step" for e in events):
            self.loss_chart.set_series("step", "#4FC3F7", m.loss_pts[-2000:])
        if any(e.get("type") == "epoch_end" for e in events) and m.avg_pts and m.spe:
            self.loss_chart.set_series("เฉลี่ย epoch", "#FFB300", [(ep * m.spe, v) for ep, v in m.avg_pts])
        if any(e.get("type") == "eval" for e in events):
            self.metric_chart.marker = m.best_pt
            self.metric_chart.set_series("val", "#26C6DA", m.metric_pts)
        for ev in events:
            pending = self._export_dest.get(self.run.run_id)
            if pending is None:
                continue
            dest, asked = pending
            ts = logic._ts(ev.get("t")) or 0.0
            if ts < asked:                                    # an older export in the log history
                continue
            if ev.get("type") == "warning" and ev.get("code") == "EXPORT_FAILED":
                self._export_dest.pop(self.run.run_id, None)
            elif ev.get("type") == "export":
                self._export_dest.pop(self.run.run_id, None)
                try:
                    self._exported(copy_export(Path(ev["path"]), dest, self.run.run_id))
                except (OSError, KeyError) as exc:
                    self.log.appendPlainText(f"[ERROR] คัดลอก model ไป {dest} ไม่สำเร็จ: {exc}")
        status = self.run.read_status()
        state = effective_state(status)
        view = m.view(status, state)
        if self._is_launching(state):
            view.headline, view.epoch_pct, view.total_pct = "กำลังเริ่ม process ของ trainer…", None, None
        set_pill(self.state_label, view.state_text, view.level)
        self.headline.setText(view.headline)
        self._set_bar(self.epoch_bar, view.epoch_pct, view.epoch_text)
        self._set_bar(self.total_bar, view.total_pct, view.total_text)
        for key, lab in self.tiles.items():
            lab.setText(view.tiles.get(key, "-"))
        self._update_buttons(state)
        msg = status.get("message") if state in ("failed", "interrupted") else None
        if state == "interrupted" and not msg:
            msg = "process ของ trainer หยุดไปโดยไม่ปกติ (ไฟดับ/ปิดเครื่อง/crash) - กด Resume เพื่อ train ต่อจาก checkpoint"
        if msg:
            set_level(self.failure, logic.friendly_failure(msg), "error")
        self.failure.setVisible(bool(msg))
        if state == "failed" and self.run.run_id not in self._failure_shown and status.get("message"):
            self._failure_shown.add(self.run.run_id)
            self.log.appendPlainText("[ล้มเหลว] " + status["message"])
            QMessageBox.critical(self, "train ล้มเหลว", logic.friendly_failure(status["message"]))

    def _update_buttons(self, state: str):
        has_ckpt = bool(self.run and (self.run.checkpoints / "last.pt").is_file())
        self.b_pause.setEnabled(state == "running")
        self.b_continue.setEnabled(state == "paused")
        launching = self._is_launching(state)
        self.b_stop.setEnabled(state in ("running", "paused", "preparing"))
        self.b_save.setEnabled(state == "running")
        self.b_resume.setEnabled(state in ("stopped", "interrupted", "failed") and has_ckpt and not launching)
        self.b_more.setEnabled(state == "completed" and not launching)
        has_best = bool(self.run and (self.run.checkpoints / "best.pt").is_file())
        self.b_export.setEnabled(state in ("running", "paused") or has_best)
        self.b_results.setEnabled(bool(self.run and (self.run.eval_dir / "test_report.json").is_file()))

    def select_run_id(self, run_id: str):
        if self.project is not None:
            run = RunDir(Path(self.project.root) / "runs" / run_id)
            if run.run_json.is_file():
                self._select_run(run)


class AugmentPreview(QDialog):
    """8 versions of one training image through the same augmentation code the trainer uses."""

    def __init__(self, paths: list[str], augment: dict, size: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ตัวอย่าง augmentation")
        self.paths, self.augment, self.img_size = paths, augment, size
        self.index = 0
        self.seed = 0
        v = QVBoxLayout(self)
        self.caption = muted(QLabel(""))
        v.addWidget(self.caption)
        grid = QGridLayout()
        self.cells = []
        for i in range(8):
            cell = ImageView()
            cell.setMinimumSize(180, 180)
            grid.addWidget(cell, i // 4, i % 4)
            self.cells.append(cell)
        v.addLayout(grid, 1)
        row = QHBoxLayout()
        b_img = QPushButton("ภาพอื่น")
        b_img.clicked.connect(self._next_image)
        b_again = QPushButton("สุ่มใหม่")
        b_again.clicked.connect(self._again)
        b_close = QPushButton("ปิด")
        b_close.clicked.connect(self.accept)
        row.addWidget(b_img)
        row.addWidget(b_again)
        row.addStretch(1)
        row.addWidget(b_close)
        v.addLayout(row)
        self.resize(900, 520)
        self._render()

    def _next_image(self):
        self.index = (self.index + 1) % len(self.paths)
        self._render()

    def _again(self):
        self.seed += 1
        self._render()

    def _render(self):
        from aitawan_trainer.augment import preview  # noqa: PLC0415

        path = self.paths[self.index]
        try:
            arrays = preview(path, self.img_size, self.augment, n=8, seed=self.seed)
        except Exception as exc:  # noqa: BLE001
            set_level(self.caption, f"เปิดภาพไม่ได้: {path} ({exc})", "error")
            return
        set_level(self.caption, f"{path}\nภาพแรก = ภาพเดิม (ย่อเป็น {self.img_size} px) · "
                  "อีก 7 ภาพ = ตัวอย่างที่ model จะเห็นตอน train", "info")
        for cell, arr in zip(self.cells, arrays, strict=False):
            h, w, _ = arr.shape
            buf = arr.tobytes()
            img = QImage(buf, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            cell.set_qimage(img)
