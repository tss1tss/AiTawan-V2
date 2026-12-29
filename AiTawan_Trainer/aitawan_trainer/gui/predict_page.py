"""Predict page (inference): browse images from anywhere, click one to predict it, or predict all.

One trainer process (``aitawan-train serve``) keeps the model loaded, so each image takes milliseconds after
the first load. The model can be the best weights of a run, an export, or any model.json chosen from disk.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from aitawan_dataset.class_folders import ClassFolderProject
from aitawan_dataset.format import IMAGE_EXTENSIONS
from aitawan_trainer.gui import logic
from aitawan_trainer.gui.widgets import (
    BoxImageView,
    ProbBars,
    ThumbGrid,
    class_color,
    last_dir,
    muted,
    primary,
    remember_dir,
    reveal_in_explorer,
    set_level,
    title,
)
from aitawan_trainer.model_export import list_models
from aitawan_trainer.protocol.run import ACTIVE_STATES, list_runs

CHUNK = 32
IMAGE_FILTER = "Images (" + " ".join(f"*{e}" for e in IMAGE_EXTENSIONS) + ")"


def list_images(folder: str) -> list[str]:
    out: list[str] = []
    for d, _dirs, files in os.walk(folder):
        out += [os.path.normpath(os.path.join(d, f)) for f in files
                if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS]
    return sorted(out, key=str.casefold)


class PredictPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.project: ClassFolderProject | None = None
        self.custom_models: list[str] = []
        self.paths: list[str] = []
        self.row_of: dict[str, int] = {}
        self.results: dict[str, dict] = {}
        self.proc: QProcess | None = None
        self.proc_key: tuple | None = None
        self.ready = False
        self.info: dict = {}
        self.buf = b""
        self.req_id = 0
        self.queue: list[str] = []            # paths waiting for "predict all"
        self.pending: dict[int, list[str]] = {}
        self.wanted: str | None = None          # the image the user clicked
        self.bulk: set[int] = set()             # request ids of "predict all"
        self.bulk_active = False
        self.bulk_done = 0
        self.failed_key: tuple | None = None
        self.load_error = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        top = QHBoxLayout()
        top.addWidget(title(QLabel("Predict")))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(420)
        self.model_combo.currentIndexChanged.connect(lambda _i: self._model_changed())
        top.addWidget(QLabel("Model:"))
        top.addWidget(self.model_combo, 1)
        b_model = QPushButton("เลือก model จากไฟล์…")
        b_model.setToolTip("model.json ที่ export ไว้ที่ไหนก็ได้")
        b_model.clicked.connect(self._pick_model)
        top.addWidget(b_model)
        self.device = QComboBox()
        self.device.addItem("อัตโนมัติ", "")
        self.device.addItem("GPU (cuda)", "cuda")
        self.device.addItem("CPU", "cpu")
        self.device.currentIndexChanged.connect(lambda _i: self._model_changed())
        top.addWidget(self.device)
        b_aimodel = QPushButton("ส่งออกไป AiTawan Platform…")
        b_aimodel.setToolTip("สร้างไฟล์ .aimodel (เข้ารหัส) ของ model ที่เลือก เพื่อใช้ในกล่อง model ของ AiTawan Platform")
        b_aimodel.clicked.connect(self._export_aimodel)
        top.addWidget(b_aimodel)
        root.addLayout(top)
        self.server_status = muted(QLabel("model ยังไม่ถูกโหลด (โหลดเมื่อ predict ครั้งแรก)"))
        root.addWidget(self.server_status)

        split = QSplitter(Qt.Orientation.Horizontal)
        left_w = QWidget()
        left = QVBoxLayout(left_w)
        left.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        b_files = QPushButton("เพิ่มภาพ…")
        b_files.clicked.connect(self._pick_files)
        b_dir = QPushButton("เพิ่มโฟลเดอร์…")
        b_dir.clicked.connect(self._pick_dir)
        b_clear = QPushButton("ล้าง")
        b_clear.clicked.connect(self._clear)
        for b in (b_files, b_dir, b_clear):
            row.addWidget(b)
        row.addStretch(1)
        self.b_all = primary(QPushButton("Predict ทั้งหมด"))
        self.b_all.clicked.connect(self._predict_all)
        self.b_stop = QPushButton("หยุด")
        self.b_stop.clicked.connect(self._stop_all)
        self.b_stop.setVisible(False)
        row.addWidget(self.b_stop)
        row.addWidget(self.b_all)
        left.addLayout(row)
        prow = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.count_label = muted(QLabel("ยังไม่มีภาพ · คลิกภาพเพื่อ predict ภาพนั้น"))
        prow.addWidget(self.count_label, 1)
        prow.addWidget(self.progress, 1)
        left.addLayout(prow)
        self.grid = ThumbGrid(140)
        self.grid.selectionModel().currentChanged.connect(lambda cur, _p: self._selected(cur.row()))
        left.addWidget(self.grid, 1)
        brow = QHBoxLayout()
        self.summary = muted(QLabel(""))
        self.summary.setWordWrap(True)
        brow.addWidget(self.summary, 1)
        self.b_csv = QPushButton("บันทึกผลเป็น CSV…")
        self.b_csv.clicked.connect(self._save_csv)
        self.b_csv.setEnabled(False)
        brow.addWidget(self.b_csv)
        left.addLayout(brow)
        split.addWidget(left_w)

        right_w = QWidget()
        right = QVBoxLayout(right_w)
        right.setContentsMargins(8, 0, 0, 0)
        self.name = QLabel("")
        self.name.setWordWrap(True)
        self.name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.name.setStyleSheet("font-family: Consolas, monospace; color: #B0BEC5;")
        right.addWidget(self.name)
        self.view = BoxImageView()
        right.addWidget(self.view, 1)
        crow = QHBoxLayout()
        self.conf_label = QLabel("ความมั่นใจขั้นต่ำ (detection)")
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.05, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setValue(0.25)
        self.conf_spin.valueChanged.connect(self._conf_changed)
        crow.addWidget(self.conf_label)
        crow.addWidget(self.conf_spin)
        crow.addStretch(1)
        right.addLayout(crow)
        self.conf_label.setVisible(False)
        self.conf_spin.setVisible(False)
        self.answer = QLabel("")
        self.answer.setStyleSheet("font-size: 22px; font-weight: 600;")
        right.addWidget(self.answer)
        self.bars = ProbBars(k=5)
        right.addWidget(self.bars)
        nav = QHBoxLayout()
        b_prev = QPushButton("‹ ก่อนหน้า")
        b_prev.clicked.connect(lambda: self._move(-1))
        b_next = QPushButton("ถัดไป ›")
        b_next.clicked.connect(lambda: self._move(1))
        b_reveal = QPushButton("เปิดตำแหน่งไฟล์")
        b_reveal.clicked.connect(lambda: self.wanted and reveal_in_explorer(self.wanted))
        nav.addWidget(b_prev)
        nav.addWidget(b_next)
        nav.addStretch(1)
        nav.addWidget(b_reveal)
        right.addLayout(nav)
        split.addWidget(right_w)
        split.setSizes([700, 560])
        root.addWidget(split, 1)

    # ------------------------------------------------------------------ models
    def set_project(self, project: ClassFolderProject | None):
        self._stop_server()
        self.project = project
        self.refresh()

    def set_custom_models(self, paths: list[str]) -> None:
        self.custom_models = [p for p in paths if p]         # kept even when a drive is not connected now
        self.refresh()

    def refresh(self, select: str | None = None):
        current = select or self.model_combo.currentData()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        if self.project is not None:
            for m in list_models(self.project.root):
                self.model_combo.addItem(m["label"], m["path"])
        for p in self.custom_models:
            if Path(p).is_file():
                self.model_combo.addItem(f"ไฟล์: {p}", p)
        idx = self.model_combo.findData(current)
        self.model_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.model_combo.blockSignals(False)
        if self.model_combo.currentData() != current:
            self._model_changed()

    def _export_aimodel(self):
        from aitawan_trainer.gui.aimodel_dialog import AimodelDialog  # noqa: PLC0415

        target = self._model_target()
        if not target:
            set_level(self.server_status, "ยังไม่มี model ให้ส่งออก - train ให้จบอย่างน้อย 1 epoch หรือเลือก model จากไฟล์",
                      "error")
            return
        name = Path(target).parent.name if Path(target).name == "model.json" else Path(target).name
        dlg = AimodelDialog(str(target), name, self)
        dlg.exec()

    def _pick_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "เลือก model (model.json)", last_dir("model"),
                                              "Trainer model (model.json)")
        if not path:
            return
        remember_dir("model", path)
        if path not in self.custom_models:
            self.custom_models.insert(0, path)
        self.refresh(select=path)

    # ------------------------------------------------------------------ images
    def _add(self, paths: list[str]):
        new = [p for p in paths if p not in self.row_of]
        if not new:
            return
        self.paths += new
        self.row_of = {p: i for i, p in enumerate(self.paths)}
        keep = self.grid.current_row()
        self.grid.set_items([(p, self._caption(p), p) for p in self.paths])
        self._update_counts()
        self.grid.select_row(keep if keep >= 0 else len(self.paths) - len(new))

    def _pick_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "เลือกภาพ", last_dir("predict_images"), IMAGE_FILTER)
        if files:
            remember_dir("predict_images", files[0])
            self._add([os.path.normpath(f) for f in files])

    def _pick_dir(self):
        d = QFileDialog.getExistingDirectory(self, "เลือกโฟลเดอร์ภาพ", last_dir("predict_images"))
        if d:
            remember_dir("predict_images", os.path.join(d, "x"))
            files = list_images(d)
            if not files:
                set_level(self.count_label, f"ไม่พบภาพใน {d}", "error")
                return
            self._add(files)

    def _clear(self):
        self._stop_all()
        self.pending.clear()
        self.paths, self.row_of, self.results = [], {}, {}
        self.grid.set_items([])
        self.view.set_image(None)
        self.answer.setText("")
        self.bars.set_probs(None)
        self.name.setText("")
        self._update_counts()

    def _objects(self, r: dict) -> list[dict]:
        """Detection objects above the chosen confidence."""
        return [o for o in r.get("objects", []) if o["conf"] >= self.conf_spin.value()]

    def _caption(self, path: str) -> str:
        r = self.results.get(path)
        name = os.path.basename(path)
        if r is None:
            return name
        if "error" in r:
            return f"✖ เปิดไม่ได้\n{name}"
        if "objects" in r:
            return f"{len(self._objects(r))} object\n{name}"
        return f"{r['pred']} {r['conf'] * 100:.0f}%\n{name}"

    def _conf_changed(self, *_):
        for i, p in enumerate(self.paths):
            if p in self.results:
                self.grid.thumbs.update_entry(i, self._caption(p))
        if self.wanted in self.results:
            self._show_result(self.wanted)
        self._update_counts()

    def _update_counts(self):
        done = sum(1 for p in self.paths if p in self.results)
        set_level(self.count_label, f"{len(self.paths):,} ภาพ · predict แล้ว {done:,}" if self.paths
                  else "ยังไม่มีภาพ · คลิกภาพเพื่อ predict ภาพนั้น", "info")
        ok = [r for r in self.results.values() if "pred" in r]
        if any("objects" in r for r in ok):
            counts = Counter(o["cls"] for r in ok for o in self._objects(r))
        else:
            counts = Counter(r["pred"] for r in ok)
        self.summary.setText(" · ".join(f"{k}: {v}" for k, v in counts.most_common(8)))
        self.b_csv.setEnabled(bool(ok))

    def _move(self, step: int):
        if self.paths:
            self.grid.select_row(min(max(0, self.grid.current_row() + step), len(self.paths) - 1))

    def _selected(self, row: int):
        path = self.grid.path_at(row)
        self.wanted = path
        self.view.set_image(path)
        self.name.setText(path or "")
        if path is None:
            return
        if path in self.results:
            self._show_result(path)
        else:
            self.answer.setText("กำลัง predict…")
            self.bars.set_probs(None)
            self._request([path])

    def _show_result(self, path: str):
        r = self.results[path]
        if "error" in r:
            set_level(self.answer, "เปิดภาพไม่ได้", "error")
            self.answer.setToolTip(r["error"])
            self.bars.set_probs(None)
            return
        if "objects" in r:
            objs = self._objects(r)
            classes = self.info.get("classes", [])
            counts = Counter(o["cls"] for o in objs)
            text = " · ".join(f"{c} {n}" for c, n in counts.most_common()) or "ไม่พบวัตถุ"
            set_level(self.answer, f"{len(objs)} object  ·  {text}", "ok" if objs else "warning")
            self.view.set_shapes([{"box": o["box"], "color": class_color(classes.index(o["cls"])
                                                                         if o["cls"] in classes else -1),
                                   "text": f"{o['cls']} {o['conf']:.2f}"} for o in objs])
            self.bars.set_probs(None)
            return
        set_level(self.answer, f"{r['pred']}  ·  {r['conf'] * 100:.1f}%", "ok" if r["conf"] >= 0.5 else "warning")
        self.bars.set_probs(r["probs"])

    # ------------------------------------------------------------------ predict all
    def _predict_all(self):
        in_flight = {p for paths in self.pending.values() for p in paths}
        self.queue = [p for p in self.paths if p not in self.results and p not in in_flight]
        if not self.queue:
            QMessageBox.information(self, "Predict", "ทุกภาพ predict แล้ว (หรือยังไม่ได้เพิ่มภาพ)")
            return
        self.bulk_active = True
        self.bulk_done = 0
        self.progress.setRange(0, len(self.queue))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.b_stop.setVisible(True)
        self.b_all.setEnabled(False)
        self._pump()

    def _pump(self):
        """Keep at most two chunks in flight, so a click on an image is answered quickly."""
        while self.bulk_active and self.queue and len(self.bulk) < 2:
            chunk, self.queue = self.queue[:CHUNK], self.queue[CHUNK:]
            if not self._request(chunk):
                self.queue = []
                break
            self.bulk.add(self.req_id)
        if self.bulk_active and not self.queue and not self.bulk:
            self._all_done()

    def _stop_all(self):
        self.queue = []
        self.bulk.clear()          # replies still in flight are shown, but no longer counted
        self._all_done()

    def _all_done(self):
        self.bulk_active = False
        self.progress.setVisible(False)
        self.b_stop.setVisible(False)
        self.b_all.setEnabled(True)

    # ------------------------------------------------------------------ server process
    def _model_target(self) -> str | None:
        return self.model_combo.currentData()

    @staticmethod
    def _weights_stamp(target: str) -> float:
        """mtime of the weights, so a newer best.pt of a running training is picked up."""
        t = Path(target)
        for f in (t / "checkpoints" / "best.pt", t / "model.pt", t.parent / "model.pt"):
            try:
                return f.stat().st_mtime
            except OSError:
                continue
        return 0.0

    def _key(self) -> tuple | None:
        target = self._model_target()
        return (target, self.device.currentData() or "", self._weights_stamp(target)) if target else None

    def _model_changed(self):
        """Other model / device: stop the process and forget results of the previous model."""
        if not hasattr(self, "bars"):          # signal while the widgets are still being built
            return
        self._stop_server()
        self.failed_key = None
        self._reset_results()

    def _reset_results(self):
        self.results = {}
        self.pending.clear()
        self.bulk.clear()
        self.queue = []
        for i, p in enumerate(self.paths):
            self.grid.thumbs.update_entry(i, self._caption(p))
        self.answer.setText("")
        self.bars.set_probs(None)
        self._update_counts()

    def _auto_device(self) -> str:
        if self.project is not None and any(r["state"] in ACTIVE_STATES for r in list_runs(self.project.root)):
            return "cpu"        # a training run holds the GPU: do not compete for its VRAM
        return ""

    def _ensure_server(self) -> bool:
        key = self._key()
        if key is None:
            set_level(self.server_status, "ยังไม่มี model - train ให้จบอย่างน้อย 1 epoch หรือเลือก model จากไฟล์",
                      "error")
            return False
        if self.proc is not None and self.proc_key == key:
            return True
        if key == self.failed_key:
            return False                                  # the error is on screen; change model/device to retry
        if self.proc is not None and self.proc_key and self.proc_key[:2] == key[:2]:
            self._stop_server()                           # same model, newer weights file
            self._reset_results()
            set_level(self.server_status, "มี best model ใหม่กว่า - โหลดใหม่", "info")
        else:
            self._stop_server()
        device = key[1] or self._auto_device()
        args = ["serve", key[0]] + (["--device", device] if device else [])
        program, argv = logic.trainer_command(*args)
        proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        for k, v in logic.process_environment().items():
            env.insert(k, v)
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(lambda p=proc: self._read(p))
        proc.finished.connect(lambda code, _st=None, p=proc: self._finished(p, code))
        proc.errorOccurred.connect(lambda err, p=proc: self._error(p, err))
        self.proc, self.proc_key, self.ready, self.buf, self.load_error = proc, key, False, b"", ""
        note = " (ใช้ CPU เพราะมี run กำลัง train)" if device == "cpu" and not key[1] else ""
        set_level(self.server_status, f"กำลังโหลด model… (ครั้งแรกอาจใช้ 10-30 วินาที){note}", "info")
        proc.start(program, argv)
        return self.proc is proc                          # FailedToStart is reported synchronously on Windows

    def _request(self, paths: list[str]) -> bool:
        if not self._ensure_server():
            return False
        self.req_id += 1
        self.pending[self.req_id] = paths
        req = {"id": self.req_id, "paths": paths, "conf": 0.05}    # detection: filtered here by the spin box
        self.proc.write((json.dumps(req, ensure_ascii=False) + "\n").encode())
        return True

    def _read(self, proc):
        if proc is not self.proc:
            return
        self.buf += bytes(proc.readAllStandardOutput())
        *lines, self.buf = self.buf.split(b"\n")
        for line in lines:
            line = line.strip()
            if not line.startswith(b"{"):
                continue
            try:
                msg = json.loads(line.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue
            self._message(msg)

    def _message(self, msg: dict):
        if "ready" in msg:
            if msg["ready"]:
                self.ready, self.info = True, msg
                det = msg.get("task") == "detect"
                self.conf_label.setVisible(det)
                self.conf_spin.setVisible(det)
                if det:
                    self.conf_spin.blockSignals(True)
                    self.conf_spin.setValue(max(0.05, float(msg.get("conf_threshold", 0.25))))
                    self.conf_spin.blockSignals(False)
                set_level(self.server_status, f"model พร้อม · {msg.get('arch')} · {len(msg.get('classes', []))} class "
                          f"· ภาพ {msg.get('input')} px · {msg.get('device')}", "ok")
            else:
                self.load_error = str(msg.get("error"))
                set_level(self.server_status, f"โหลด model ไม่ได้: {self.load_error}", "error")
            return
        rid = msg.get("id")
        paths = self.pending.pop(rid, [])
        bulk = rid in self.bulk
        self.bulk.discard(rid)
        if "error" in msg:
            set_level(self.server_status, f"predict ไม่สำเร็จ: {msg['error']}", "error")
            self._stop_all()
        for r in msg.get("results", []):
            p = r["path"]
            row = self.row_of.get(p)
            if row is None:                                   # cleared meanwhile
                continue
            self.results[p] = r
            self.grid.thumbs.update_entry(row, self._caption(p))
            if p == self.wanted:
                self._show_result(p)
        if bulk and self.bulk_active:
            self.bulk_done += len(paths)
            self.progress.setValue(min(self.bulk_done, self.progress.maximum()))
        self._update_counts()
        self._pump()

    def _finished(self, proc, code: int):
        if proc is not self.proc:
            return
        was_ready = self.ready
        err = bytes(proc.readAllStandardError()).decode("utf-8", "replace")[-1500:]
        key = self.proc_key
        self.proc, self.proc_key, self.ready = None, None, False
        proc.deleteLater()
        self.pending.clear()
        self._stop_all()
        if self.wanted and self.wanted not in self.results:
            self.answer.setText("")
        if code != 0 or not was_ready:
            self.failed_key = key
            reason = self.load_error or err.strip().splitlines()[-1] if (self.load_error or err.strip()) else ""
            set_level(self.server_status, f"process ของ model หยุด (exit {code})"
                      + ("" if was_ready else " ระหว่างโหลด model") + (f": {reason}" if reason else "")
                      + " · เปลี่ยน model/อุปกรณ์เพื่อลองใหม่", "error")
            if err.strip():
                QMessageBox.critical(self, "Predict ไม่สำเร็จ", err)

    def _error(self, proc, error):
        if proc is self.proc and error == QProcess.ProcessError.FailedToStart:
            set_level(self.server_status, "เริ่ม process ของ trainer ไม่ได้", "error")
            self.failed_key = self.proc_key
            self.proc, self.proc_key = None, None
            proc.deleteLater()
            self._stop_all()

    def _stop_server(self, wait: bool = False):
        """Stop the model process without blocking the GUI (``wait`` only when the program closes)."""
        proc, self.proc, self.proc_key, self.ready = self.proc, None, None, False
        self.pending.clear()
        if hasattr(self, "b_all"):
            self._stop_all()
        if proc is not None:
            for sig in (proc.readyReadStandardOutput, proc.finished, proc.errorOccurred):
                try:
                    sig.disconnect()
                except (RuntimeError, TypeError):
                    pass
            proc.finished.connect(proc.deleteLater)
            if proc.state() == QProcess.ProcessState.NotRunning:
                proc.deleteLater()
            elif wait:
                proc.write(b'{"quit": true}\n')
                proc.closeWriteChannel()
                if not proc.waitForFinished(2000):
                    proc.kill()
                    proc.waitForFinished(1000)
            else:
                proc.kill()                  # nothing to keep: results are in memory, the model reloads on demand
        if hasattr(self, "server_status"):
            set_level(self.server_status, "model ยังไม่ถูกโหลด (โหลดเมื่อ predict ครั้งแรก)", "info")

    def shutdown(self):
        self._stop_server(wait=True)

    # ------------------------------------------------------------------ export
    def _save_csv(self):
        ok = [self.results[p] for p in self.paths if "pred" in self.results.get(p, {})]
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(self, "บันทึกผล predict", os.path.join(last_dir("csv"),
                                              "predictions.csv"), "CSV (*.csv)")
        if not path:
            return
        remember_dir("csv", path)
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                if any("objects" in r for r in ok):
                    w.writerow(["path", "class", "conf", "x1", "y1", "x2", "y2"])
                    for r in ok:
                        objs = self._objects(r)
                        if not objs:
                            w.writerow([r["path"], "", "", "", "", "", ""])
                        for o in objs:
                            w.writerow([r["path"], o["cls"], o["conf"], *o["box"]])
                else:
                    classes = self.info.get("classes") or sorted(ok[0]["probs"])
                    w.writerow(["path", "pred", "conf", *classes])
                    for r in ok:
                        w.writerow([r["path"], r["pred"], r["conf"], *[r["probs"].get(c, "") for c in classes]])
        except OSError as exc:
            QMessageBox.critical(self, "บันทึกไม่สำเร็จ", str(exc))
            return
        set_level(self.summary, f"บันทึกแล้ว: {path}", "ok")
