"""Results page: test report, per-class table, clickable confusion matrix with image gallery."""

from __future__ import annotations

import csv
import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from aitawan_dataset.class_folders import ClassFolderProject
from aitawan_trainer.gui import logic
from aitawan_trainer.gui.widgets import (
    BoxImageView,
    ThumbGrid,
    class_color,
    last_dir,
    muted,
    remember_dir,
    reveal_in_explorer,
    title,
)
from aitawan_trainer.protocol.run import RunDir, list_runs


class ResultsPage(QWidget):
    fix_label = Signal(str)          # absolute image path -> shown in the Label page

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project: ClassFolderProject | None = None
        self.report: dict | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        top = QHBoxLayout()
        top.addWidget(title(QLabel("Results")))
        self.run_combo = QComboBox()
        self.run_combo.setMinimumWidth(380)
        self.run_combo.currentIndexChanged.connect(self._load)
        top.addWidget(self.run_combo)
        b = QPushButton("รีเฟรช")
        b.clicked.connect(self.refresh)
        top.addWidget(b)
        top.addStretch(1)
        self.b_save = QPushButton("บันทึกผล test เป็น CSV…")
        self.b_save.setToolTip("ผลของทุกภาพใน test: path, class จริง, class ที่ทาย, ความมั่นใจ")
        self.b_save.clicked.connect(self._save_csv)
        top.addWidget(self.b_save)
        root.addLayout(top)
        self.subtitle = muted(QLabel(""))
        self.subtitle.setWordWrap(True)
        root.addWidget(self.subtitle)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("font-size: 15px; padding: 10px; background: #1E272C; border-radius: 8px;")
        root.addWidget(self.summary)

        tiles = QGridLayout()
        self.tiles = {}
        self.tile_names = {}
        for i, (key, text) in enumerate((("accuracy", "Accuracy"), ("macro_f1", "Macro F1"),
                                         ("weighted_f1", "Weighted F1"), ("samples", "จำนวนภาพ test"))):
            box = QVBoxLayout()
            lab = muted(QLabel(text))
            self.tile_names[i] = lab
            val = QLabel("-")
            val.setStyleSheet("font-size: 24px; font-family: Consolas, monospace;")
            box.addWidget(lab)
            box.addWidget(val)
            w = QWidget()
            w.setLayout(box)
            w.setStyleSheet("background: #1E272C; border-radius: 8px;")
            tiles.addWidget(w, 0, i)
            self.tiles[key] = val
        root.addLayout(tiles)

        self.cls_body = QWidget()
        body = QHBoxLayout(self.cls_body)
        body.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        left.addWidget(QLabel("ต่อ class"))
        self.per_class = QTableWidget(0, 5)
        self.per_class.setHorizontalHeaderLabels(["class", "precision", "recall", "F1", "จำนวน"])
        self.per_class.verticalHeader().setVisible(False)
        left.addWidget(self.per_class, 1)
        left.addWidget(QLabel("Confusion matrix (แถว = จริง, คอลัมน์ = ที่ทาย) · คลิกช่องเพื่อดูภาพ"))
        self.cm = QTableWidget(0, 0)
        self.cm.cellClicked.connect(self._cell)
        left.addWidget(self.cm, 1)
        body.addLayout(left, 1)
        right = QVBoxLayout()
        self.gallery_title = QLabel("")
        right.addWidget(self.gallery_title)
        self.gallery = ThumbGrid(150)
        self.gallery.doubleClicked.connect(lambda idx: self._fix(idx.row()))
        right.addWidget(self.gallery, 1)
        grow = QHBoxLayout()
        b_show = QPushButton("ดูในหน้า Label")
        b_show.clicked.connect(lambda: self._fix(self.gallery.current_row()))
        b_reveal = QPushButton("เปิดตำแหน่งไฟล์")
        b_reveal.clicked.connect(self._reveal)
        grow.addWidget(b_show)
        grow.addWidget(b_reveal)
        grow.addStretch(1)
        right.addLayout(grow)
        hint = muted(QLabel("ภาพอยู่ผิด class? ย้ายไฟล์ไปโฟลเดอร์ที่ถูกใน Explorer แล้วสแกนใหม่ + สร้าง split ใหม่"))
        hint.setWordWrap(True)
        right.addWidget(hint)
        body.addLayout(right, 1)
        root.addWidget(self.cls_body, 1)
        self.det_body = self._build_detect()
        self.det_body.setVisible(False)
        root.addWidget(self.det_body, 1)

    # ------------------------------------------------------------------ detection layout
    def _build_detect(self) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        left.addWidget(QLabel("ต่อ class (AP = ความแม่นของการหา, P/R ที่ค่าความมั่นใจด้านล่าง)"))
        self.det_table = QTableWidget(0, 8)
        self.det_table.setHorizontalHeaderLabels(["class", "AP50", "AP50-95", "precision", "recall", "TP", "FP",
                                                  "FN"])
        self.det_table.verticalHeader().setVisible(False)
        self.det_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        left.addWidget(self.det_table, 1)
        frow = QHBoxLayout()
        frow.addWidget(QLabel("แสดงภาพ:"))
        self.det_filter = QComboBox()
        for key, text in (("errors", "มีพลาด (FP หรือ FN)"), ("fn", "หาไม่เจอ (FN)"), ("fp", "เจอผิด (FP)"),
                          ("ok", "ถูกทั้งหมด"), ("all", "ทั้งหมด")):
            self.det_filter.addItem(text, key)
        self.det_filter.currentIndexChanged.connect(lambda _i: self._fill_det_gallery())
        frow.addWidget(self.det_filter)
        frow.addWidget(QLabel("ความมั่นใจขั้นต่ำ"))
        self.det_conf = QDoubleSpinBox()
        self.det_conf.setRange(0.01, 0.99)
        self.det_conf.setSingleStep(0.05)
        self.det_conf.setDecimals(2)
        self.det_conf.setKeyboardTracking(False)          # redraw once the number is typed
        self.det_conf.valueChanged.connect(lambda _v: self._fill_det_gallery())
        frow.addWidget(self.det_conf)
        frow.addStretch(1)
        left.addLayout(frow)
        self.det_gallery = ThumbGrid(110)
        self.det_gallery.selectionModel().currentChanged.connect(lambda cur, _p: self._show_det(cur.row()))
        left.addWidget(self.det_gallery, 2)
        h.addLayout(left, 1)
        right = QVBoxLayout()
        self.det_view = BoxImageView()
        right.addWidget(self.det_view, 1)
        self.det_legend = muted(QLabel("เส้นประสีเขียว = ground truth · เส้นทึบ = ที่ model หาได้ (class + ความมั่นใจ)"))
        self.det_legend.setWordWrap(True)
        right.addWidget(self.det_legend)
        grow = QHBoxLayout()
        b_show = QPushButton("แก้ label ภาพนี้")
        b_show.clicked.connect(lambda: self._fix_det())
        b_reveal = QPushButton("เปิดตำแหน่งไฟล์")
        b_reveal.clicked.connect(lambda: self.det_gallery.path_at(self.det_gallery.current_row())
                                 and reveal_in_explorer(self.det_gallery.path_at(self.det_gallery.current_row())))
        grow.addWidget(b_show)
        grow.addWidget(b_reveal)
        grow.addStretch(1)
        right.addLayout(grow)
        h.addLayout(right, 1)
        self.det_samples: list[dict] = []
        return w

    def _load_detect(self, rep: dict):
        m = rep["metrics"]
        names = rep["extra"].get("class_names", list(m["per_class"]))
        self.cls_body.setVisible(False)
        self.det_body.setVisible(True)
        for i, (text, value) in enumerate((("mAP@0.5", m["map50"]), ("mAP@0.5:0.95", m["map50_95"]),
                                           (f"Precision / Recall (conf {m['conf_threshold']:.2f})",
                                            f"{m['precision']:.3f} / {m['recall']:.3f}"),
                                           ("ภาพ / object ใน test", f"{m['images']} / {m['objects']}"))):
            self.tile_names[i].setText(text)
            list(self.tiles.values())[i].setText(f"{value:.3f}" if isinstance(value, float) else str(value))
        worst = [(n, pc["ap50"]) for n, pc in m["per_class"].items() if pc["ap50"] is not None]
        text = f"mAP@0.5 = {m['map50'] * 100:.1f}% บนชุด test ({m['images']} ภาพ, {m['objects']} object)"
        if worst:
            n, ap = min(worst, key=lambda kv: kv[1])
            text += f" · class ที่หาได้แย่ที่สุด: <b>{n}</b> (AP50 {ap * 100:.0f}%)"
        self.summary.setText(text)
        self.det_table.setRowCount(len(names))
        for r, n in enumerate(names):
            pc = m["per_class"][n]
            vals = [n, pc["ap50"], pc["ap50_95"], pc["precision"], pc["recall"], pc["tp"], pc["fp"], pc["fn"]]
            for c, v in enumerate(vals):
                txt = "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
                self.det_table.setItem(r, c, QTableWidgetItem(txt))
        self.det_table.resizeColumnsToContents()
        self.det_samples = rep["extra"].get("samples", [])
        self.det_conf.blockSignals(True)
        self.det_conf.setValue(max(0.01, float(m.get("conf_threshold", 0.25))))
        self.det_conf.blockSignals(False)
        self._fill_det_gallery()

    def _outcome(self, s: dict) -> dict:
        import numpy as np  # noqa: PLC0415

        from aitawan_trainer.detection.metrics import image_outcome  # noqa: PLC0415

        pred = {"boxes": np.array([p[:4] for p in s["pred"]], dtype=float).reshape(-1, 4),
                "labels": np.array([p[4] for p in s["pred"]], dtype=int),
                "scores": np.array([p[5] for p in s["pred"]], dtype=float)}
        gt = {"boxes": np.array([g[:4] for g in s["gt"]], dtype=float).reshape(-1, 4),
              "labels": np.array([g[4] for g in s["gt"]], dtype=int)}
        return image_outcome(pred, gt, self.det_conf.value())

    def _fill_det_gallery(self):
        kind = self.det_filter.currentData() or "errors"
        items = []
        for s in self.det_samples:
            o = self._outcome(s)
            ok = kind == "all" or (kind == "errors" and (o["fp"] or o["fn"])) or (kind == "fn" and o["fn"]) or \
                (kind == "fp" and o["fp"]) or (kind == "ok" and not o["fp"] and not o["fn"])
            if ok:
                items.append((s["path"], f"TP {o['tp']} FP {o['fp']} FN {o['fn']}\n{Path(s['path']).name}",
                              s["path"]))
        self.det_gallery.set_items(items)
        self._det_index = {s["path"]: s for s in self.det_samples}
        if items:
            self.det_gallery.select_row(0)
        else:
            self.det_view.set_image(None)

    def _show_det(self, row: int):
        path = self.det_gallery.path_at(row)
        if not path or not self.report:
            return
        s = self._det_index.get(path)
        names = self.report["extra"].get("class_names", [])
        self.det_view.set_image(path)
        conf = self.det_conf.value()
        shapes = [{"box": g[:4], "color": "#69F0AE", "dashed": True} for g in s["gt"]]
        shapes += [{"box": p[:4], "color": class_color(int(p[4])),
                    "text": f"{names[int(p[4])] if int(p[4]) < len(names) else p[4]} {p[5]:.2f}"}
                   for p in s["pred"] if p[5] >= conf]
        self.det_view.set_shapes(shapes)

    def _fix_det(self):
        path = self.det_gallery.path_at(self.det_gallery.current_row())
        if path:
            self.fix_label.emit(path)

    def set_project(self, project: ClassFolderProject | None):
        self.project = project
        self.refresh()

    def refresh(self, select: str | None = None):
        if self.project is None:
            return
        current = select or self.run_combo.currentData()
        runs = [r for r in list_runs(self.project.root)
                if (self.project.root / "runs" / r["run_id"] / "eval" / "test_report.json").is_file()]
        self.run_combo.blockSignals(True)
        self.run_combo.clear()
        for r in reversed(runs):
            self.run_combo.addItem(f"{r['run_id']}  ({r['state']})", r["run_id"])
        idx = self.run_combo.findData(current)
        self.run_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.run_combo.blockSignals(False)
        self._load()

    def _load(self, *_):
        run_id = self.run_combo.currentData()
        self.gallery.set_items([])
        self.gallery_title.setText("")
        self.det_body.setVisible(False)
        self.det_samples = []
        if not run_id or self.project is None:
            self.report = None
            self.summary.setText("ยังไม่มี run ที่ประเมิน test แล้ว (ต้อง train จนจบ และ split ต้องมี test)")
            return
        run = RunDir(self.project.root / "runs" / run_id)
        self.report = logic.load_test_report(run)
        rep = self.report
        if rep is None:
            self.summary.setText("run นี้ยังไม่มี test report")
            return
        self.subtitle.setText(f"ผลจาก TEST · weights: {rep['weights']} · best: {rep.get('best')} · "
                              f"test set ไม่ถูกใช้ระหว่าง train")
        if rep.get("extra", {}).get("task") == "detect":
            self._load_detect(rep)
            return
        self.cls_body.setVisible(True)
        self.det_body.setVisible(False)
        for i, text in enumerate(("Accuracy", "Macro F1", "Weighted F1", "จำนวนภาพ test")):
            self.tile_names[i].setText(text)
        m = rep["metrics"]
        names = rep["extra"].get("class_names", list(m["per_class"]))
        worst = min(m["per_class"].items(), key=lambda kv: kv[1]["recall"]) if m["per_class"] else None
        text = f"ทายถูก {m['accuracy'] * 100:.1f}% ของภาพ test ({m['samples']} ภาพ)"
        if worst:
            text += (f" · class ที่ทายพลาดมากที่สุด: <b>{worst[0]}</b> พบ {worst[1]['recall'] * 100:.0f}% "
                     f"จาก {worst[1]['support']} ภาพ")
        self.summary.setText(text)
        for key, lab in self.tiles.items():
            v = m.get(key, "-")
            lab.setText(f"{v:.3f}" if isinstance(v, float) else str(v))
        self.per_class.setRowCount(len(names))
        for r, n in enumerate(names):
            pc = m["per_class"][n]
            for c, v in enumerate([n, f"{pc['precision']:.3f}", f"{pc['recall']:.3f}", f"{pc['f1']:.3f}",
                                   str(pc["support"])]):
                self.per_class.setItem(r, c, QTableWidgetItem(v))
        self.per_class.resizeColumnsToContents()
        cm = rep["extra"]["confusion_matrix"]
        self.cm.setRowCount(len(names))
        self.cm.setColumnCount(len(names))
        self.cm.setHorizontalHeaderLabels(names)
        self.cm.setVerticalHeaderLabels(names)
        peak = max(1, max(max(row) for row in cm))
        for r, row in enumerate(cm):
            for c, v in enumerate(row):
                item = QTableWidgetItem(str(v))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                alpha = 40 + int(180 * v / peak) if v else 0
                item.setBackground(QColor(38, 166, 154, alpha) if r == c else QColor(251, 140, 0, alpha))
                self.cm.setItem(r, c, item)
        self.cm.resizeColumnsToContents()
        # show the mistakes of the first off-diagonal cell with samples
        for r, row in enumerate(cm):
            for c, v in enumerate(row):
                if r != c and v:
                    self._cell(r, c)
                    return

    def _cell(self, r: int, c: int):
        if not self.report:
            return
        names = self.report["extra"].get("class_names", [])
        samples = logic.cell_samples(self.report, r, c)
        kind = "ถูกต้อง" if r == c else "ทายผิด"
        self.gallery_title.setText(f"{kind}: จริง = {names[r]}, ทาย = {names[c]} · {len(samples)} ภาพ")
        self.gallery.set_items([(x["path"], f"{names[x['pred']]} {x['conf']:.2f}\n{Path(x['path']).name}",
                                 x["path"]) for x in samples])

    def _save_csv(self):
        if not self.report:
            QMessageBox.information(self, "บันทึกผล", "ยังไม่มีผล test ของ run นี้")
            return
        name = f"{self.run_combo.currentData() or 'test'}_test_results.csv"
        path, _ = QFileDialog.getSaveFileName(self, "บันทึกผล test", os.path.join(last_dir("csv"), name),
                                              "CSV (*.csv)")
        if not path:
            return
        remember_dir("csv", path)
        names = self.report["extra"].get("class_names", [])
        detect = self.report["extra"].get("task") == "detect"
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                if detect:
                    w.writerow(["path", "kind", "class", "x1", "y1", "x2", "y2", "conf"])
                    for x in self.report["extra"].get("samples", []):
                        for g in x["gt"]:
                            w.writerow([x["path"], "ground_truth", names[int(g[4])], *g[:4], ""])
                        for p in x["pred"]:
                            w.writerow([x["path"], "prediction", names[int(p[4])], *p[:4], p[5]])
                else:
                    w.writerow(["path", "true", "pred", "conf", "correct"])
                    for x in self.report["extra"].get("samples", []):
                        w.writerow([x["path"], names[x["true"]], names[x["pred"]], x["conf"],
                                    x["true"] == x["pred"]])
        except OSError as exc:
            QMessageBox.critical(self, "บันทึกไม่สำเร็จ", str(exc))
            return
        self.subtitle.setText(f"บันทึกแล้ว: {path}")

    def _fix(self, row: int):
        path = self.gallery.path_at(row)
        if path:
            self.fix_label.emit(path)

    def _reveal(self):
        path = self.gallery.path_at(self.gallery.current_row())
        if path:
            reveal_in_explorer(path)
