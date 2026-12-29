"""Build the whole GUI and drive the main code paths.

* PySide6 installed (training PC): real Qt, offscreen platform, dialogs replaced by no-ops
* PySide6 missing (CI / cloud): a permissive fake PySide6, which still executes all of our own code
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import types

import pytest

from aitawan_dataset.class_folders import make_class_split
from aitawan_trainer.gui import logic
from aitawan_trainer.protocol.run import RunDir, list_runs
from aitawan_trainer.synthetic import make_synthetic_class_folders

try:
    import PySide6  # noqa: F401

    HAVE_QT = True
except ImportError:
    HAVE_QT = False


# ---------------------------------------------------------------------------
# fake PySide6
# ---------------------------------------------------------------------------


class _D:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return _D()

    def __call__(self, *a, **k):
        return _D()

    def __index__(self):
        return 0

    __int__ = __index__

    def __float__(self):
        return 0.0

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0

    def __lt__(self, o):
        return False

    __gt__ = __le__ = __ge__ = __lt__

    def __or__(self, o):
        return self

    __add__ = __radd__ = __sub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __neg__ = __or__

    def __str__(self):
        return ""


class _Meta(type):
    def __getattr__(cls, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return _D()


class _Base(metaclass=_Meta):
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return _D()


def _fake_qt(monkeypatch):
    pkg = types.ModuleType("PySide6")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "PySide6", pkg)
    for sub in ("QtCore", "QtGui", "QtWidgets"):
        m = types.ModuleType("PySide6." + sub)
        m.__getattr__ = lambda n: _Meta(n, (_Base,), {})
        monkeypatch.setitem(sys.modules, "PySide6." + sub, m)
        setattr(pkg, sub, m)
    sys.modules["PySide6.QtCore"].Signal = lambda *a, **k: _D()


@pytest.fixture
def gui(monkeypatch):
    for name in [m for m in sys.modules if m.startswith("aitawan_trainer.gui.") and m != "aitawan_trainer.gui.logic"]:
        monkeypatch.delitem(sys.modules, name)
    if HAVE_QT:
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QMessageBox

        for name in ("warning", "critical", "information", "question"):
            monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.StandardButton.No))
        monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
        app = QApplication.instance() or QApplication([])
    else:
        _fake_qt(monkeypatch)
        app = None
    app_mod = importlib.import_module("aitawan_trainer.gui.app")
    yield app_mod, app
    for name in [m for m in sys.modules if m.startswith("aitawan_trainer.gui.") and m != "aitawan_trainer.gui.logic"]:
        sys.modules.pop(name, None)


def test_gui_end_to_end_paths(gui, tmp_path):
    app_mod, _app = gui
    src = make_synthetic_class_folders(tmp_path / "images", per_class=12, size=32)
    project = logic.create_project(logic.suggest_project_dir(src), src, "demo")
    scan = project.scan()
    settings = None
    if HAVE_QT:
        from PySide6.QtCore import QSettings

        settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    w = app_mod.MainWindow(settings=settings)
    w.project_page.set_project(project)
    if not HAVE_QT:                                   # the fake Qt does not deliver signals
        w._project_opened(project)
        w._scan_changed(scan)
    assert w.project is project and not list(project.root.rglob("*.png"))     # nothing copied
    w.project_page.refresh()

    # Label: one class at a time
    lp = w.label_page
    lp._class_selected(1)
    assert lp.current_class == "square"
    assert len(lp.rels) == 12 and all(r.startswith("square/") for r in lp.rels)
    lp._move(1)
    tri = str(src / "triangle" / "triangle_0003.png")
    assert lp.select_path(tri) and lp.current_class == "triangle"

    # Split
    sp = w.split_page
    sp.set_scan(scan)
    if HAVE_QT:
        sp._create()
    else:
        make_class_split(project, "split_v1")
    sp.refresh(select="split_v1")
    assert logic.list_splits(project) == ["split_v1"]

    # Train form: presets, augmentation, advanced, autosave
    tp = w.train_page
    tp.refresh_splits()
    tp._load_defaults()
    if HAVE_QT:
        cfg = tp._current_config()
        assert cfg.model.arch == "resnet18" and cfg.split == "split_v1" and cfg.augment.preset == "light"
        assert not tp.adv_box.isVisibleTo(tp)
        tp.advanced.setChecked(True)
        assert tp.adv_box.isVisibleTo(tp)
        tp.aug_combo.setCurrentIndex(tp.aug_combo.findData("standard"))
        assert tp.fields[("augment", "rotate")].value() == 10
        tp.fields[("augment", "vflip")].setValue(0.5)
        assert tp.aug_combo.currentData() == "custom"
        cfg = tp._current_config()
        assert cfg.augment.vflip == 0.5 and cfg.augment.preset == "custom"
        state = tp.form_state()
        tp.fields[("batch", "size")].setValue(3)
        tp.restore_state(state)
        assert tp.fields[("batch", "size")].value() == cfg.batch.size
        dlg = train_page_mod().AugmentPreview(logic.split_images(project, "split_v1"), cfg.augment.model_dump(), 32)
        assert "ภาพแรก" in dlg.caption.text()
        dlg.close()
    if HAVE_QT:                                   # fake widgets return placeholder objects, not values
        w.save_state()
        saved = logic.load_ui_state(project)
        assert "train_form" in saved and saved["label"]["class"] == lp.current_class

    # Monitor
    run = logic.prepare_run(project, logic.default_config("resnet18", "split_v1"))
    evs = [{"t": "2026-09-30T09:21:05+07:00", "type": "run_start", "train_images": 10, "val_images": 2,
            "test_images": 2, "steps_per_epoch": 1},
           {"t": "2026-09-30T09:21:06+07:00", "type": "step", "epoch": 0, "step": 1, "lr": 0.001,
            "losses": {"loss": 1.2}},
           {"t": "2026-09-30T09:21:07+07:00", "type": "eval", "epoch": 1, "step": 1, "metric": "macro_f1",
            "primary": 0.5, "is_best": True},
           {"t": "2026-09-30T09:21:08+07:00", "type": "export", "path": "x", "epoch": 1, "step": 1}]
    run.events.write_text("\n".join(json.dumps(e) for e in evs) + "\n", encoding="utf-8")
    run.write_status(state="failed", message="GPU memory is not enough for batch 32 (VRAM_NOT_ENOUGH)", step=1,
                     total_steps=10, epoch=1, epochs=10, best={"metric": "macro_f1", "value": 0.5, "epoch": 1})
    tp._select_run(RunDir(run.root))
    tp._poll()
    assert len(tp.monitor.loss_pts) == 1 and tp.monitor.metric_pts == [(1, 0.5)]
    if HAVE_QT:
        assert tp.failure.isVisibleTo(tp) and "VRAM" in tp.failure.text()
        assert tp.state_label.text() == "ล้มเหลว" and tp.tiles["loss"].text() == "1.2000"
        assert "10.0%" in tp.total_bar.format()

    # Export a test model from best.pt (run not active -> file copy, no torch)
    (run.checkpoints / "best.pt").write_bytes(b"weights")
    (run.checkpoints / "best.json").write_text(json.dumps({"epoch": 1, "best": {"metric": "macro_f1",
                                                                                 "value": 0.5}}))
    if HAVE_QT:
        from PySide6.QtWidgets import QFileDialog

        dest = tmp_path / "my models"
        dest.mkdir()
        orig = QFileDialog.getExistingDirectory
        QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: str(dest))
        exported = []
        tp.model_exported.connect(exported.append)
        try:
            tp._export()
        finally:
            QFileDialog.getExistingDirectory = orig
        assert len(list(dest.glob("*/model.json"))) == 1 and exported and exported[0].startswith(str(dest))

    tp.probe_bytes = (json.dumps({"ok": False, "code": "VRAM_NOT_ENOUGH", "arch": "vit_b_16",
                                  "arch_name": "ViT-B/16", "batch": 64, "accumulate": 1, "input": 224,
                                  "precision": "fp16", "budget_mb": 3000, "max_batch": 8}) + "\n").encode()
    tp.pending_cfg = None
    tp._probe_done(0)
    assert tp._suggestion == {"batch": 8, "accumulate": 8}
    tp._apply_suggestion()
    if HAVE_QT:
        assert tp.fields[("batch", "size")].value() == 8

    # Results -> Label
    names = project.split_classes("split_v1")
    img = str(src / names[0] / f"{names[0]}_0000.png")
    rep = {"weights": "best (val)", "best": None,
           "metrics": {"accuracy": 0.9, "macro_f1": 0.88, "weighted_f1": 0.9, "samples": 3,
                       "per_class": {n: {"precision": 1.0, "recall": 0.5, "f1": 0.7, "support": 1} for n in names}},
           "extra": {"class_names": names, "confusion_matrix": [[1, 1, 0], [0, 1, 0], [0, 0, 1]],
                     "samples": [{"path": img, "true": 0, "pred": 1, "conf": 0.6}]}}
    (run.eval_dir / "test_report.json").write_text(json.dumps(rep), encoding="utf-8")
    rp = w.results_page
    rp.refresh(select=run.run_id)
    if not HAVE_QT:
        rp.run_combo.currentData = lambda: run.run_id
    rp._load()
    assert rp.report is not None
    rp._cell(0, 1)
    if HAVE_QT:
        rp._fix(0)
        assert lp.current_class == names[0]

    # Predict
    pp = w.predict_page
    pp.refresh()
    if HAVE_QT:
        # run best + the export kept in the run (runs\<id>\exports) + its copy in the chosen folder
        items = [pp.model_combo.itemData(i) for i in range(pp.model_combo.count())]
        assert len(items) == 3 and items[0] == str(run.root)
        assert items[1].startswith(str(run.root / "exports"))
        assert items[2] == exported[0] and items[2].startswith(str(dest))
    requests = []
    pp._request = lambda paths: requests.append(list(paths)) or True    # no model process in the test
    pp._add([img, str(src / names[1] / f"{names[1]}_0000.png")])
    pp._selected(0)
    assert requests and requests[-1] == [img]
    pp._message({"ready": True, "classes": names, "arch": "resnet18", "input": 224, "device": "cpu"})
    pp.pending[7] = [img]
    pp._message({"id": 7, "results": [{"path": img, "pred": names[0], "conf": 0.9,
                                        "probs": {n: 0.3 for n in names}}]})
    assert pp.results[img]["pred"] == names[0]
    pp._predict_all()
    assert requests[-1] == [str(src / names[1] / f"{names[1]}_0000.png")]
    for i in range(6):
        w._tab_changed(i)
    assert list_runs(project.root)
    if HAVE_QT:
        # _tab_changed() above only refreshes pages, it does not switch tabs: the open tab is still Label
        # (Results -> "fix label" switched to it). Closing saves the tab that is open.
        assert w.tabs.currentWidget() is w.label_stack
        w.close()
        assert logic.load_ui_state(project)["tab"] == w.tabs.indexOf(w.label_stack)
    os.environ.pop("QT_QPA_PLATFORM", None)


def train_page_mod():
    return importlib.import_module("aitawan_trainer.gui.train_page")


def test_gui_detection_paths(gui, tmp_path, monkeypatch):
    from aitawan_dataset.detection import DetAnnotation, DetObject
    from aitawan_trainer.synthetic import make_synthetic_detect_project

    app_mod, _app = gui
    if not HAVE_QT:                         # the fake Qt cannot read image sizes: use Pillow for that
        from PIL import Image

        class _Size:
            def __init__(self, path):
                try:
                    with Image.open(path) as im:
                        self.w, self.h = im.size
                except OSError:
                    self.w = self.h = 0

            def isValid(self):  # noqa: N802
                return self.w > 0

            def width(self):
                return self.w

            def height(self):
                return self.h

        class _Reader:
            def __init__(self, path):
                self.path = path

            def size(self):
                return _Size(self.path)

            def setAutoTransform(self, _v):  # noqa: N802
                pass

            def read(self):
                return sys.modules["PySide6.QtGui"].QImage()

        monkeypatch.setattr(importlib.import_module("aitawan_trainer.gui.detect_label_page"), "QImageReader", _Reader)
    project = make_synthetic_detect_project(tmp_path / "det", images=20, size=96)
    scan = project.load_index()
    settings = None
    if HAVE_QT:
        from PySide6.QtCore import QSettings

        settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    w = app_mod.MainWindow(settings=settings)
    w.project_page.set_project(project)
    if not HAVE_QT:
        w._project_opened(project)
        w._scan_changed(scan)
    lp = w.label_page
    assert lp is w.detect_label_page and lp.images == scan.images
    lp._open_row(1)
    assert lp.doc is not None and lp.doc.labelled
    n = len(lp.doc.objects)
    lp.doc.add_box("circle", 2, 2, 40, 40)
    lp._changed()
    lp.save_now()
    assert len(project.load_annotation(lp.rel).objects) == n + 1
    lp.mark_unlabelled()
    assert not project.has_annotation(lp.rel)
    lp.undo()
    lp.save_now()
    assert len(project.load_annotation(lp.rel).objects) == n + 1
    lp.step(1)
    lp.paste_previous()
    lp.save_now()
    assert project.has_annotation(lp.rel)
    if HAVE_QT:
        lp.canvas.resize(400, 300)
        lp.canvas.fit()
        assert lp.canvas.scale > 0
    w.project_page.start_stats() if not HAVE_QT else None
    w.project_page.stats = project.statistics()
    w.project_page.refresh()

    # train page switches to detection models
    tp = w.train_page
    assert tp.task == "detect"
    if HAVE_QT:
        assert tp.model_combo.findData("yolov4-tiny") >= 0 and tp.model_combo.findData("resnet18") < 0
        assert tp.fields[("augment", "cutout")].isHidden() and not tp.fields[("augment", "mosaic")].isHidden()
        cfg = tp._current_config()
        assert cfg.task == "detect" and cfg.model.arch == "yolov4-tiny" and cfg.eval.metric == "map50"

    # results page: detection report
    run = logic.prepare_run(project, logic.default_config("yolov4-tiny", "split_v1"))
    rel = project.read_split("split_v1")[1]["test"][0]
    img = str(project.image_path(rel))
    rep = {"weights": "best (val)", "best": None,
           "metrics": {"map50": 0.5, "map50_95": 0.3, "precision": 0.6, "recall": 0.5, "f1": 0.55,
                       "conf_threshold": 0.3, "images": 1, "objects": 1,
                       "per_class": {c: {"ap50": 0.5, "ap50_95": 0.3, "precision": 0.6, "recall": 0.5, "support": 1,
                                         "tp": 1, "fp": 1, "fn": 0} for c in project.classes}},
           "extra": {"task": "detect", "class_names": project.classes,
                     "samples": [{"path": img, "gt": [[1, 1, 30, 30, 0]], "pred": [[2, 2, 31, 31, 0, 0.9],
                                                                                   [50, 50, 60, 60, 1, 0.4]]}]}}
    (run.eval_dir / "test_report.json").write_text(json.dumps(rep), encoding="utf-8")
    rp = w.results_page
    rp.refresh(select=run.run_id)
    if not HAVE_QT:
        rp.run_combo.currentData = lambda: run.run_id
    rp._load()
    assert rp.det_samples and rp._outcome(rp.det_samples[0])["fp"] in (0, 1)
    if HAVE_QT:
        assert rp.det_body.isVisibleTo(rp) and not rp.cls_body.isVisibleTo(rp)
        assert rp.det_gallery.thumbs.count() == 1                      # the image with a false positive
        rp._show_det(0)
        assert len(rp.det_view.shapes) == 3

    # predict page: detection answer
    pp = w.predict_page
    pp._request = lambda paths: True
    pp._add([img])
    pp._message({"ready": True, "task": "detect", "classes": project.classes, "arch": "yolov4-tiny", "input": 96,
                 "device": "cpu", "conf_threshold": 0.3})
    pp.pending[3] = [img]
    pp._message({"id": 3, "results": [{"path": img, "objects": [{"box": [1, 1, 20, 20], "cls": "circle", "conf": 0.9},
                                                                 {"box": [5, 5, 9, 9], "cls": "square", "conf": 0.1}],
                                       "counts": {"circle": 1, "square": 1}, "pred": "2 object", "conf": 0.9}]})
    pp.wanted = img
    pp._show_result(img)
    if HAVE_QT:
        assert len(pp._objects(pp.results[img])) == 1 and len(pp.view.shapes) == 1
    # .aimodel export dialog: result parsing and display (the export itself runs in another process)
    ad = importlib.import_module("aitawan_trainer.gui.aimodel_dialog")
    ok = ad.parse_result('DeprecationWarning: legacy\n{"ok": true, "path": "m.aimodel", "size": 2000000, '
                         '"checks": {"torchscript": "ok"}}\n')
    assert ok["ok"] and ad.parse_result("Traceback (most recent call last):\n boom")["ok"] is False
    assert ad.safe_name('line 1: "a/b"') == "line_1___a_b"
    dlg = ad.AimodelDialog(str(run.root), "yolo test", w)
    assert dlg.formats() == ["onnx", "torchscript"] or not HAVE_QT
    dlg.show_result(ok)
    dlg.show_result({"ok": False, "error": "ONNX output does not match"})
    project.save_annotation(rel, DetAnnotation(96, 96, [DetObject("box", "circle", [(1, 1), (9, 9)])]))
    if HAVE_QT:
        w.close()


def test_train_page_dinov2_modes(gui):
    """DINOv2: the 'how to train' row appears, mode / k go into the config and the preset lr follows the mode."""
    if not HAVE_QT:
        pytest.skip("needs PySide6")
    tp = train_page_mod().TrainPage()
    tp.split_combo.addItem("split_v1")
    assert not tp.mode_widget.isVisibleTo(tp)                       # resnet18: no mode row
    tp.model_combo.setCurrentIndex(tp.model_combo.findData("dinov2-vitb14"))
    assert tp.mode_widget.isVisibleTo(tp) and not tp.k_spin.isVisibleTo(tp)
    cfg = tp._current_config()
    assert (cfg.model.mode, cfg.model.init.kind, cfg.optim.lr) == ("linear", "pretrained", 1e-3)
    tp.mode_combo.setCurrentIndex(tp.mode_combo.findData("finetune_last_k"))
    tp.k_spin.setValue(2)
    assert tp.k_spin.isVisibleTo(tp)
    cfg = tp._current_config()
    assert (cfg.model.mode, cfg.model.k) == ("finetune_last_k", 2) and cfg.optim.lr == pytest.approx(3e-5)
    state = tp.form_state()
    tp.model_combo.setCurrentIndex(tp.model_combo.findData("dinov2-vitl14"))      # ViT-L: linear only
    assert [tp.mode_combo.itemData(i) for i in range(tp.mode_combo.count())] == ["linear"]
    tp.model_combo.setCurrentIndex(tp.model_combo.findData("resnet18"))
    assert not tp.mode_widget.isVisibleTo(tp) and tp._current_config().model.mode is None
    tp.restore_state(state)
    assert tp._arch() == "dinov2-vitb14" and (tp._mode(), tp._k()) == ("finetune_last_k", 2)
    tp.close()
