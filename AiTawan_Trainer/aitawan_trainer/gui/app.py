"""AiTawan Trainer - main window.  Run:  python -m aitawan_trainer.gui   (or  aitawan-trainer-gui)

Autosave / recovery
* the forms (Split, New run incl. advanced values, selected class) are saved to <project>/.studio/ui_state.json
  half a second after every change and when the window closes; they are restored when the project opens
* the last project re-opens at start (QSettings), with the window size and the tab that was open
* labels are the folders themselves and every run keeps its own files, so a crash loses nothing else
* unexpected errors are written to the error log and shown in red instead of closing the program;
  hard crashes (e.g. a driver fault) are written by faulthandler to the same folder
"""

from __future__ import annotations

import faulthandler
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSettings, QThread, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QMessageBox, QStackedWidget, QTabWidget

from aitawan_dataset.class_folders import ClassFolderProject
from aitawan_dataset.detection import DetectProject
from aitawan_trainer import COMPANY_NAME, PRODUCT_NAME, __version__
from aitawan_trainer.gui import logic
from aitawan_trainer.gui.detect_label_page import DetectLabelPage
from aitawan_trainer.gui.label_page import LabelPage
from aitawan_trainer.gui.predict_page import PredictPage
from aitawan_trainer.gui.project_page import ProjectPage
from aitawan_trainer.gui.results_page import ResultsPage
from aitawan_trainer.gui.split_page import SplitPage
from aitawan_trainer.gui.train_page import TrainPage
from aitawan_trainer.gui.widgets import QSS, ThumbCache, set_level, use_settings

MAX_RECENT = 10


def log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    d = Path(base) / "AiTawan" / "trainer" / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


class MainWindow(QMainWindow):
    def __init__(self, project_path: str | None = None, settings: QSettings | None = None):
        super().__init__()
        self.settings = settings if settings is not None else QSettings("AiTawan", "Trainer")
        use_settings(self.settings)                      # remembered folders of all file dialogs
        self.project: ClassFolderProject | None = None
        self._restoring = False
        self.setWindowTitle(f"{PRODUCT_NAME} {__version__} — {COMPANY_NAME}")
        self.resize(1440, 900)
        self.setMinimumSize(900, 560)
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.project_page = ProjectPage()
        self.class_label_page = LabelPage()
        self.detect_label_page = DetectLabelPage()
        self.label_stack = QStackedWidget()
        self.label_stack.addWidget(self.class_label_page)
        self.label_stack.addWidget(self.detect_label_page)
        self.label_page = self.class_label_page          # the page of the open project's task
        self.split_page = SplitPage()
        self.train_page = TrainPage()
        self.results_page = ResultsPage()
        self.predict_page = PredictPage()
        for page, name in ((self.project_page, "Project"), (self.label_stack, "Label"), (self.split_page, "Split"),
                           (self.train_page, "Train"), (self.results_page, "Results"),
                           (self.predict_page, "Predict")):
            self.tabs.addTab(page, name)
        for i in range(1, self.tabs.count()):
            self.tabs.setTabEnabled(i, False)
        self.status = QLabel("")
        self.statusBar().addWidget(self.status, 1)

        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(500)
        self.save_timer.timeout.connect(self.save_state)

        self.project_page.project_opened.connect(self._project_opened)
        self.project_page.scan_changed.connect(self._scan_changed)
        self.split_page.splits_changed.connect(self.train_page.refresh_splits)
        self.train_page.open_results.connect(self._open_results)
        self.results_page.fix_label.connect(self._fix_label)
        self.train_page.model_exported.connect(self._model_exported)
        for sig in (self.train_page.state_changed, self.split_page.state_changed,
                    self.class_label_page.state_changed, self.detect_label_page.state_changed):
            sig.connect(self._schedule_save)
        self.detect_label_page.annotations_changed.connect(self.project_page.mark_stats_dirty)
        self.project_page.annotations_locked.connect(self.detect_label_page.set_import_lock)
        self.tabs.currentChanged.connect(self._tab_changed)

        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        self.project_page.set_recent(self._recent())
        models = self.settings.value("custom_models", [])
        self.predict_page.set_custom_models([models] if isinstance(models, str) else list(models or []))
        path = project_path or self.settings.value("last_project", "", type=str)
        if path and (ClassFolderProject.is_project(path) or DetectProject.is_project(path)):
            self.project_page.open_path(path)
        elif project_path:
            self.project_page.open_path(project_path)

    # ------------------------------------------------------------------ recent projects
    def _recent(self) -> list[str]:
        value = self.settings.value("recent", [])
        if isinstance(value, str):
            value = [value]
        return [p for p in (value or []) if p]

    def _remember(self, path: str) -> None:
        recent = [path] + [p for p in self._recent() if os.path.normcase(p) != os.path.normcase(path)]
        self.settings.setValue("recent", recent[:MAX_RECENT])
        self.settings.setValue("last_project", path)
        self.project_page.set_recent(recent[:MAX_RECENT])

    # ------------------------------------------------------------------ project
    def _project_opened(self, project: ClassFolderProject):
        if self.project is not None and self.project.root != project.root:
            self.save_state()
        self.project = project
        state = logic.load_ui_state(project)
        self._restoring = True
        try:
            for i in range(1, self.tabs.count()):
                self.tabs.setTabEnabled(i, True)
            detect = isinstance(project, DetectProject)
            self.label_page = self.detect_label_page if detect else self.class_label_page
            self.label_stack.setCurrentWidget(self.label_page)
            self.label_page.set_project(project)
            self.split_page.set_project(project)
            self.split_page.restore_state(state.get("split_form", {}))
            self.train_page.set_project(project, state.get("train_form"))
            self.results_page.set_project(project)
            self.predict_page.set_project(project)
        finally:
            self._restoring = False
        self._pending_label = state.get("label", {})
        self.setWindowTitle(f"{PRODUCT_NAME} {__version__} — {COMPANY_NAME} - {project.root}")
        self.show_status(str(project.root))
        self._remember(str(project.root))
        if state.get("train_form"):
            self.show_status(f"{project.root} · กู้คืนค่าที่ตั้งไว้ล่าสุดแล้ว", "ok")
        tab = state.get("tab")
        if isinstance(tab, int) and 0 <= tab < self.tabs.count():
            self.tabs.setCurrentIndex(tab)

    def _scan_changed(self, scan):
        pending = getattr(self, "_pending_label", {}) or {}
        self._pending_label = {}
        if self.label_page is self.detect_label_page:
            self.label_page.set_scan(scan, keep_image=pending.get("image"))
        else:
            self.label_page.set_scan(scan, keep_class=pending.get("class"), keep_image=pending.get("image"))
        self.split_page.set_scan(scan)

    def _tab_changed(self, index: int):
        self.detect_label_page.save_now()               # an edit is never lost when leaving the Label tab
        page = self.tabs.widget(index)
        if page is self.project_page:
            self.project_page.refresh()
        elif page is self.results_page or page is self.predict_page:
            page.refresh()
        elif page is self.split_page:
            self.split_page.refresh(select=self.split_page.existing.currentText() or None)
        elif page is self.train_page:
            self.train_page.refresh_splits()
        elif page is self.label_stack and self.label_page is self.detect_label_page:
            self.detect_label_page.canvas.setFocus()       # shortcuts work without clicking the image first
        self._schedule_save()

    def _open_results(self, run_id: str):
        self.results_page.refresh(select=run_id)
        self.tabs.setCurrentWidget(self.results_page)

    def _fix_label(self, path: str):
        if self.label_page.select_path(path):
            self.tabs.setCurrentWidget(self.label_stack)
        else:
            self.show_status(f"ภาพนี้ไม่อยู่ในโฟลเดอร์ภาพของ project: {path}", "error")

    # ------------------------------------------------------------------ autosave
    def _schedule_save(self):
        if not self._restoring and self.project is not None:
            self.save_timer.start()

    def save_state(self):
        if self.project is None:
            return
        try:
            logic.save_ui_state(self.project, {
                "tab": self.tabs.currentIndex(),
                "train_form": self.train_page.form_state(),
                "split_form": self.split_page.form_state(),
                "label": {"class": getattr(self.label_page, "current_class", None),
                          "image": self.label_page.current_rel()},
            })
        except OSError as exc:
            self.show_status(f"บันทึกค่าอัตโนมัติไม่ได้: {exc}", "error")

    def show_status(self, text: str, level: str = "info"):
        set_level(self.status, text, level)

    def _model_exported(self, model_json: str):
        inside = self.project is not None and Path(model_json).resolve().is_relative_to(self.project.runs_dir.resolve())
        if inside:                                         # listed already by the Predict page
            self.predict_page.refresh()
            self.show_status(f"export model แล้ว: {model_json}", "ok")
            return
        paths = [model_json] + [p for p in self.predict_page.custom_models if p != model_json]
        self.predict_page.set_custom_models(paths[:20])
        self.settings.setValue("custom_models", self.predict_page.custom_models)
        self.show_status(f"export model แล้ว: {model_json}", "ok")

    def closeEvent(self, event):  # noqa: N802 - Qt API
        self.detect_label_page.save_now()
        self.predict_page.shutdown()
        self.settings.setValue("custom_models", self.predict_page.custom_models)
        self.save_timer.stop()
        self.save_state()
        self.settings.setValue("geometry", self.saveGeometry())
        self.project_page.shutdown()
        super().closeEvent(event)


def install_error_handlers(window_ref: list) -> Path:
    """Log unexpected exceptions and show them in red instead of closing the program."""
    log = log_dir() / "gui-errors.log"
    crash = open(log_dir() / "gui-crash.log", "a", encoding="utf-8")  # noqa: SIM115 - kept open for faulthandler
    faulthandler.enable(crash)
    shown: set[str] = set()

    def show_box(exc_type, exc, text):
        win = window_ref[0]
        box = QMessageBox(win)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("เกิดข้อผิดพลาด")
        box.setText(f"<b style='color:#FF5252'>เกิดข้อผิดพลาดที่ไม่คาดคิด: {exc_type.__name__}</b>")
        box.setInformativeText(f"{exc}\n\nโปรแกรมยังทำงานต่อได้ และบันทึกค่าที่ตั้งไว้แล้ว\n"
                               f"รายละเอียดอยู่ใน {log}")
        box.setDetailedText(text)
        box.exec()

    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} ===\n{text}")
        except OSError:
            pass
        if sys.__stderr__ is not None:
            sys.__stderr__.write(text)
        app = QApplication.instance()
        if not window_ref or app is None or QThread.currentThread() is not app.thread():
            return                       # only logged when it happens outside the GUI thread
        win = window_ref[0]
        try:
            win.save_state()
        except Exception:  # noqa: BLE001 - the autosave itself may be what failed
            pass
        win.show_status(f"เกิดข้อผิดพลาด: {exc} (บันทึกไว้ที่ {log})", "error")
        key = text.strip().splitlines()[-1] if text.strip() else repr(exc)
        if key in shown:                 # e.g. a timer repeating the same error: show the dialog once
            return
        shown.add(key)
        QTimer.singleShot(0, lambda: show_box(exc_type, exc, text))   # outside the failing slot / paint

    sys.excepthook = hook
    return log


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    app = QApplication(argv)
    app.setOrganizationName("AiTawan")          # internal: keeps the saved settings of earlier versions
    app.setApplicationName("Trainer")
    app.setApplicationDisplayName(PRODUCT_NAME)
    icon = Path(__file__).resolve().parent / "assets" / "app.png"
    if icon.is_file():
        app.setWindowIcon(QIcon(str(icon)))
    app.setStyleSheet(QSS)
    ref: list = []
    install_error_handlers(ref)
    app.aboutToQuit.connect(ThumbCache.get().shutdown)
    win = MainWindow(argv[1] if len(argv) > 1 else None)
    ref.append(win)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
