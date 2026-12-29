"""Theme and reusable widgets: colours for problems, background tasks, asynchronous thumbnail grid, charts."""

from __future__ import annotations

import html
import os
import sys
from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QObject,
    QPointF,
    QProcess,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThread,
    QThreadPool,
    QUrl,
    Signal,
)
from PySide6.QtGui import QColor, QDesktopServices, QFont, QImage, QImageReader, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QListView, QListWidget, QListWidgetItem, QSizePolicy, QWidget

ACCENT = "#00BCD4"
ERROR = "#FF5252"          # problems that must be fixed (red)
WARNING = "#FFB300"        # should be checked (amber)
OK = "#66BB6A"
LEVEL_COLOR = {"error": ERROR, "warning": WARNING, "info": "#90A4AE", "ok": OK}
LEVEL_ICON = {"error": "✖", "warning": "⚠", "info": "ℹ", "ok": "✔"}

QSS = """
QWidget { background: #1A2024; color: #ECEFF1; font-size: 13px;
          font-family: "Segoe UI", "Leelawadee UI", "Noto Sans Thai", sans-serif; }
QMainWindow, QTabWidget::pane { background: #1A2024; border: none; }
QTabBar::tab { background: #182024; color: #90A4AE; padding: 10px 26px; border: none; font-size: 14px;
               border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #ECEFF1; border-bottom: 2px solid #00BCD4; }
QTabBar::tab:disabled { color: #455A64; }
QGroupBox { border: 1px solid #2C3840; border-radius: 8px; margin-top: 14px; padding: 10px 8px 8px 8px;
            background: #1E272C; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #B0BEC5; }
QGroupBox > QWidget, QGroupBox > QLabel, QGroupBox > QCheckBox { background: #1E272C; }
QPushButton { background: #263238; border: 1px solid #37474F; border-radius: 6px; padding: 6px 14px; }
QPushButton:hover { border-color: #00BCD4; background: #2B3A41; }
QPushButton:pressed { background: #1F2A30; }
QPushButton:disabled { color: #546E7A; border-color: #2C3840; }
QPushButton[primary="true"] { background: #00BCD4; color: #0F1315; border: none; font-weight: 600; }
QPushButton[primary="true"]:disabled { background: #37474F; color: #78909C; }
QPushButton:checked { background: rgba(0,188,212,0.18); border: 1px solid #00BCD4; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {
    background: #0F1315; border: 1px solid #37474F; border-radius: 5px; padding: 4px 6px; }
QListWidget, QTableWidget { background: #1E272C; border: 1px solid #2C3840; border-radius: 6px;
                            alternate-background-color: #212B30; }
QListWidget::item:selected, QTableWidget::item:selected { background: #263238; color: #ECEFF1; }
QHeaderView::section { background: #182024; color: #90A4AE; border: none; padding: 5px; }
QProgressBar { background: #263238; border: none; border-radius: 5px; height: 10px; text-align: center; }
QProgressBar::chunk { background: #00BCD4; border-radius: 5px; }
QLabel[muted="true"] { color: #90A4AE; }
QLabel[title="true"] { font-size: 17px; font-weight: 600; }
QLabel[level="error"] { color: #FF5252; font-weight: 600; }
QLabel[level="warning"] { color: #FFB300; }
QLabel[level="ok"] { color: #66BB6A; }
QSplitter::handle { background: #263238; }
QSplitter::handle:hover { background: #00BCD4; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 18px; height: 18px; border: 2px solid #90A4AE; border-radius: 4px;
                       background: #ECEFF1; }
QCheckBox::indicator:hover { border-color: #00BCD4; }
QCheckBox::indicator:checked { background: #00BCD4; border-color: #00BCD4; image: url("@CHECK@"); }
QCheckBox::indicator:disabled { background: #455A64; border-color: #546E7A; }
QCheckBox:disabled { color: #607D8B; }
QScrollArea { border: none; }
QToolTip { background: #263238; color: #ECEFF1; border: 1px solid #455A64; }
"""
ASSETS = Path(__file__).resolve().parent / "assets"
QSS = QSS.replace("@CHECK@", (ASSETS / "check.svg").as_posix())


def primary(button):
    button.setProperty("primary", True)
    return button


def muted(label: QLabel) -> QLabel:
    label.setProperty("muted", True)
    return label


def title(label: QLabel) -> QLabel:
    label.setProperty("title", True)
    return label


# ---------------------------------------------------------------------------
# remembered folders for every file dialog (user settings)
# ---------------------------------------------------------------------------

_SETTINGS: list = []


def use_settings(settings) -> None:
    _SETTINGS[:] = [settings]


def _settings():
    if not _SETTINGS:
        from PySide6.QtCore import QSettings  # noqa: PLC0415

        _SETTINGS.append(QSettings("AiTawan", "Trainer"))
    return _SETTINGS[0]


def last_dir(key: str, fallback: str = "") -> str:
    value = _settings().value(f"dirs/{key}", fallback)
    return value if isinstance(value, str) else fallback


def remember_dir(key: str, path: str) -> None:
    if path:
        p = Path(path)
        _settings().setValue(f"dirs/{key}", str(p if p.is_dir() else p.parent))


def set_level(label: QLabel, text: str, level: str = "info") -> None:
    """Coloured status text: level error (red) / warning (amber) / ok (green) / info (normal)."""
    label.setProperty("level", level)
    label.setText(text)
    label.style().unpolish(label)
    label.style().polish(label)


PILL_COLORS = {"accent": ("#00BCD4", "#0F1315"), "ok": ("#66BB6A", "#0F1315"), "warning": ("#FFB300", "#0F1315"),
               "error": ("#FF5252", "#FFFFFF"), "info": ("#455A64", "#ECEFF1")}


def set_pill(label: QLabel, text: str, level: str = "info") -> None:
    """Rounded coloured badge, e.g. the state of a run."""
    bg, fg = PILL_COLORS.get(level, PILL_COLORS["info"])
    label.setText(text)
    label.setStyleSheet(f"background: {bg}; color: {fg}; border-radius: 11px; padding: 3px 12px; "
                        "font-weight: 700; font-size: 13px;")


def level_html(level: str, text: str) -> str:
    color = LEVEL_COLOR.get(level, "#ECEFF1")
    weight = "600" if level == "error" else "400"
    return (f"<span style='color:{color}; font-weight:{weight}'>{LEVEL_ICON.get(level, '')} "
            f"{html.escape(text)}</span>")


def fill_issue_list(widget: QListWidget, issues, ok_text: str = "ไม่พบปัญหา") -> None:
    """Show problems with colours: red = error, amber = warning."""
    widget.clear()
    if not issues:
        item = QListWidgetItem(f"{LEVEL_ICON['ok']}  {ok_text}")
        item.setForeground(QColor(OK))
        widget.addItem(item)
        return
    order = {"error": 0, "warning": 1, "info": 2}
    for issue in sorted(issues, key=lambda i: order.get(i.level, 3)):
        item = QListWidgetItem(f"{LEVEL_ICON.get(issue.level, '')}  {issue.message}")
        item.setForeground(QColor(LEVEL_COLOR.get(issue.level, "#ECEFF1")))
        if issue.level == "error":
            f = item.font()
            f.setBold(True)
            item.setFont(f)
        widget.addItem(item)


def reveal_in_explorer(path: str | Path) -> None:
    """Open the folder of ``path`` with the file selected (Windows) or just the folder (other systems)."""
    p = Path(path)
    if sys.platform == "win32" and p.exists():
        proc = QProcess()
        proc.setProgram("explorer.exe")
        proc.setNativeArguments(f'/select,"{os.path.normpath(str(p))}"')   # Windows-only API
        proc.startDetached()
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p if p.is_dir() else p.parent)))


class BackgroundTask(QThread):
    """Runs ``fn(progress, cancelled)`` outside the GUI thread. ``fn`` must not touch widgets.

    Every signal carries the task itself, so a receiver can ignore a late result of a task it already
    replaced. Receivers must be bound methods of GUI objects, connected with QueuedConnection."""

    progressed = Signal(object, int)
    succeeded = Signal(object, object)
    failed = Signal(object, str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):  # noqa: D401 - QThread API
        try:
            result = self.fn(lambda n: self.progressed.emit(self, n), self.isInterruptionRequested)
        except Exception as exc:  # noqa: BLE001 - reported to the GUI
            name = type(exc).__name__
            self.failed.emit(self, "ยกเลิกแล้ว" if name == "ScanCancelled" else str(exc) or name)
            return
        self.succeeded.emit(self, result)


# ---------------------------------------------------------------------------
# thumbnails: decoded in a thread pool at reduced size, only for the visible items
# ---------------------------------------------------------------------------


def read_scaled(path: str, size: int) -> QImage:
    reader = QImageReader(path)
    reader.setAutoTransform(False)          # same pixels the model sees (EXIF rotation ignored)
    src = reader.size()
    if src.isValid() and src.width() > 0 and src.height() > 0:
        scale = min(size / src.width(), size / src.height(), 1.0)
        reader.setScaledSize(QSize(max(1, int(src.width() * scale)), max(1, int(src.height() * scale))))
    return reader.read()


class _ThumbSignals(QObject):
    loaded = Signal(str, int, QImage)
    skipped = Signal(str, int)


class _ThumbJob(QRunnable):
    def __init__(self, path: str, size: int, signals: _ThumbSignals, alive):
        super().__init__()
        self.path, self.size, self.signals, self.alive = path, size, signals, alive

    def run(self):
        if not self.alive():                 # the grid moved on (other class / page): skip the decode
            self.signals.skipped.emit(self.path, self.size)
            return
        try:
            img = read_scaled(self.path, self.size)
        except Exception:  # noqa: BLE001
            img = QImage()
        self.signals.loaded.emit(self.path, self.size, img)


class ThumbCache(QObject):
    """Shared LRU cache of thumbnails + a small thread pool. ``ready(path)`` is emitted when one is loaded.
    Decoding happens in pool threads (QImage); QPixmap is created only here, in the GUI thread."""

    ready = Signal(str)
    _instance = None

    def __init__(self, capacity: int = 1500):
        super().__init__()
        self.capacity = capacity
        self.pix: OrderedDict[tuple[str, int], QPixmap] = OrderedDict()
        self.pending: set[tuple[str, int]] = set()
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(max(2, min(6, (os.cpu_count() or 4) - 1)))
        self.signals = _ThumbSignals()
        self.signals.loaded.connect(self._loaded)       # bound methods of a GUI-thread object: queued
        self.signals.skipped.connect(self._skipped)

    @classmethod
    def get(cls) -> ThumbCache:
        if cls._instance is None:
            cls._instance = ThumbCache()
        return cls._instance

    def pixmap(self, path: str, size: int, alive) -> QPixmap | None:
        key = (path, size)
        pm = self.pix.get(key)
        if pm is not None:
            self.pix.move_to_end(key)
            return pm
        if key not in self.pending:
            self.pending.add(key)
            self.pool.start(_ThumbJob(path, size, self.signals, alive))
        return None

    def shutdown(self) -> None:
        """Called when the application quits: finish the pool before Qt objects go away."""
        self.pool.clear()
        self.pool.waitForDone(3000)
        self.pix.clear()

    def _skipped(self, path: str, size: int):
        self.pending.discard((path, size))

    def _loaded(self, path: str, size: int, img: QImage):
        key = (path, size)
        self.pending.discard(key)
        pm = QPixmap.fromImage(img) if not img.isNull() else QPixmap()
        self.pix[key] = pm
        while len(self.pix) > self.capacity:
            self.pix.popitem(last=False)
        self.ready.emit(path)


class ThumbModel(QAbstractListModel):
    """Thumbnails are requested only when the view asks for them (the visible items).

    Two ways to fill it:
    * ``set_items([(path, caption, tooltip), ...])`` for short lists (results, predictions)
    * ``set_rels(root, rels)`` for a whole class (100 000+): only strings are stored, paths are built on demand
    """

    PathRole = Qt.ItemDataRole.UserRole + 1

    def __init__(self, size: int = 128, parent=None):
        super().__init__(parent)
        self.size = size
        self.items: list[tuple[str, str, str]] | None = []
        self.root = ""
        self.rels: list[str] = []
        self.requested: dict[str, int] = {}          # path -> row, only for rows the view asked for
        self.token = object()
        self.cache = ThumbCache.get()
        self.cache.ready.connect(self._ready)
        self._placeholder = QPixmap(size, size)
        self._placeholder.fill(QColor("#0F1315"))
        self._broken = QPixmap(size, size)
        self._broken.fill(QColor("#4E1F1F"))

    def _reset(self, items, root: str, rels: list[str]) -> None:
        self.beginResetModel()
        self.token = object()                         # queued jobs of the previous content are skipped
        self.items, self.root, self.rels = items, root, rels
        self.requested = {}
        self.endResetModel()

    def set_items(self, items: list[tuple[str, str, str]]) -> None:
        self._reset(list(items), "", [])

    def set_rels(self, root: str, rels: list[str]) -> None:
        self._reset(None, str(root).rstrip("/\\"), rels)

    def update_entry(self, row: int, caption: str, tip: str | None = None) -> None:
        """Change the caption (and tooltip) of one item of a ``set_items`` list."""
        if self.items is None or not 0 <= row < len(self.items):
            return
        path, _, old_tip = self.items[row]
        self.items[row] = (path, caption, old_tip if tip is None else tip)
        idx = self.index(row)
        self.dataChanged.emit(idx, idx, [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole])

    def entry(self, row: int) -> tuple[str, str, str]:
        if self.items is not None:
            return self.items[row]
        rel = self.rels[row]
        path = self.root + os.sep + rel.replace("/", os.sep)
        return path, rel.rpartition("/")[2], rel

    def count(self) -> int:
        return len(self.items) if self.items is not None else len(self.rels)

    def rowCount(self, parent=QModelIndex()):  # noqa: N802, B008 - Qt API
        return 0 if parent.isValid() else self.count()

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or index.row() >= self.count():
            return None
        path, caption, tip = self.entry(index.row())
        if role == Qt.ItemDataRole.DisplayRole:
            return caption
        if role == Qt.ItemDataRole.DecorationRole:
            token = self.token
            pm = self.cache.pixmap(path, self.size, lambda: self.token is token)
            if pm is None:
                self.requested[path] = index.row()
                return self._placeholder
            return pm if not pm.isNull() else self._broken
        if role == Qt.ItemDataRole.ToolTipRole:
            return tip or path
        if role == self.PathRole:
            return path
        return None

    def _ready(self, path: str):
        row = self.requested.pop(path, None)
        if row is not None and row < self.count():
            idx = self.index(row)
            self.dataChanged.emit(idx, idx, [Qt.ItemDataRole.DecorationRole])


class ThumbGrid(QListView):
    """Icon grid backed by ThumbModel."""

    def __init__(self, size: int = 128, parent=None):
        super().__init__(parent)
        self.thumbs = ThumbModel(size, self)
        self.setModel(self.thumbs)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setIconSize(QSize(size, size))
        self.setGridSize(QSize(size + 24, size + 40))
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setWordWrap(True)
        self.setSelectionMode(QListView.SelectionMode.SingleSelection)
        self.setStyleSheet("QListView { background: #1E272C; border: 1px solid #2C3840; border-radius: 6px; }"
                           "QListView::item:selected { background: rgba(0,188,212,0.35); "
                           "border: 2px solid #00BCD4; border-radius: 4px; }")

    def set_items(self, items: list[tuple[str, str, str]]) -> None:
        self.thumbs.set_items(items)

    def set_rels(self, root: str, rels: list[str]) -> None:
        self.thumbs.set_rels(root, rels)

    def path_at(self, row: int) -> str | None:
        if 0 <= row < self.thumbs.count():
            return self.thumbs.entry(row)[0]
        return None

    def current_row(self) -> int:
        idx = self.currentIndex()
        return idx.row() if idx.isValid() else -1

    def select_row(self, row: int) -> None:
        if 0 <= row < self.thumbs.count():
            idx = self.thumbs.index(row)
            self.setCurrentIndex(idx)
            self.scrollTo(idx)


class ImageView(QLabel):
    """Shows an image scaled to fit, keeping the aspect ratio."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pix: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)  # no resize feedback loop
        self.setStyleSheet("background: #0F1315; border-radius: 6px; color: #78909C;")

    def set_image(self, path: str | None, max_side: int = 2048) -> None:
        """Decoded at reduced size (large camera images open quickly)."""
        self._pix = QPixmap.fromImage(read_scaled(path, max_side)) if path else None
        self._empty = "ไม่มีภาพ"
        if self._pix is not None and self._pix.isNull():
            self._pix = None
            self._empty = "เปิดภาพไม่ได้"
        self._refresh()

    def set_qimage(self, img: QImage) -> None:
        self._pix = QPixmap.fromImage(img) if not img.isNull() else None
        self._empty = "ไม่มีภาพ"
        self._refresh()

    def _refresh(self) -> None:
        if self._pix is None:
            self.clear()
            self.setText(getattr(self, "_empty", "ไม่มีภาพ"))
            return
        self.setPixmap(self._pix.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                        Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._refresh()


class LineChart(QWidget):
    """Minimal line chart: several series of (x, y) points, auto-scaled."""

    def __init__(self, title_text: str, parent=None):
        super().__init__(parent)
        self.title = title_text
        self.series: dict[str, tuple[str, list[tuple[float, float]]]] = {}
        self.marker: tuple[float, float] | None = None
        self.setMinimumHeight(200)

    def set_series(self, name: str, color: str, points: list[tuple[float, float]]) -> None:
        self.series[name] = (color, points)
        self.update()

    def clear(self) -> None:
        self.series.clear()
        self.marker = None
        self.update()

    def paintEvent(self, event):  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#1E272C"))
        font = QFont(self.font())
        font.setPointSize(9)
        p.setFont(font)
        left, top, right, bottom = 48, 28, 12, 26
        plot = QRectF(left, top, max(10, self.width() - left - right), max(10, self.height() - top - bottom))
        p.setPen(QColor("#B0BEC5"))
        p.drawText(QPointF(8, 18), self.title)
        x = 8 + p.fontMetrics().horizontalAdvance(self.title) + 16
        for name, (color, _) in self.series.items():
            p.fillRect(QRectF(x, 11, 14, 3), QColor(color))
            p.drawText(QPointF(x + 18, 18), name)
            x += 18 + p.fontMetrics().horizontalAdvance(name) + 14
        pts = [pt for _, (_, s) in self.series.items() for pt in s]
        p.setPen(QPen(QColor("#37474F"), 1))
        p.drawRect(plot)
        if not pts:
            p.setPen(QColor("#78909C"))
            p.drawText(plot, Qt.AlignmentFlag.AlignCenter, "ยังไม่มีข้อมูล")
            p.end()
            return
        xs = [a for a, _ in pts]
        ys = [b for _, b in pts]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(0.0, min(ys)), max(ys)
        if x1 == x0:
            x1 = x0 + 1
        if y1 == y0:
            y1 = y0 + 1

        def to_px(a, b):
            return QPointF(plot.left() + (a - x0) / (x1 - x0) * plot.width(),
                           plot.bottom() - (b - y0) / (y1 - y0) * plot.height())

        p.setPen(QColor("#78909C"))
        p.drawText(QPointF(4, plot.top() + 10), f"{y1:.3g}")
        p.drawText(QPointF(4, plot.bottom()), f"{y0:.3g}")
        p.drawText(QPointF(plot.left(), plot.bottom() + 18), f"{x0:g}")
        p.drawText(QPointF(plot.right() - 40, plot.bottom() + 18), f"{x1:g}")
        p.setPen(QPen(QColor("#263238"), 1, Qt.PenStyle.DashLine))
        for i in range(1, 4):                                   # light horizontal grid
            y = plot.top() + plot.height() * i / 4
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        for _, (color, s) in self.series.items():
            if len(s) < 1:
                continue
            path = QPainterPath(to_px(*s[0]))
            for a, b in s[1:]:
                path.lineTo(to_px(a, b))
            p.setPen(QPen(QColor(color), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            if len(s) <= 60:                                    # few points (per epoch): show them
                p.setBrush(QColor(color))
                for a, b in s:
                    p.drawEllipse(to_px(a, b), 3, 3)
                p.setBrush(Qt.BrushStyle.NoBrush)
            last = to_px(*s[-1])
            p.setPen(QColor(color))
            p.drawText(QPointF(min(last.x() + 6, plot.right() - 50), max(last.y() - 6, plot.top() + 12)),
                       f"{s[-1][1]:.4g}")
        if self.marker:
            p.setPen(QPen(QColor("#FFFFFF"), 2))
            p.setBrush(QColor("#0F1315"))
            p.drawEllipse(to_px(*self.marker), 4, 4)
        p.end()


class ProbBars(QWidget):
    """Horizontal bars of the top-k class probabilities (the first one highlighted)."""

    def __init__(self, parent=None, k: int = 5):
        super().__init__(parent)
        self.k = k
        self.rows: list[tuple[str, float]] = []
        self.setMinimumHeight(26 * k + 8)

    def set_probs(self, probs: dict[str, float] | None) -> None:
        self.rows = sorted((probs or {}).items(), key=lambda kv: kv[1], reverse=True)[: self.k]
        self.update()

    def paintEvent(self, event):  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        label_w = 160
        for i, (name, v) in enumerate(self.rows):
            y = 4 + i * 26
            p.setPen(QColor("#ECEFF1" if i == 0 else "#B0BEC5"))
            p.drawText(QRectF(0, y, label_w - 8, 22), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                       p.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, label_w - 10))
            full = max(10, self.width() - label_w - 60)
            p.fillRect(QRectF(label_w, y + 4, full, 14), QColor("#263238"))
            p.fillRect(QRectF(label_w, y + 4, full * max(0.0, min(1.0, v)), 14),
                       QColor(ACCENT if i == 0 else "#546E7A"))
            p.setPen(QColor("#ECEFF1"))
            p.drawText(QRectF(label_w + full + 6, y, 54, 22), Qt.AlignmentFlag.AlignVCenter, f"{v * 100:.1f}%")
        p.end()


# ---------------------------------------------------------------------------
# detection drawing
# ---------------------------------------------------------------------------

CLASS_COLORS = ["#FF5252", "#40C4FF", "#69F0AE", "#FFD740", "#E040FB", "#FF6E40", "#B2FF59", "#18FFFF",
                "#FF4081", "#7C4DFF", "#EEFF41", "#64FFDA", "#FFAB40", "#536DFE", "#F48FB1", "#A1887F"]


def class_color(index: int) -> str:
    return CLASS_COLORS[index % len(CLASS_COLORS)] if index >= 0 else "#B0BEC5"


class BoxImageView(QWidget):
    """Image (fit to the widget) with boxes / polygons drawn on top - for results and predictions.
    shapes: [{"points": [(x, y), ...] or "box": [x1, y1, x2, y2], "color": "#rrggbb", "text": str,
              "dashed": bool}] in original image pixels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.img: QImage | None = None
        self.shapes: list[dict] = []
        self.empty_text = "ไม่มีภาพ"
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(self, path: str | None) -> None:
        self.img = None
        if path:
            reader = QImageReader(path)
            reader.setAutoTransform(False)
            img = reader.read()
            self.img = None if img.isNull() else img
            self.empty_text = "เปิดภาพไม่ได้" if self.img is None else ""
        else:
            self.empty_text = "ไม่มีภาพ"
        self.shapes = []
        self.update()

    def set_shapes(self, shapes: list[dict]) -> None:
        self.shapes = shapes
        self.update()

    def paintEvent(self, event):  # noqa: N802 - Qt API
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0F1315"))
        if self.img is None:
            p.setPen(QColor("#78909C"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.empty_text)
            p.end()
            return
        s = min(self.width() / self.img.width(), self.height() / self.img.height())
        w, h = self.img.width() * s, self.img.height() * s
        ox, oy = (self.width() - w) / 2, (self.height() - h) / 2
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(QRectF(ox, oy, w, h), self.img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(self.font())
        font.setPointSize(9)
        font.setBold(True)
        p.setFont(font)
        for sh in self.shapes:
            pts = sh.get("points")
            if pts is None:
                x1, y1, x2, y2 = sh["box"][:4]
                pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            path = QPainterPath(QPointF(ox + pts[0][0] * s, oy + pts[0][1] * s))
            for x, y in pts[1:]:
                path.lineTo(QPointF(ox + x * s, oy + y * s))
            path.closeSubpath()
            color = QColor(sh.get("color", ACCENT))
            pen = QPen(color, 2, Qt.PenStyle.DashLine if sh.get("dashed") else Qt.PenStyle.SolidLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            text = sh.get("text")
            if text:
                tx = ox + min(x for x, _ in pts) * s
                ty = oy + min(y for _, y in pts) * s
                tw = p.fontMetrics().horizontalAdvance(text) + 8
                th = p.fontMetrics().height() + 2
                ty = ty - th if ty - th >= 0 else ty
                p.fillRect(QRectF(tx, ty, tw, th), color)
                p.setPen(QColor("#0F1315"))
                p.drawText(QRectF(tx + 4, ty, tw, th), Qt.AlignmentFlag.AlignVCenter, text)
        p.end()
