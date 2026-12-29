"""Label page for object detection: draw boxes and polygons, edit, classes, autosave.

Tools:   V select / edit    B box (drag)    P polygon (click points; double-click, Enter or right-click closes)
Edit:    drag an object to move it, drag box handles / polygon points, double-click a polygon edge = new point,
         right-click a polygon point = delete it, Del = delete the object, 1-9 = class, Ctrl+Z / Ctrl+Y
Images:  A / D (or the list), N = "nothing to detect in this image" (empty ground truth)
View:    mouse wheel = zoom, middle button or Space + drag = pan, F = fit

Every change is saved automatically (1 s after the last edit and when the image changes) to
<project>/annotations/<image>.txt.
"""

from __future__ import annotations

import math
import time

from PySide6.QtCore import QAbstractListModel, QModelIndex, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QImageReader,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from aitawan_dataset.class_folders import ProjectError
from aitawan_dataset.detection import AnnotationError, DetectProject, DetObject
from aitawan_trainer.gui.annotate import AnnotationDoc, box_handles
from aitawan_trainer.gui.widgets import class_color, muted, set_level, title

HANDLE = 5            # px on screen
SAVE_DELAY_MS = 1000
IMAGE_LIMIT_MB = 1024  # QImageReader refuses larger images by default (256 MB = about 8000 x 8000 RGBA)


def _raise_image_limit():
    try:
        if QImageReader.allocationLimit() < IMAGE_LIMIT_MB:
            QImageReader.setAllocationLimit(IMAGE_LIMIT_MB)
    except (AttributeError, TypeError):      # older Qt
        pass


class Canvas(QWidget):
    changed = Signal()                 # the annotation was modified
    selection_changed = Signal()
    message = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(400, 300)
        self.img = None
        self.pix = None                          # the image as a pixmap (fast to draw)
        self._scaled: tuple[float, object] | None = None    # (scale, smoothly scaled pixmap) when zoomed out
        self.zoomed = False                      # the user zoomed / panned: a resize keeps the view
        self.locked = False                      # editing disabled (annotation file unreadable / import running)
        self.doc: AnnotationDoc | None = None
        self.classes: list[str] = []
        self.current_class = ""
        self.tool = "box"
        self.scale = 1.0
        self.offset = QPointF(0, 0)
        self.mouse = QPointF(0, 0)
        self.drag: dict | None = None            # what the left button is doing
        self.poly: list[tuple[float, float]] = []
        self.space = False
        self.empty_text = "ยังไม่ได้เลือกภาพ"
        self.locked_text = "แก้ไขภาพนี้ไม่ได้"

    # -- data ----------------------------------------------------------------------------
    def set_image(self, path: str | None, doc: AnnotationDoc | None):
        self.img = self.pix = self._scaled = None
        self.empty_text = "ยังไม่ได้เลือกภาพ"
        if path:
            _raise_image_limit()
            reader = QImageReader(path)
            reader.setAutoTransform(False)          # pixels as stored in the file (same as training)
            img = reader.read()
            if not img.isNull():
                self.img = img.convertToFormat(QImage.Format.Format_RGB32)
                self.pix = QPixmap.fromImage(self.img)
            self.empty_text = "เปิดภาพไม่ได้" if self.img is None else ""
        self.doc = doc if self.img is not None else None
        self.poly = []
        self.drag = None
        self.fit()

    def fit(self):
        self.zoomed = False
        if self.img is None:
            self.update()
            return
        s = min(self.width() / self.img.width(), self.height() / self.img.height()) * 0.98
        self.scale = max(s, 1e-3)
        self.offset = QPointF((self.width() - self.img.width() * s) / 2, (self.height() - self.img.height() * s) / 2)
        self.update()

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if not self.zoomed:
            self.fit()

    def to_img(self, p: QPointF) -> tuple[float, float]:
        return (p.x() - self.offset.x()) / self.scale, (p.y() - self.offset.y()) / self.scale

    def to_screen(self, x: float, y: float) -> QPointF:
        return QPointF(self.offset.x() + x * self.scale, self.offset.y() + y * self.scale)

    def set_tool(self, tool: str):
        self.tool = tool
        self.poly = []
        self.drag = None
        self.setCursor(Qt.CursorShape.ArrowCursor if tool == "select" else Qt.CursorShape.CrossCursor)
        self.update()

    def color_of(self, cls: str) -> QColor:
        return QColor(class_color(self.classes.index(cls) if cls in self.classes else -1))

    # -- painting ------------------------------------------------------------------------------
    def paintEvent(self, event):  # noqa: N802 - Qt API
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0F1315"))
        if self.img is None or self.doc is None:
            p.setPen(QColor("#78909C"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.empty_text)
            p.end()
            return
        target = QRectF(self.offset.x(), self.offset.y(), self.img.width() * self.scale,
                        self.img.height() * self.scale)
        if self.scale < 1:
            # zoomed out: scale once with a good filter and reuse it (a large photo is slow to filter every repaint)
            if self._scaled is None or self._scaled[0] != self.scale:
                self._scaled = (self.scale, self.pix.scaled(max(1, round(target.width())),
                                                            max(1, round(target.height())),
                                                            Qt.AspectRatioMode.IgnoreAspectRatio,
                                                            Qt.TransformationMode.SmoothTransformation))
            p.drawPixmap(target.topLeft(), self._scaled[1])
        else:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale < 2)
            p.drawPixmap(target, self.pix, QRectF(self.pix.rect()))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(self.font())
        font.setPointSize(9)
        font.setBold(True)
        p.setFont(font)
        for i, o in enumerate(self.doc.objects):
            sel = i == self.doc.selected
            color = self.color_of(o.cls)
            pts = o.polygon()
            path = QPainterPath(self.to_screen(*pts[0]))
            for x, y in pts[1:]:
                path.lineTo(self.to_screen(x, y))
            path.closeSubpath()
            fill = QColor(color)
            fill.setAlpha(70 if sel else 35)
            p.setBrush(fill)
            p.setPen(QPen(color, 3 if sel else 2))
            p.drawPath(path)
            x1, y1, _, _ = o.bbox()
            tl = self.to_screen(x1, y1)
            text = o.cls if o.kind == "box" else f"{o.cls} ◆"
            tw = p.fontMetrics().horizontalAdvance(text) + 8
            th = p.fontMetrics().height() + 2
            ty = tl.y() - th if tl.y() - th >= 0 else tl.y()
            p.fillRect(QRectF(tl.x(), ty, tw, th), color)
            p.setPen(QColor("#0F1315"))
            p.drawText(QRectF(tl.x() + 4, ty, tw, th), Qt.AlignmentFlag.AlignVCenter, text)
            if sel:
                p.setPen(QPen(QColor("#FFFFFF"), 1))
                p.setBrush(QColor("#0F1315"))
                handles = box_handles(o.bbox()) if o.kind == "box" else o.points
                for x, y in handles:
                    c = self.to_screen(x, y)
                    p.drawRect(QRectF(c.x() - HANDLE, c.y() - HANDLE, 2 * HANDLE, 2 * HANDLE))
        # drawing in progress
        color = self.color_of(self.current_class)
        if self.drag and self.drag["kind"] == "new_box":
            a = self.to_screen(*self.drag["start"])
            p.setPen(QPen(color, 2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(a, self.mouse).normalized())
        if self.poly:
            p.setPen(QPen(color, 2))
            pts = [self.to_screen(x, y) for x, y in self.poly]
            for a, b in zip(pts, pts[1:], strict=False):
                p.drawLine(a, b)
            p.setPen(QPen(color, 1, Qt.PenStyle.DashLine))
            p.drawLine(pts[-1], self.mouse)
            p.setBrush(color)
            for c in pts:
                p.drawEllipse(c, 4, 4)
            p.setPen(QPen(QColor("#FFFFFF"), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(pts[0], 7, 7)                     # click here to close
        if self.tool in ("box", "poly") and self.rect().contains(self.mouse.toPoint()):
            p.setPen(QPen(QColor(255, 255, 255, 90), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(0, self.mouse.y()), QPointF(self.width(), self.mouse.y()))
            p.drawLine(QPointF(self.mouse.x(), 0), QPointF(self.mouse.x(), self.height()))
        p.end()

    # -- mouse ----------------------------------------------------------------------------------
    def wheelEvent(self, event):  # noqa: N802 - Qt API
        dy = event.angleDelta().y()
        if self.img is None or dy == 0:
            return
        factor = 1.15 ** (dy / 120)                  # touchpads send small steps
        self.zoomed = True
        pos = event.position()
        ix, iy = self.to_img(pos)
        self.scale = min(max(self.scale * factor, 0.02), 40.0)
        self.offset = QPointF(pos.x() - ix * self.scale, pos.y() - iy * self.scale)
        self.update()

    def _tol(self) -> float:
        return (HANDLE + 2) / self.scale

    def mousePressEvent(self, event):  # noqa: N802 - Qt API
        if self.img is None or self.doc is None:
            return
        self.setFocus()
        pos = event.position()
        if event.button() == Qt.MouseButton.MiddleButton or (event.button() == Qt.MouseButton.LeftButton
                                                              and self.space):
            self.zoomed = True
            self.drag = {"kind": "pan", "start": pos, "offset": QPointF(self.offset)}
            return
        if self.locked:
            self.message.emit(self.locked_text)
            return
        x, y = self.to_img(pos)
        if event.button() == Qt.MouseButton.RightButton:
            if self.poly:
                self.finish_polygon()
                return
            hit = self.doc.hit(x, y, self._tol())
            if hit and hit.part == "vertex" and self.doc.delete_vertex(hit.index, hit.sub):
                self.changed.emit()
                self.update()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.tool == "poly":
            if not self.current_class:
                self.message.emit("เลือก class ก่อนวาด")
                return
            if len(self.poly) >= 3 and math.dist(self.poly[0], (x, y)) <= self._tol() * 1.5:
                self.finish_polygon()
                return
            self.poly.append(self.doc.clamp(x, y))
            self.update()
            return
        hit = self.doc.hit(x, y, self._tol())
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if self.tool == "box" and not ctrl and not (hit and hit.index == self.doc.selected and hit.part != "inside"):
            if not self.current_class:
                self.message.emit("เลือก class ก่อนวาด")
                return
            self.drag = {"kind": "new_box", "start": self.doc.clamp(x, y)}
            self.update()
            return
        if hit is None:
            if self.doc.selected is not None:
                self.doc.selected = None
                self.selection_changed.emit()
                self.update()
            return
        if hit.index != self.doc.selected:
            self.doc.selected = hit.index
            self.selection_changed.emit()
        o = self.doc.objects[hit.index]
        self.drag = {"kind": hit.part, "index": hit.index, "sub": hit.sub, "start": (x, y), "orig": o.copy(),
                     "moved": False}
        self.update()

    def mouseMoveEvent(self, event):  # noqa: N802 - Qt API
        self.mouse = event.position()
        d = self.drag
        if d is not None and d["kind"] == "pan":
            delta = self.mouse - d["start"]
            self.offset = d["offset"] + delta
        elif d is not None and d["kind"] in ("handle", "vertex", "inside"):
            x, y = self.to_img(self.mouse)
            if not d["moved"]:
                if math.dist((x, y), d["start"]) * self.scale < 3:      # ignore tiny jitter of a click
                    self.update()
                    return
                self.doc.change()
                d["moved"] = True
            if d["kind"] == "handle":
                self.doc.move_handle(d["index"], d["sub"], x, y)
            elif d["kind"] == "vertex":
                self.doc.move_vertex(d["index"], d["sub"], x, y)
            else:
                self.doc.move_object(d["index"], d["orig"], x - d["start"][0], y - d["start"][1])
        self.update()

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt API
        d, self.drag = self.drag, None
        if d is None or event.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            return
        if d["kind"] == "new_box":
            x, y = self.to_img(event.position())
            if self.doc.add_box(self.current_class, *d["start"], x, y) is not None:
                self.changed.emit()
                self.selection_changed.emit()
        elif d["kind"] in ("handle", "vertex", "inside") and d["moved"]:
            self.doc.finish_drag(d["index"])
            self.changed.emit()
        self.update()

    def mouseDoubleClickEvent(self, event):  # noqa: N802 - Qt API
        if self.doc is None or self.locked or event.button() != Qt.MouseButton.LeftButton:
            return
        if self.tool == "poly" and self.poly:
            self.finish_polygon()
            return
        x, y = self.to_img(event.position())
        hit = self.doc.hit(x, y, self._tol())
        if hit and hit.part == "edge":
            self.doc.insert_vertex(hit.index, hit.sub, x, y)
            self.changed.emit()
            self.update()

    # -- keyboard helpers (called by the page) --------------------------------------------------------
    def finish_polygon(self):
        if self.doc is None:
            return
        if len(self.poly) >= 3 and self.doc.add_polygon(self.current_class, self.poly) is not None:
            self.changed.emit()
            self.selection_changed.emit()
        elif self.poly:
            self.message.emit("polygon ต้องมีอย่างน้อย 3 จุด")
        self.poly = []
        self.update()

    def cancel(self):
        """Escape: drop the polygon being drawn, else stop a drag, else clear the selection."""
        if self.poly:
            self.poly = []
        elif self.drag is not None:
            self.end_drag()
        elif self.doc is not None and self.doc.selected is not None:
            self.doc.selected = None
            self.selection_changed.emit()
        self.update()

    def end_drag(self) -> None:
        """Finish a drag in progress (before another edit / a save): what was moved so far is kept."""
        d, self.drag = self.drag, None
        if d is not None and d["kind"] in ("handle", "vertex", "inside") and d["moved"] and self.doc is not None:
            self.doc.finish_drag(d["index"])
            self.changed.emit()
        self.update()

    def editing(self) -> bool:
        """A drag or a polygon is in progress."""
        return bool(self.poly) or (self.drag is not None and self.drag["kind"] != "pan")

    def remove_last_point(self):
        if self.poly:
            self.poly.pop()
            self.update()

    def keyPressEvent(self, event):  # noqa: N802 - Qt API
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.space = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):  # noqa: N802 - Qt API
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._release_space()
            return
        super().keyReleaseEvent(event)

    def _release_space(self):
        self.space = False                 # the polygon being drawn is kept
        self.setCursor(Qt.CursorShape.ArrowCursor if self.tool == "select" else Qt.CursorShape.CrossCursor)

    def focusOutEvent(self, event):  # noqa: N802 - Qt API
        if self.space:                     # Space released in another window: never stay in pan mode
            self._release_space()
        super().focusOutEvent(event)

    def leaveEvent(self, event):  # noqa: N802 - Qt API
        self.mouse = QPointF(-1, -1)       # hide the crosshair
        self.update()
        super().leaveEvent(event)


class ImageListModel(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.rels: list[str] = []
        self.done: set[str] = set()

    def set_rels(self, rels: list[str], done: set[str]):
        self.beginResetModel()
        self.rels, self.done = rels, done
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):  # noqa: N802, B008 - Qt API
        return 0 if parent.isValid() else len(self.rels)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or index.row() >= len(self.rels):
            return None
        rel = self.rels[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return ("✓  " if rel in self.done else "○  ") + rel
        if role == Qt.ItemDataRole.ForegroundRole:
            return QColor("#ECEFF1") if rel in self.done else QColor("#90A4AE")
        return None

    def refresh_row(self, rel: str):
        try:
            row = self.rels.index(rel)
        except ValueError:
            return
        idx = self.index(row)
        self.dataChanged.emit(idx, idx)


class DetectLabelPage(QWidget):
    state_changed = Signal()
    annotations_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project: DetectProject | None = None
        self.scan = None
        self.images: list[str] = []
        self.visible: list[str] = []
        self.done: set[str] = set()
        self.rel: str | None = None
        self.doc: AnnotationDoc | None = None
        self.clipboard: list[DetObject] = []
        self.last_objects: list[DetObject] = []
        self.readonly = False              # the annotation file of this image could not be read: never overwrite it
        self.import_lock = False           # a YOLO import is writing annotation files
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(SAVE_DELAY_MS)
        self.save_timer.timeout.connect(self._autosave)

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split)

        # images
        lw = QWidget()
        lv = QVBoxLayout(lw)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(title(QLabel("ภาพ")))
        self.filter = QComboBox()
        for key, text in (("all", "ทั้งหมด"), ("todo", "ยังไม่ label"), ("done", "label แล้ว")):
            self.filter.addItem(text, key)
        self.filter.currentIndexChanged.connect(lambda _i: self._apply_filter())
        lv.addWidget(self.filter)
        self.search = QLineEdit()
        self.search.setPlaceholderText("ค้นหาชื่อไฟล์")
        self.search.setClearButtonEnabled(True)
        self.search_timer = QTimer(self)
        self.search_timer.setSingleShot(True)
        self.search_timer.setInterval(250)
        self.search_timer.timeout.connect(self._apply_filter)
        self.search.textChanged.connect(lambda _t: self.search_timer.start())
        lv.addWidget(self.search)
        self.list_model = ImageListModel(self)
        self.list = QListView()
        self.list.setModel(self.list_model)
        self.list.setUniformItemSizes(True)
        self.list.selectionModel().currentChanged.connect(lambda cur, _p: self._open_row(cur.row()))
        lv.addWidget(self.list, 1)
        self.progress = muted(QLabel(""))
        lv.addWidget(self.progress)
        split.addWidget(lw)

        # canvas + toolbar
        cw = QWidget()
        cv = QVBoxLayout(cw)
        cv.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.tool_group = QButtonGroup(self)
        self.tool_buttons = {}
        for key, text, tip in (("select", "↖ เลือก/แก้ไข (V)", "เลือก ย้าย ปรับขนาด แก้จุด"),
                               ("box", "▭ Box (B)", "ลากเพื่อวาดกรอบ"),
                               ("poly", "⬠ Polygon (P)", "คลิกทีละจุด · ดับเบิลคลิก/Enter/คลิกขวา = ปิดรูป")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, k=key: self.set_tool(k))
            self.tool_group.addButton(b)
            self.tool_buttons[key] = b
            bar.addWidget(b)
        bar.addSpacing(12)
        b_empty = QPushButton("ไม่มีวัตถุ (N)")
        b_empty.setToolTip("ยืนยันว่าภาพนี้ไม่มีสิ่งที่ต้องหา (ground truth ว่าง) ใช้ train ได้")
        b_empty.clicked.connect(self.mark_empty)
        bar.addWidget(b_empty)
        b_unl = QPushButton("ล้าง label")
        b_unl.setToolTip("ลบ annotation ของภาพนี้ (กลับเป็น 'ยังไม่ label' ไม่ถูกใช้ train)")
        b_unl.clicked.connect(self.mark_unlabelled)
        bar.addWidget(b_unl)
        b_paste = QPushButton("วางจากภาพก่อน (Ctrl+Shift+V)")
        b_paste.clicked.connect(self.paste_previous)
        bar.addWidget(b_paste)
        bar.addStretch(1)
        b_undo = QPushButton("↶")
        b_undo.setToolTip("Undo (Ctrl+Z)")
        b_undo.clicked.connect(self.undo)
        b_redo = QPushButton("↷")
        b_redo.setToolTip("Redo (Ctrl+Y)")
        b_redo.clicked.connect(self.redo)
        b_fit = QPushButton("พอดีจอ (F)")
        b_fit.clicked.connect(lambda: self.canvas.fit())
        for b in (b_undo, b_redo, b_fit):
            bar.addWidget(b)
        cv.addLayout(bar)
        self.canvas = Canvas()
        self.canvas.changed.connect(self._changed)
        self.canvas.selection_changed.connect(self._selection_changed)
        self.canvas.message.connect(lambda m: set_level(self.status, m, "error"))
        cv.addWidget(self.canvas, 1)
        srow = QHBoxLayout()
        self.name = muted(QLabel(""))
        self.name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        srow.addWidget(self.name, 1)
        self.status = QLabel("")
        srow.addWidget(self.status)
        b_prev = QPushButton("‹ ก่อนหน้า (A)")
        b_prev.clicked.connect(lambda: self.step(-1))
        b_next = QPushButton("ถัดไป (D) ›")
        b_next.clicked.connect(lambda: self.step(1))
        srow.addWidget(b_prev)
        srow.addWidget(b_next)
        cv.addLayout(srow)
        split.addWidget(cw)

        # classes + objects
        rw = QWidget()
        rv = QVBoxLayout(rw)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(title(QLabel("Classes")))
        self.class_list = QListWidget()
        self.class_list.currentRowChanged.connect(self._class_clicked)
        self.class_list.itemDoubleClicked.connect(lambda it: self.choose_class(self.class_list.row(it)))
        rv.addWidget(self.class_list, 2)
        crow = QHBoxLayout()
        for text, fn in (("+ เพิ่ม", self.add_class), ("เปลี่ยนชื่อ", self.rename_class), ("ลบ", self.delete_class)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            crow.addWidget(b)
        rv.addLayout(crow)
        hint = muted(QLabel("คลิก class = class ที่จะวาดต่อไป\nกด 1-9 หรือดับเบิลคลิก class = เปลี่ยน class ของ "
                            "object ที่เลือกอยู่ด้วย"))
        hint.setWordWrap(True)
        rv.addWidget(hint)
        rv.addWidget(title(QLabel("Objects ในภาพนี้")))
        self.obj_list = QListWidget()
        self.obj_list.currentRowChanged.connect(self._object_clicked)
        rv.addWidget(self.obj_list, 3)
        b_del = QPushButton("ลบ object ที่เลือก (Del)")
        b_del.clicked.connect(self.delete_selected)
        rv.addWidget(b_del)
        self.help = muted(QLabel("ล้อเมาส์ = ซูม · ปุ่มกลาง/Space+ลาก = เลื่อน · F = พอดีจอ\nดับเบิลคลิกเส้น polygon = "
                                 "เพิ่มจุด · คลิกขวาที่จุด = ลบจุด\nEsc = ยกเลิก/เลิกเลือก · บันทึกอัตโนมัติ"))
        self.help.setWordWrap(True)
        rv.addWidget(self.help)
        split.addWidget(rw)
        split.setSizes([260, 900, 280])

        for b in self.findChildren(QPushButton):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)      # keyboard shortcuts keep going to the canvas
        keys = [("V", lambda: self.set_tool("select")), ("B", lambda: self.set_tool("box")),
                ("P", lambda: self.set_tool("poly")), ("A", lambda: self.step(-1)), ("D", lambda: self.step(1)),
                ("Left", lambda: self.step(-1)), ("Right", lambda: self.step(1)), ("N", self.mark_empty),
                ("F", lambda: self.canvas.fit()), ("Delete", self.delete_selected), ("Ctrl+Z", self.undo),
                ("Ctrl+Y", self.redo), ("Ctrl+Shift+Z", self.redo), ("Ctrl+Shift+V", self.paste_previous),
                ("Ctrl+C", self.copy_selected), ("Ctrl+V", self.paste_clipboard), ("Escape", self.canvas.cancel),
                ("Return", self.canvas.finish_polygon), ("Enter", self.canvas.finish_polygon),
                ("Backspace", self.canvas.remove_last_point), ("Ctrl+S", self.save_now)]
        keys += [(str(i + 1), lambda i=i: self.choose_class(i)) for i in range(9)]
        for key, fn in keys:
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
        self.set_tool("box")

    # ------------------------------------------------------------------ project / images
    def set_project(self, project: DetectProject | None):
        self.save_now()
        self.project = project
        self.rel = None
        self.doc = None
        self.readonly = False
        self.scan = None
        self.images, self.visible, self.done = [], [], set()
        self.clipboard, self.last_objects = [], []
        self.list_model.set_rels([], set())
        self.canvas.set_image(None, None)
        self._update_progress()
        self.refresh_classes()

    def set_scan(self, scan, keep_image: str | None = None):
        """New image list (scan, check, YOLO import): classes and the open annotation are re-read from disk."""
        saved = self.save_now()
        keep = keep_image or self.rel
        self.scan = scan
        self.images = list(scan.images) if scan else []
        self.done = set(self.project.annotated()) if self.project else set()
        self.refresh_classes()
        if saved:
            self.rel = None                 # reopen: an import may have rewritten this image's annotation
        self._apply_filter(keep=keep)

    def set_import_lock(self, on: bool):
        if on:
            self.canvas.end_drag()
            self.canvas.poly = []
            self.save_now()
        self.import_lock = on
        self._update_lock()

    def _apply_filter(self, keep: str | None = None):
        keep = keep or self.rel
        kind = self.filter.currentData() or "all"
        q = self.search.text().strip().casefold()
        rels = self.images
        if kind == "todo":
            rels = [r for r in rels if r not in self.done]
        elif kind == "done":
            rels = [r for r in rels if r in self.done]
        if q:
            rels = [r for r in rels if q in r.casefold()]
        self.visible = rels
        self.list_model.set_rels(rels, self.done)
        self._update_progress()
        if keep in rels:
            self._select_row(rels.index(keep))
        elif rels:
            self._select_row(0)

    def _select_row(self, row: int):
        idx = self.list_model.index(row)
        self.list.setCurrentIndex(idx)
        self.list.scrollTo(idx)
        if self.rel != self.visible[row]:
            self._open_row(row)

    def _show_current_row(self):
        """Point the list back at the open image (navigation refused)."""
        sm = self.list.selectionModel()
        sm.blockSignals(True)
        if self.rel in self.visible:
            self.list.setCurrentIndex(self.list_model.index(self.visible.index(self.rel)))
        sm.blockSignals(False)

    def _update_progress(self):
        n = len(self.images)
        d = len(self.done & set(self.images)) if n < 200000 else len(self.done)
        self.progress.setText(f"label แล้ว {d:,} / {n:,} ภาพ · แสดง {len(self.visible):,}")

    def _open_row(self, row: int):
        if not (0 <= row < len(self.visible)) or self.project is None:
            return
        rel = self.visible[row]
        if rel == self.rel:
            return
        self.canvas.end_drag()
        if not self.save_now():
            self._show_current_row()              # the edit could not be saved: stay on this image
            return
        if self.rel is not None and self.doc is not None and self.doc.objects:
            self.last_objects = [o.copy() for o in self.doc.objects]     # for "paste from previous image"
        self.rel = rel
        path = str(self.project.image_path(rel))
        ann = None
        self.readonly = False
        error = None
        try:
            ann = self.project.load_annotation(rel)
        except (AnnotationError, OSError, UnicodeDecodeError) as exc:
            self.readonly = True                  # keep the file as it is: the user fixes it or clears the label
            error = f"อ่านไฟล์ annotation ไม่ได้ (ไม่แก้ไขไฟล์นี้): {exc}"
        _raise_image_limit()
        reader = QImageReader(path)
        size = reader.size()
        self.doc = AnnotationDoc(size.width(), size.height(), ann) if size.isValid() else None
        self.canvas.set_image(path, self.doc)
        if self.canvas.img is None:
            self.doc = None
        self.name.setText(f"{rel}  ·  {size.width()}×{size.height()}" if self.doc else rel)
        self._update_lock()
        if self.doc is None:
            set_level(self.status, "เปิดภาพไม่ได้", "error")
        elif error:
            set_level(self.status, error, "error")
        else:
            self._show_saved_state()
        self._refresh_objects()
        self.canvas.setFocus()
        self.state_changed.emit()

    def _update_lock(self):
        self.canvas.locked = self.readonly or self.import_lock
        self.canvas.locked_text = ("กำลังนำเข้า label… รอให้เสร็จก่อน" if self.import_lock else
                                   "ไฟล์ annotation ของภาพนี้อ่านไม่ได้ · แก้ไฟล์ หรือกด 'ล้าง label'")

    def _editable(self) -> bool:
        if self.doc is None:
            return False
        if self.import_lock:
            set_level(self.status, self.canvas.locked_text, "error")
            return False
        self.canvas.end_drag()
        return True

    def step(self, step: int):
        if not self.visible:
            return
        row = self.visible.index(self.rel) if self.rel in self.visible else -1
        self._select_row(min(max(0, row + step), len(self.visible) - 1))

    def select_path(self, path: str) -> bool:
        if self.project is None:
            return False
        try:
            from pathlib import Path  # noqa: PLC0415

            rel = Path(path).resolve().relative_to(self.project.source_root.resolve()).as_posix()
        except (ValueError, OSError):
            return False
        if rel not in self.images:
            return False
        if rel not in self.visible:
            self.filter.setCurrentIndex(0)
            self.search.clear()
            self._apply_filter(keep=rel)
        self._select_row(self.visible.index(rel))
        return True

    # ------------------------------------------------------------------ saving
    def _changed(self):
        if self.doc is not None:
            self.doc.dirty = True                 # also after a save that happened in the middle of a drag
        self.save_timer.start()
        set_level(self.status, "มีการแก้ไข…", "warning")
        self._refresh_objects()

    def _autosave(self):
        if self.canvas.drag is not None and self.canvas.drag["kind"] != "pan":
            self.save_timer.start()               # save when the drag is finished
            return
        self.save_now()

    def save_now(self) -> bool:
        """Write the open annotation if it changed. False = it could not be written (the edit is still open)."""
        self.save_timer.stop()
        if self.project is None or self.doc is None or self.rel is None or not self.doc.dirty:
            return True
        try:
            if self.doc.labelled:
                self.project.save_annotation(self.rel, self.doc.to_annotation())
                self.done.add(self.rel)
            else:
                self.project.delete_annotation(self.rel)
                self.done.discard(self.rel)
        except OSError as exc:
            set_level(self.status, f"บันทึกไม่ได้: {exc}", "error")
            QMessageBox.critical(self, "บันทึก annotation ไม่ได้", str(exc))
            return False
        self.doc.dirty = False
        if self.readonly:                         # "clear label" replaced the unreadable file
            self.readonly = False
            self._update_lock()
        self.list_model.refresh_row(self.rel)
        self._update_progress()
        set_level(self.status, f"บันทึกแล้ว {time.strftime('%H:%M:%S')}", "ok")
        self.annotations_changed.emit()
        return True

    def _show_saved_state(self):
        if self.doc is None:
            return
        if not self.doc.labelled:
            set_level(self.status, "ยังไม่ label", "info")
        elif not self.doc.objects:
            set_level(self.status, "ground truth: ไม่มีวัตถุ", "ok")
        else:
            set_level(self.status, f"label แล้ว · {len(self.doc.objects)} object", "ok")

    # ------------------------------------------------------------------ tools / edits
    def set_tool(self, tool: str):
        self.canvas.set_tool(tool)
        for k, b in self.tool_buttons.items():
            b.setChecked(k == tool)

    def _can_edit(self) -> bool:
        if not self._editable():
            return False
        if self.readonly:
            set_level(self.status, self.canvas.locked_text, "error")
            return False
        return True

    def undo(self):
        if self._can_edit() and self.doc.undo():
            self._changed()
            self.canvas.update()

    def redo(self):
        if self._can_edit() and self.doc.redo():
            self._changed()
            self.canvas.update()

    def mark_empty(self):
        if not self._can_edit():
            return
        if self.doc.objects and QMessageBox.question(
                self, "ไม่มีวัตถุ", f"ลบ {len(self.doc.objects)} object ในภาพนี้ และบันทึกว่าไม่มีวัตถุ?") \
                != QMessageBox.StandardButton.Yes:
            return
        self.doc.mark_empty()
        self._changed()
        self.save_now()
        self._show_saved_state()
        self.canvas.update()

    def mark_unlabelled(self):
        if not self._editable():                  # allowed on an unreadable file: it deletes that file
            return
        if self.readonly and QMessageBox.question(
                self, "ล้าง label", "ไฟล์ annotation ของภาพนี้อ่านไม่ได้ - ลบไฟล์นั้นทิ้ง?") \
                != QMessageBox.StandardButton.Yes:
            return
        self.doc.dirty = True
        self.doc.mark_unlabelled()
        self._changed()
        self.save_now()
        self._show_saved_state()
        self.canvas.update()

    def delete_selected(self):
        if self.doc is not None and self.doc.selected is not None and self._can_edit():
            self.doc.delete(self.doc.selected)
            self._changed()
            self.canvas.update()

    def copy_selected(self):
        if self.doc is not None and self.doc.selected is not None:
            self.clipboard = [self.doc.objects[self.doc.selected].copy()]

    def paste_clipboard(self):
        if self.doc is not None and self.clipboard and self._can_edit():
            self.doc.paste(self.clipboard)
            self._changed()
            self.canvas.update()

    def paste_previous(self):
        """Copy every object of the previously opened image (consecutive frames of one camera)."""
        if self.doc is not None and self.last_objects and self._can_edit():
            self.doc.paste(self.last_objects)
            self._changed()
            self.canvas.update()

    # ------------------------------------------------------------------ classes
    def refresh_classes(self):
        classes = self.project.classes if self.project else []
        self.canvas.classes = classes
        cur = self.canvas.current_class
        if cur not in classes:
            cur = classes[0] if classes else ""
        self.canvas.current_class = cur
        self.class_list.blockSignals(True)          # rebuilding the list never edits an object
        self.class_list.clear()
        for i, c in enumerate(classes):
            item = QListWidgetItem(f"{i + 1 if i < 9 else ' '}   ■  {c}")
            item.setForeground(QColor(class_color(i)))
            self.class_list.addItem(item)
        if cur:
            self.class_list.setCurrentRow(classes.index(cur))
        self.class_list.blockSignals(False)
        self._refresh_objects()
        self.canvas.update()

    def choose_class(self, i: int):
        """Keys 1-9 / double-click: the class to draw with, and the class of the selected object."""
        classes = self.canvas.classes
        if not 0 <= i < len(classes):
            return
        self.class_list.blockSignals(True)
        self.class_list.setCurrentRow(i)
        self.class_list.blockSignals(False)
        self.canvas.current_class = classes[i]
        if self.doc is not None and self.doc.selected is not None and self.doc.objects[self.doc.selected].cls != \
                classes[i] and self._can_edit():
            self.doc.set_class(self.doc.selected, classes[i])
            self._changed()
        self.canvas.update()

    def _class_clicked(self, row: int):
        """A single click only chooses the class for the next drawing."""
        classes = self.canvas.classes
        if 0 <= row < len(classes):
            self.canvas.current_class = classes[row]
            self.canvas.update()

    def add_class(self):
        if self.project is None:
            return
        name, ok = QInputDialog.getText(self, "เพิ่ม class", "ชื่อ class (ห้ามมีช่องว่าง)")
        if not ok or not name.strip():
            return
        try:
            self.project.add_class(name)
        except ProjectError as exc:
            QMessageBox.critical(self, "เพิ่ม class ไม่ได้", str(exc))
            return
        self.canvas.current_class = name.strip()
        self.refresh_classes()
        self.annotations_changed.emit()

    def rename_class(self):
        row = self.class_list.currentRow()
        if self.project is None or not 0 <= row < len(self.canvas.classes):
            return
        old = self.canvas.classes[row]
        new, ok = QInputDialog.getText(self, "เปลี่ยนชื่อ class", f"ชื่อใหม่ของ '{old}'", text=old)
        if not ok or not new.strip() or new.strip() == old or not self._editable():
            return
        if not self.save_now():
            return
        try:
            n = self.project.rename_class(old, new)
        except (ProjectError, OSError) as exc:
            QMessageBox.critical(self, "เปลี่ยนชื่อไม่ได้", str(exc))
            self._reload()                                   # some files may already carry the new name
            return
        self.canvas.current_class = new.strip()
        self._reload()
        set_level(self.status, f"เปลี่ยนชื่อแล้ว ({n} ไฟล์)", "ok")
        self.annotations_changed.emit()

    def _reload(self):
        """Re-read classes and the open annotation from disk."""
        self.refresh_classes()
        rel, self.rel = self.rel, None
        if self.doc is not None:
            self.doc.dirty = False
        if rel in self.visible:
            self._open_row(self.visible.index(rel))

    def delete_class(self):
        row = self.class_list.currentRow()
        if self.project is None or not 0 <= row < len(self.canvas.classes):
            return
        name = self.canvas.classes[row]
        if not self._editable() or not self.save_now():
            return
        try:
            self.project.delete_class(name)
        except (ProjectError, OSError) as exc:
            QMessageBox.critical(self, "ลบ class ไม่ได้", str(exc))
            return
        self._reload()
        self.annotations_changed.emit()

    # ------------------------------------------------------------------ objects list
    def _refresh_objects(self):
        self.obj_list.blockSignals(True)
        self.obj_list.clear()
        if self.doc is not None:
            for i, o in enumerate(self.doc.objects):
                x1, y1, x2, y2 = o.bbox()
                item = QListWidgetItem(f"{i + 1}. {o.cls}  ({'polygon' if o.kind == 'poly' else 'box'} "
                                       f"{x2 - x1:.0f}×{y2 - y1:.0f})")
                item.setForeground(QColor(class_color(self.canvas.classes.index(o.cls)
                                                      if o.cls in self.canvas.classes else -1)))
                self.obj_list.addItem(item)
            if self.doc.selected is not None:
                self.obj_list.setCurrentRow(self.doc.selected)
        self.obj_list.blockSignals(False)

    def _selection_changed(self):
        self._refresh_objects()
        if self.doc is not None and self.doc.selected is not None:
            cls = self.doc.objects[self.doc.selected].cls
            if cls in self.canvas.classes:
                self.class_list.blockSignals(True)
                self.class_list.setCurrentRow(self.canvas.classes.index(cls))
                self.class_list.blockSignals(False)

    def _object_clicked(self, row: int):
        if self.doc is not None and 0 <= row < len(self.doc.objects):
            self.doc.selected = row
            self._selection_changed()
            self.canvas.update()
            self.canvas.setFocus()

    def current_rel(self) -> str | None:
        return self.rel

