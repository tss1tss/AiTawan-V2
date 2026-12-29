"""Editing model of one image's annotation for the drawing canvas - no Qt, unit-tested.

Coordinates are image pixels. Every change goes through ``change()`` which records an undo snapshot, so the
canvas only translates mouse / keyboard input into these calls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from aitawan_dataset.detection import DetAnnotation, DetObject

MIN_BOX = 2.0          # px, smaller boxes are discarded when drawn by accident (a click)
UNDO_LIMIT = 200


@dataclass
class Hit:
    index: int                 # object index
    part: str                  # "vertex" | "handle" | "edge" | "inside"
    sub: int = -1              # vertex index / handle index (0..7) / edge index


# box handles: 0 tl, 1 t, 2 tr, 3 r, 4 br, 5 b, 6 bl, 7 l
def box_handles(b: tuple[float, float, float, float]) -> list[tuple[float, float]]:
    x1, y1, x2, y2 = b
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return [(x1, y1), (cx, y1), (x2, y1), (x2, cy), (x2, y2), (cx, y2), (x1, y2), (x1, cy)]


def _dist_point_segment(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    if dx == dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_in_polygon(x: float, y: float, pts: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


class AnnotationDoc:
    def __init__(self, width: int, height: int, ann: DetAnnotation | None = None):
        self.width, self.height = int(width), int(height)
        self.objects: list[DetObject] = [o.copy() for o in (ann.objects if ann else [])]
        self.labelled = ann is not None          # False = no annotation file yet
        self.selected: int | None = None
        self.dirty = False
        self._undo: list[tuple[list[DetObject], bool]] = []
        self._redo: list[tuple[list[DetObject], bool]] = []

    # -- undo -------------------------------------------------------------------------
    def _snapshot(self):
        return [o.copy() for o in self.objects], self.labelled

    def change(self) -> None:
        """Call once before a modification (a drag counts as one change)."""
        self._undo.append(self._snapshot())
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self.dirty = True

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._snapshot())
        self.objects, self.labelled = self._undo.pop()
        self.selected = None
        self.dirty = True
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        self.objects, self.labelled = self._redo.pop()
        self.selected = None
        self.dirty = True
        return True

    # -- helpers ----------------------------------------------------------------------
    def clamp(self, x: float, y: float) -> tuple[float, float]:
        return min(max(0.0, x), float(self.width)), min(max(0.0, y), float(self.height))

    def to_annotation(self) -> DetAnnotation:
        return DetAnnotation(self.width, self.height, [o.copy() for o in self.objects])

    # -- edits ------------------------------------------------------------------------
    def add_box(self, cls: str, x1: float, y1: float, x2: float, y2: float) -> int | None:
        (x1, y1), (x2, y2) = self.clamp(x1, y1), self.clamp(x2, y2)
        if abs(x2 - x1) < MIN_BOX or abs(y2 - y1) < MIN_BOX:
            return None
        self.change()
        self.objects.append(DetObject("box", cls, [(min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2))]))
        self.labelled = True
        self.selected = len(self.objects) - 1
        return self.selected

    def add_polygon(self, cls: str, pts: list[tuple[float, float]]) -> int | None:
        pts = [self.clamp(x, y) for x, y in pts]
        dedup = [p for i, p in enumerate(pts) if i == 0 or math.dist(p, pts[i - 1]) > 0.5]
        if len(dedup) < 3:
            return None
        x1, y1, x2, y2 = DetObject("poly", cls, dedup).bbox()
        if x2 - x1 < MIN_BOX or y2 - y1 < MIN_BOX:
            return None
        self.change()
        self.objects.append(DetObject("poly", cls, dedup))
        self.labelled = True
        self.selected = len(self.objects) - 1
        return self.selected

    def delete(self, i: int) -> None:
        if 0 <= i < len(self.objects):
            self.change()
            del self.objects[i]
            self.selected = None

    def set_class(self, i: int, cls: str) -> None:
        if 0 <= i < len(self.objects) and self.objects[i].cls != cls:
            self.change()
            self.objects[i].cls = cls

    def mark_empty(self) -> None:
        """Ground truth: there is nothing to detect in this image."""
        self.change()
        self.objects = []
        self.labelled = True
        self.selected = None

    def mark_unlabelled(self) -> None:
        self.change()
        self.objects = []
        self.labelled = False
        self.selected = None

    def paste(self, objects: list[DetObject]) -> None:
        if not objects:
            return
        self.change()
        for o in objects:
            c = o.copy()
            c.points = [self.clamp(x, y) for x, y in c.points]
            x1, y1, x2, y2 = c.bbox()
            if x2 - x1 >= MIN_BOX and y2 - y1 >= MIN_BOX:
                self.objects.append(c)
        self.labelled = True

    # drag operations: call change() once at mouse press, then these on every move (no new undo entries)
    def move_object(self, i: int, orig: DetObject, dx: float, dy: float) -> None:
        x1, y1, x2, y2 = orig.bbox()
        dx = min(max(dx, -x1), self.width - x2)            # keep the whole object inside the image
        dy = min(max(dy, -y1), self.height - y2)
        self.objects[i].points = [(x + dx, y + dy) for x, y in orig.points]

    def move_vertex(self, i: int, v: int, x: float, y: float) -> None:
        self.objects[i].points[v] = self.clamp(x, y)

    def move_handle(self, i: int, h: int, x: float, y: float) -> None:
        x, y = self.clamp(x, y)
        x1, y1, x2, y2 = self.objects[i].bbox()
        if h in (0, 6, 7):
            x1 = x
        if h in (2, 3, 4):
            x2 = x
        if h in (0, 1, 2):
            y1 = y
        if h in (4, 5, 6):
            y2 = y
        self.objects[i].points = [(min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2))]

    def insert_vertex(self, i: int, edge: int, x: float, y: float) -> int:
        """Insert after vertex ``edge`` of a polygon; returns the new vertex index."""
        self.change()
        self.objects[i].points.insert(edge + 1, self.clamp(x, y))
        return edge + 1

    def delete_vertex(self, i: int, v: int) -> bool:
        o = self.objects[i]
        if o.kind != "poly" or len(o.points) <= 3:
            return False
        self.change()
        del o.points[v]
        return True

    def finish_drag(self, i: int) -> None:
        """After a resize: a box flipped or shrunk to nothing is normalised / removed."""
        if not 0 <= i < len(self.objects):
            return
        x1, y1, x2, y2 = self.objects[i].bbox()
        if x2 - x1 < MIN_BOX or y2 - y1 < MIN_BOX:
            del self.objects[i]
            self.selected = None

    # -- hit test ---------------------------------------------------------------------------
    def hit(self, x: float, y: float, tol: float) -> Hit | None:
        """Selected object first (its handles / vertices), then the smallest object under the point."""
        order = list(range(len(self.objects)))
        if self.selected is not None and 0 <= self.selected < len(order):
            order.remove(self.selected)
            order.insert(0, self.selected)
        for i in order:
            o = self.objects[i]
            if i == self.selected:
                if o.kind == "box":
                    for h, (hx, hy) in enumerate(box_handles(o.bbox())):
                        if abs(hx - x) <= tol and abs(hy - y) <= tol:
                            return Hit(i, "handle", h)
                else:
                    for v, (vx, vy) in enumerate(o.points):
                        if math.hypot(vx - x, vy - y) <= tol:
                            return Hit(i, "vertex", v)
                    n = len(o.points)
                    for e in range(n):
                        (ax, ay), (bx, by) = o.points[e], o.points[(e + 1) % n]
                        if _dist_point_segment(x, y, ax, ay, bx, by) <= tol:
                            return Hit(i, "edge", e)
        inside = []
        for i in order:
            o = self.objects[i]
            x1, y1, x2, y2 = o.bbox()
            if o.kind == "box":
                ok = x1 - tol <= x <= x2 + tol and y1 - tol <= y <= y2 + tol
            else:
                ok = point_in_polygon(x, y, o.points)
            if ok:
                inside.append(((x2 - x1) * (y2 - y1), i))
        if inside:
            return Hit(min(inside)[1], "inside")
        return None
