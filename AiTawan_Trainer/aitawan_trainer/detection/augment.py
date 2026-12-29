"""Detection images for training and inference (numpy + Pillow, no torch).

* ``letterbox``      keep the aspect ratio, pad to a square (grey 114) - training, evaluation and inference
* ``augment_sample`` mosaic (4 images), affine (rotate / zoom / shift), flips and colour. Objects are moved as
  polygons, so after a rotation the box is the box of the rotated points (tight for polygons; a box rotates
  as its 4 corners).

Objects: list of (points (K, 2) float array in original image pixels, class index).
Output boxes: (N, 4) float32 xyxy in pixels of the S x S network input, labels (N,) int64.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PIL import Image

from aitawan_trainer.augment import _get, photometric

FILL = (114, 114, 114)
MIN_SIDE = 2.0               # px: smaller boxes are dropped after augmentation
MIN_VISIBLE = 0.25           # fraction of the transformed box that must remain inside the image

Objects = list[tuple[np.ndarray, int]]


def letterbox_params(w: int, h: int, size: int) -> tuple[float, int, int, int, int]:
    """(scale, new_w, new_h, pad_x, pad_y)."""
    r = size / max(w, h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    return r, nw, nh, (size - nw) // 2, (size - nh) // 2


def letterbox(img: Image.Image, size: int) -> tuple[Image.Image, float, int, int]:
    r, nw, nh, px, py = letterbox_params(img.width, img.height, size)
    canvas = Image.new("RGB", (size, size), FILL)
    canvas.paste(img.resize((nw, nh), Image.Resampling.BILINEAR), (px, py))
    return canvas, r, px, py


def objects_to_boxes(objects: Objects, m: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Transform object outlines with the 3x3 matrix ``m`` and return clipped boxes + labels."""
    boxes, labels = [], []
    for pts, cls in objects:
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        q = p @ m[:2, :2].T + m[:2, 2]
        x1, y1 = q.min(0)
        x2, y2 = q.max(0)
        full = max((x2 - x1) * (y2 - y1), 1e-9)
        cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(float(size), x2), min(float(size), y2)
        if cx2 - cx1 < MIN_SIDE or cy2 - cy1 < MIN_SIDE:
            continue
        if (cx2 - cx1) * (cy2 - cy1) / full < MIN_VISIBLE:
            continue
        boxes.append((cx1, cy1, cx2, cy2))
        labels.append(cls)
    return (np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(labels, dtype=np.int64))


def _translate(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def _rot_scale(deg: float, s: float) -> np.ndarray:
    a = math.radians(deg)
    c, sn = math.cos(a) * s, math.sin(a) * s
    return np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]], dtype=np.float64)


def warp(img: Image.Image, m: np.ndarray, size: int) -> Image.Image:
    """Output pixel (x, y) takes the source pixel inv(m) @ (x, y, 1)."""
    inv = np.linalg.inv(m)
    coeffs = (inv[0, 0], inv[0, 1], inv[0, 2], inv[1, 0], inv[1, 1], inv[1, 2])
    return img.transform((size, size), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR,
                         fillcolor=FILL)


def eval_sample(img: Image.Image, objects: Objects, size: int):
    """No augmentation: letterbox. Returns (float32 HxWx3 in [0,1], boxes, labels, (r, pad_x, pad_y))."""
    canvas, r, px, py = letterbox(img, size)
    m = _translate(px, py) @ np.diag([r, r, 1.0])
    boxes, labels = objects_to_boxes(objects, m, size)
    return np.asarray(canvas, dtype=np.float32) / 255.0, boxes, labels, (r, px, py)


def _mosaic(load: Callable[[int], tuple[Image.Image, Objects]], first: int, n_items: int, size: int,
            rng: np.random.Generator) -> tuple[Image.Image, Objects]:
    """2S x 2S canvas with 4 images around a random centre (each scaled so its long side is S)."""
    s = size
    canvas = Image.new("RGB", (2 * s, 2 * s), FILL)
    xc = int(rng.uniform(0.5 * s, 1.5 * s))
    yc = int(rng.uniform(0.5 * s, 1.5 * s))
    idx = [first] + [int(rng.integers(0, n_items)) for _ in range(3)]
    out: Objects = []
    for k, i in enumerate(idx):
        img, objs = load(i)
        r = s / max(img.width, img.height)
        w, h = max(1, round(img.width * r)), max(1, round(img.height * r))
        img = img.resize((w, h), Image.Resampling.BILINEAR)
        if k == 0:            # top-left: its bottom-right corner at the centre
            x1, y1 = max(xc - w, 0), max(yc - h, 0)
            sx1, sy1 = w - (xc - x1), h - (yc - y1)
            x2, y2 = xc, yc
        elif k == 1:          # top-right
            x1, y1 = xc, max(yc - h, 0)
            x2, y2 = min(xc + w, 2 * s), yc
            sx1, sy1 = 0, h - (y2 - y1)
        elif k == 2:          # bottom-left
            x1, y1 = max(xc - w, 0), yc
            x2, y2 = xc, min(2 * s, yc + h)
            sx1, sy1 = w - (x2 - x1), 0
        else:                 # bottom-right
            x1, y1 = xc, yc
            x2, y2 = min(xc + w, 2 * s), min(2 * s, yc + h)
            sx1, sy1 = 0, 0
        cw, ch = x2 - x1, y2 - y1
        if cw <= 0 or ch <= 0:
            continue
        canvas.paste(img.crop((sx1, sy1, sx1 + cw, sy1 + ch)), (x1, y1))
        dx, dy = x1 - sx1, y1 - sy1
        for pts, cls in objs:
            p = np.asarray(pts, dtype=np.float64).reshape(-1, 2) * r + (dx, dy)
            out.append((p, cls))
    return canvas, out


def augment_sample(load: Callable[[int], tuple[Image.Image, Objects]], index: int, n_items: int, size: int,
                   rng: np.random.Generator, cfg):
    """Training sample: (float32 HxWx3 in [0,1], boxes (N,4), labels (N,))."""
    if n_items > 1 and rng.random() < _get(cfg, "mosaic"):
        img, objects = _mosaic(load, index, n_items, size, rng)
        base = _translate(-size, -size)                       # centre of the 2S canvas -> origin
        pre = np.eye(3)
    else:
        img, objects = load(index)
        canvas, r, px, py = letterbox(img, size)
        img = canvas
        pre = _translate(px, py) @ np.diag([r, r, 1.0])
        objects = [(np.asarray(p, dtype=np.float64).reshape(-1, 2) @ pre[:2, :2].T + pre[:2, 2], c)
                   for p, c in objects]
        base = _translate(-size / 2, -size / 2)
    deg = _get(cfg, "rotate")
    angle = float(rng.uniform(-deg, deg)) if deg > 0 else 0.0
    if rng.random() < _get(cfg, "rotate90"):
        angle += 90.0 * int(rng.integers(1, 4))
    sc = _get(cfg, "scale")
    zoom = float(rng.uniform(1 - sc, 1 + sc)) if sc > 0 else 1.0
    tr = _get(cfg, "translate")
    tx = float(rng.uniform(-tr, tr)) * size if tr > 0 else 0.0
    ty = float(rng.uniform(-tr, tr)) * size if tr > 0 else 0.0
    m = _translate(size / 2 + tx, size / 2 + ty) @ _rot_scale(angle, zoom) @ base
    if np.allclose(m, np.eye(3)) and img.size == (size, size):
        out = img
    else:
        out = warp(img, m, size)
    boxes, labels = objects_to_boxes(objects, m, size)
    if rng.random() < _get(cfg, "hflip"):
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if len(boxes):
            boxes[:, [0, 2]] = size - boxes[:, [2, 0]]
    if rng.random() < _get(cfg, "vflip"):
        out = out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if len(boxes):
            boxes[:, [1, 3]] = size - boxes[:, [3, 1]]
    arr = np.clip(photometric(out, size, rng, cfg), 0.0, 1.0).astype(np.float32, copy=False)
    return arr, boxes, labels


def unletterbox(boxes: np.ndarray, r: float, px: int, py: int, w: int, h: int) -> np.ndarray:
    """Boxes from network-input pixels back to original image pixels (clipped)."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = np.clip((b[:, [0, 2]] - px) / r, 0, w)
    b[:, [1, 3]] = np.clip((b[:, [1, 3]] - py) / r, 0, h)
    return b
