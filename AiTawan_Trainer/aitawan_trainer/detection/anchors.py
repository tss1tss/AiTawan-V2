"""YOLO anchor boxes: k-means with IoU distance on the box sizes of the user's own training set (as the
Darknet 'calc_anchors' idea). The default anchors are the ones published with YOLOv3 / YOLOv3-tiny for an
input of 416 px; they are only used when the dataset has fewer boxes than anchors."""

from __future__ import annotations

import numpy as np

DEFAULT_ANCHORS_416 = {
    9: [(10, 13), (16, 30), (33, 23), (30, 61), (62, 45), (59, 119), (116, 90), (156, 198), (373, 326)],
    6: [(10, 14), (23, 27), (37, 58), (81, 82), (135, 169), (344, 319)],
}


def default_anchors(k: int, input_size: int) -> list[tuple[float, float]]:
    s = input_size / 416.0
    return [(round(w * s, 1), round(h * s, 1)) for w, h in DEFAULT_ANCHORS_416[k]]


def _iou_wh(wh: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    inter = np.minimum(wh[:, None, 0], anchors[None, :, 0]) * np.minimum(wh[:, None, 1], anchors[None, :, 1])
    union = wh[:, None, 0] * wh[:, None, 1] + anchors[None, :, 0] * anchors[None, :, 1] - inter
    return inter / np.maximum(union, 1e-12)


def kmeans_anchors(wh: np.ndarray, k: int, input_size: int, seed: int = 0, iters: int = 300
                   ) -> tuple[list[tuple[float, float]], float]:
    """``wh``: (N, 2) box sizes in pixels of the network input (after letterbox). Returns (anchors sorted by
    area, mean best IoU between the boxes and their closest anchor)."""
    wh = np.asarray(wh, dtype=np.float64).reshape(-1, 2)
    wh = wh[(wh[:, 0] >= 2) & (wh[:, 1] >= 2)]
    if len(wh) < k:
        anchors = np.array(default_anchors(k, input_size), dtype=np.float64)
        fit = float(_iou_wh(wh, anchors).max(1).mean()) if len(wh) else 0.0
        return [tuple(map(float, a)) for a in anchors], fit
    rng = np.random.default_rng(seed)
    # k-means++ style init on IoU distance
    centers = [wh[rng.integers(len(wh))]]
    for _ in range(1, k):
        d = 1 - _iou_wh(wh, np.array(centers)).max(1)
        p = d / d.sum() if d.sum() > 0 else None
        centers.append(wh[rng.choice(len(wh), p=p)])
    centers = np.array(centers)
    for _ in range(iters):
        assign = _iou_wh(wh, centers).argmax(1)
        new = np.array([np.median(wh[assign == j], axis=0) if (assign == j).any() else centers[j]
                        for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    centers = centers[np.argsort(centers.prod(1))]
    fit = float(_iou_wh(wh, centers).max(1).mean())
    return [(round(float(w), 1), round(float(h), 1)) for w, h in centers], fit
