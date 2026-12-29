"""Detection metrics (numpy, no torch): COCO-style mAP@0.5 and mAP@0.5:0.95 (101-point interpolated AP),
per-class AP, and precision / recall / F1 at the confidence threshold that maximises F1 at IoU 0.5.

preds: one dict per image {"boxes": (N, 4) xyxy, "scores": (N,), "labels": (N,)}
gts:   one dict per image {"boxes": (M, 4) xyxy, "labels": (M,)}
"""

from __future__ import annotations

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix (len(a), len(b)) of xyxy boxes."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(np.clip(a[:, 2:] - a[:, :2], 0, None), axis=1)
    area_b = np.prod(np.clip(b[:, 2:] - b[:, :2], 0, None), axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _match_all(preds, gts, cls: int, thresholds=IOU_THRESHOLDS):
    """Greedy matching of one class for all IoU thresholds at once, highest score first (COCO rule).
    Returns (scores (P,), tp (P, T) bool, n_gt, image index (P,))."""
    thr = np.asarray(thresholds, dtype=np.float64)
    scores, tps, img_of = [], [], []
    n_gt = 0
    for k, (p, g) in enumerate(zip(preds, gts, strict=True)):
        gm = np.asarray(g["labels"]) == cls
        gb = np.asarray(g["boxes"], dtype=np.float64).reshape(-1, 4)[gm]
        n_gt += len(gb)
        pm = np.asarray(p["labels"]) == cls
        if not pm.any():
            continue
        pb = np.asarray(p["boxes"], dtype=np.float64).reshape(-1, 4)[pm]
        ps = np.asarray(p["scores"], dtype=np.float64)[pm]
        order = np.argsort(-ps, kind="stable")
        pb, ps = pb[order], ps[order]
        tp = np.zeros((len(pb), len(thr)), dtype=bool)
        if len(gb):
            iou = box_iou(pb, gb)
            used = np.zeros((len(thr), len(gb)), dtype=bool)
            rows = np.arange(len(thr))
            for j in range(len(pb)):
                cand = np.where(used, -1.0, iou[j][None, :])
                best = cand.argmax(1)
                ok = cand[rows, best] >= thr
                used[rows[ok], best[ok]] = True
                tp[j] = ok
        scores.append(ps)
        tps.append(tp)
        img_of.append(np.full(len(ps), k))
    if not scores:
        return np.zeros(0), np.zeros((0, len(thr)), dtype=bool), n_gt, np.zeros(0, dtype=int)
    return np.concatenate(scores), np.concatenate(tps), n_gt, np.concatenate(img_of)


def average_precision(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if not len(scores):
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(tps[order])
    fp = np.cumsum(~tps[order])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]          # monotone envelope
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(sampled.mean())


def evaluate_detections(preds: list[dict], gts: list[dict], class_names: list[str]) -> dict:
    n = len(class_names)
    ap = np.full((n, len(IOU_THRESHOLDS)), np.nan)
    matched = {}
    for c in range(n):
        s, tp, n_gt, _ = _match_all(preds, gts, c)
        matched[c] = (s, tp[:, 0], n_gt)
        for t in range(len(IOU_THRESHOLDS)):
            ap[c, t] = average_precision(s, tp[:, t], n_gt)
    valid = ~np.isnan(ap[:, 0])
    map50 = float(np.mean(ap[valid, 0])) if valid.any() else 0.0
    map5095 = float(np.mean(ap[valid])) if valid.any() else 0.0
    # precision / recall / F1 at the best confidence threshold (all classes together, IoU 0.5)
    s = np.concatenate([matched[c][0] for c in range(n)]) if n else np.zeros(0)
    tp = np.concatenate([matched[c][1] for c in range(n)]) if n else np.zeros(0, dtype=bool)
    n_gt_total = sum(matched[c][2] for c in range(n))
    best = {"conf": 0.25, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    if len(s) and n_gt_total:
        order = np.argsort(-s, kind="stable")
        ctp = np.cumsum(tp[order])
        cfp = np.cumsum(~tp[order])
        rec = ctp / n_gt_total
        prec = ctp / np.maximum(ctp + cfp, 1e-12)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        k = int(np.argmax(f1))
        best = {"conf": float(s[order][k]), "precision": float(prec[k]), "recall": float(rec[k]),
                "f1": float(f1[k])}
    per_class = {}
    for c, name in enumerate(class_names):
        sc, tpc, n_gt = matched[c]
        keep = sc >= best["conf"]
        tp_n = int(tpc[keep].sum())
        fp_n = int((~tpc[keep]).sum())
        per_class[name] = {"ap50": None if np.isnan(ap[c, 0]) else round(float(ap[c, 0]), 4),
                           "ap50_95": None if np.isnan(ap[c, 0]) else round(float(np.nanmean(ap[c])), 4),
                           "precision": round(tp_n / max(1, tp_n + fp_n), 4),
                           "recall": round(tp_n / n_gt, 4) if n_gt else None,
                           "support": n_gt, "tp": tp_n, "fp": fp_n, "fn": n_gt - tp_n}
    return {"map50": round(map50, 4), "map50_95": round(map5095, 4), "precision": round(best["precision"], 4),
            "recall": round(best["recall"], 4), "f1": round(best["f1"], 4), "conf_threshold": round(best["conf"], 4),
            "images": len(gts), "objects": int(n_gt_total), "per_class": per_class}


def image_outcome(pred: dict, gt: dict, conf: float, iou: float = 0.5) -> dict:
    """TP / FP / FN of one image at a confidence threshold (for the result gallery filters)."""
    keep = np.asarray(pred["scores"]) >= conf
    pb = np.asarray(pred["boxes"], dtype=np.float64).reshape(-1, 4)[keep]
    pl = np.asarray(pred["labels"])[keep]
    ps = np.asarray(pred["scores"])[keep]
    gb = np.asarray(gt["boxes"], dtype=np.float64).reshape(-1, 4)
    gl = np.asarray(gt["labels"])
    used = np.zeros(len(gb), dtype=bool)
    tp = fp = 0
    ious = box_iou(pb, gb)
    for j in np.argsort(-ps, kind="stable"):
        cand = np.where((~used) & (gl == pl[j]), ious[j] if len(gb) else np.zeros(0), -1.0)
        if len(cand) and cand.max() >= iou:
            used[int(np.argmax(cand))] = True
            tp += 1
        else:
            fp += 1
    return {"tp": tp, "fp": fp, "fn": int((~used).sum())}
