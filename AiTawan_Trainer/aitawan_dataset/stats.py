"""Dataset statistics (per class counts, bbox size buckets, classification counts)."""

from __future__ import annotations

from collections.abc import Iterable

from aitawan_dataset.format import Annotation, DatasetInfo

# COCO size buckets in pixel area
SMALL_AREA = 32 * 32
LARGE_AREA = 96 * 96


def size_bucket(area_px: float) -> str:
    if area_px < SMALL_AREA:
        return "small"
    if area_px < LARGE_AREA:
        return "medium"
    return "large"


def compute_stats(info: DatasetInfo, annotations: Iterable[Annotation]) -> dict:
    per_class = {
        c: {"objects": 0, "images": 0, "difficult": 0, "small": 0, "medium": 0, "large": 0}
        for c in info.classes
    }
    per_image_class = {c: 0 for c in info.image_classes}
    unknown_classes: dict[str, int] = {}
    images = backgrounds = objects = no_classification = 0

    for ann in annotations:
        images += 1
        if not ann.objects:
            backgrounds += 1
        if not ann.classification:
            no_classification += 1
        for c in ann.classification:
            if c in per_image_class:
                per_image_class[c] += 1
            else:
                unknown_classes[c] = unknown_classes.get(c, 0) + 1
        seen: set[str] = set()
        for obj in ann.objects:
            objects += 1
            entry = per_class.get(obj.cls)
            if entry is None:
                unknown_classes[obj.cls] = unknown_classes.get(obj.cls, 0) + 1
                continue
            entry["objects"] += 1
            entry["difficult"] += int(obj.difficult)
            _, _, w, h = obj.effective_bbox()
            entry[size_bucket(max(w, 0) * ann.width * max(h, 0) * ann.height)] += 1
            seen.add(obj.cls)
        for c in seen:
            per_class[c]["images"] += 1

    counts = [v["objects"] for v in per_class.values() if v["objects"] > 0]
    imbalance = (max(counts) / min(counts)) if counts else None
    return {
        "images": images,
        "background_images": backgrounds,
        "objects": objects,
        "classes": per_class,
        "image_classes": per_image_class,
        "images_without_classification": no_classification,
        "unknown_classes": unknown_classes,
        "class_imbalance_ratio": round(imbalance, 2) if imbalance is not None else None,
    }


def format_stats(stats: dict, info: DatasetInfo) -> str:
    lines = [
        f"Images: {stats['images']}   objects: {stats['objects']}   "
        f"background (no objects): {stats['background_images']}",
    ]
    if info.classes:
        lines.append("")
        lines.append(f"{'class':<24}{'objects':>9}{'images':>8}{'small':>7}{'medium':>8}{'large':>7}{'diff.':>7}")
        for name, c in stats["classes"].items():
            lines.append(f"{name:<24}{c['objects']:>9}{c['images']:>8}{c['small']:>7}"
                         f"{c['medium']:>8}{c['large']:>7}{c['difficult']:>7}")
        if stats["class_imbalance_ratio"] is not None:
            lines.append(f"class imbalance (max/min objects): {stats['class_imbalance_ratio']}")
    if info.image_classes:
        lines.append("")
        lines.append(f"{'image class':<24}{'images':>9}")
        for name, n in stats["image_classes"].items():
            lines.append(f"{name:<24}{n:>9}")
        lines.append(f"images without classification: {stats['images_without_classification']}")
    return "\n".join(lines)
