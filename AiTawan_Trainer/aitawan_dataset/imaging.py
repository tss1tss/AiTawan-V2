"""Small image helpers (Pillow + numpy only)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

EXIF_ORIENTATION_TAG = 0x0112


@dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int
    exif_orientation: int  # 1 = normal; anything else means viewers may show it rotated


class ImageReadError(Exception):
    pass


def read_image_info(path: Path) -> ImageInfo:
    """Header-only read of the stored pixel size (EXIF rotation is NOT applied)."""
    try:
        with Image.open(path) as im:
            orientation = 1
            try:
                orientation = int(im.getexif().get(EXIF_ORIENTATION_TAG, 1) or 1)
            except Exception:  # noqa: BLE001 - broken EXIF is not fatal
                orientation = 1
            return ImageInfo(im.width, im.height, orientation)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageReadError(f"cannot open image: {exc}") from exc


def verify_image(path: Path) -> None:
    """Fully decode the image; raises ImageReadError if the file is truncated or corrupt."""
    try:
        with Image.open(path) as im:
            im.load()
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageReadError(f"corrupt image: {exc}") from exc


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def dhash(path: Path) -> int:
    """64-bit difference hash (for near-duplicate detection)."""
    try:
        with Image.open(path) as im:
            small = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageReadError(f"cannot hash image: {exc}") from exc
    px = np.asarray(small, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def near_duplicate_pairs(hashes: list[int], max_distance: int) -> list[tuple[int, int, int]]:
    """All index pairs (i, j, distance) with Hamming distance <= max_distance (i < j)."""
    if len(hashes) < 2:
        return []
    arr = np.array(hashes, dtype=np.uint64)
    out: list[tuple[int, int, int]] = []
    for i in range(len(arr) - 1):
        dist = np.bitwise_count(arr[i + 1:] ^ arr[i])
        for k in np.nonzero(dist <= max_distance)[0]:
            out.append((i, i + 1 + int(k), int(dist[k])))
    return out


def polygon_area(points: list[tuple[float, float]]) -> float:
    """Shoelace area (same units as the points)."""
    if len(points) < 3:
        return 0.0
    xs = np.array([p[0] for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)
    return float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2.0)
