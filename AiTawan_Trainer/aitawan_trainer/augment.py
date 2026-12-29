"""Image augmentation for classification training - numpy + Pillow only (no torch), so the GUI can show a
preview with exactly the code the trainer uses.

Every random number comes from the per-sample generator (engine.sampler.sample_rng), so an image gets the
same augmentation in the same epoch whatever the number of workers or a resume.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageFilter

GRAY = np.array([0.299, 0.587, 0.114], dtype=np.float32)
FILL = (124, 116, 104)                      # mean colour (ImageNet mean x 255) for areas rotated in

# resolved values of each preset (the GUI fills the fields with these; the config stores the values)
PRESETS: dict[str, dict] = {
    "none": {"crop_scale": 1.0, "hflip": 0.0, "vflip": 0.0, "rotate90": 0.0, "rotate": 0.0, "brightness": 0.0,
             "contrast": 0.0, "saturation": 0.0, "hue": 0.0, "grayscale": 0.0, "blur": 0.0, "noise": 0.0,
             "cutout": 0.0},
    "light": {"crop_scale": 1.0, "hflip": 0.5, "vflip": 0.0, "rotate90": 0.0, "rotate": 0.0, "brightness": 0.2,
              "contrast": 0.2, "saturation": 0.0, "hue": 0.0, "grayscale": 0.0, "blur": 0.0, "noise": 0.0,
              "cutout": 0.0},
    "standard": {"crop_scale": 0.7, "hflip": 0.5, "vflip": 0.0, "rotate90": 0.0, "rotate": 10.0,
                 "brightness": 0.25, "contrast": 0.25, "saturation": 0.2, "hue": 0.02, "grayscale": 0.0,
                 "blur": 0.0, "noise": 0.0, "cutout": 0.0},
    "strong": {"crop_scale": 0.5, "hflip": 0.5, "vflip": 0.0, "rotate90": 0.0, "rotate": 20.0,
               "brightness": 0.35, "contrast": 0.35, "saturation": 0.35, "hue": 0.04, "grayscale": 0.1,
               "blur": 0.2, "noise": 0.03, "cutout": 0.3},
}
for _p in PRESETS.values():                 # detection-only geometry (not used by classification)
    _p.update(mosaic=0.0, scale=0.0, translate=0.0)

# detection: the geometry moves boxes / polygons with the image; crop_scale and cutout are not used
DETECT_PRESETS: dict[str, dict] = {
    "none": dict(PRESETS["none"]),
    "light": {**PRESETS["none"], "hflip": 0.5, "brightness": 0.2, "contrast": 0.2, "scale": 0.1,
              "translate": 0.05},
    "standard": {**PRESETS["none"], "hflip": 0.5, "brightness": 0.25, "contrast": 0.25, "saturation": 0.3,
                 "hue": 0.015, "scale": 0.3, "translate": 0.1, "rotate": 5.0, "mosaic": 0.5},
    "strong": {**PRESETS["none"], "hflip": 0.5, "brightness": 0.35, "contrast": 0.35, "saturation": 0.4,
               "hue": 0.02, "scale": 0.5, "translate": 0.2, "rotate": 15.0, "mosaic": 1.0, "blur": 0.1,
               "noise": 0.02},
}
PRESET_NAMES = {"none": "ไม่ใช้", "light": "เบา", "standard": "มาตรฐาน", "strong": "แรง", "custom": "กำหนดเอง"}


def _get(cfg, key: str) -> float:
    if cfg is None:
        return 0.0
    return float(cfg[key] if isinstance(cfg, dict) else getattr(cfg, key))


def is_active(cfg) -> bool:
    return cfg is not None and any(_get(cfg, k) != v for k, v in PRESETS["none"].items())


def resize_plain(img: Image.Image, size: int) -> Image.Image:
    return img.resize((size, size), Image.Resampling.BILINEAR)


def photometric(img: Image.Image, size: int, rng: np.random.Generator, cfg) -> np.ndarray:
    """Colour / blur / noise part (shared by classification and detection). Returns float32 HxWx3, not clipped."""
    hue = _get(cfg, "hue")
    if hue > 0:
        hsv = np.asarray(img.convert("HSV")).copy()
        hsv[..., 0] = (hsv[..., 0].astype(np.int16) + int(round(rng.uniform(-hue, hue) * 255))) % 256
        img = Image.fromarray(hsv, "HSV").convert("RGB")
    if rng.random() < _get(cfg, "blur"):
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.5)) * size / 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    b = _get(cfg, "brightness")
    if b > 0:
        arr = arr * rng.uniform(1 - b, 1 + b)
    c = _get(cfg, "contrast")
    if c > 0:
        m = float((arr @ GRAY).mean())
        arr = (arr - m) * rng.uniform(1 - c, 1 + c) + m
    s = _get(cfg, "saturation")
    if s > 0:
        g = (arr @ GRAY)[..., None]
        arr = g + (arr - g) * rng.uniform(1 - s, 1 + s)
    if rng.random() < _get(cfg, "grayscale"):
        arr = np.repeat((arr @ GRAY)[..., None], 3, axis=2)
    n = _get(cfg, "noise")
    if n > 0:
        arr = arr + rng.normal(0.0, rng.uniform(0, n), arr.shape).astype(np.float32)
    return arr


def augment_image(img: Image.Image, size: int, rng: np.random.Generator, cfg) -> np.ndarray:
    """RGB PIL image -> float32 HxWx3 in [0, 1] of shape (size, size, 3), augmented with ``cfg``."""
    w, h = img.size
    crop = _get(cfg, "crop_scale")
    if 0 < crop < 1:
        area = rng.uniform(crop, 1.0) * w * h
        ratio = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
        cw = min(w, max(1, int(round(math.sqrt(area * ratio)))))
        ch = min(h, max(1, int(round(math.sqrt(area / ratio)))))
        x0 = int(rng.integers(0, w - cw + 1))
        y0 = int(rng.integers(0, h - ch + 1))
        img = img.resize((size, size), Image.Resampling.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch))
    else:
        img = resize_plain(img, size)
    if rng.random() < _get(cfg, "rotate90"):
        img = img.transpose((Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                             Image.Transpose.ROTATE_270)[int(rng.integers(0, 3))])
    deg = _get(cfg, "rotate")
    if deg > 0:
        img = img.rotate(float(rng.uniform(-deg, deg)), Image.Resampling.BILINEAR, fillcolor=FILL)
    if rng.random() < _get(cfg, "hflip"):
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < _get(cfg, "vflip"):
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    arr = photometric(img, size, rng, cfg)
    if rng.random() < _get(cfg, "cutout"):
        area = rng.uniform(0.02, 0.2) * size * size
        ratio = rng.uniform(0.5, 2.0)
        eh = min(size, max(1, int(math.sqrt(area / ratio))))
        ew = min(size, max(1, int(math.sqrt(area * ratio))))
        y = int(rng.integers(0, size - eh + 1))
        x = int(rng.integers(0, size - ew + 1))
        arr = arr.copy()
        arr[y:y + eh, x:x + ew] = 0.5
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def load_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def preview(path: str, size: int, cfg, n: int = 8, seed: int = 0) -> list[np.ndarray]:
    """``n`` augmented versions of one image as uint8 HxWx3 (the first one is the original, resized)."""
    img = load_rgb(path)
    out = [np.asarray(resize_plain(img, size), dtype=np.uint8)]
    for i in range(1, n):
        arr = augment_image(img, size, np.random.default_rng([seed, i]), cfg)
        out.append((arr * 255 + 0.5).astype(np.uint8))
    return out
