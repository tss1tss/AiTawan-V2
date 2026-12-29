"""Image work of My Box - plain functions: no platform imports, easy to unit-test, runs in a worker thread."""

from __future__ import annotations

import cv2
import numpy as np

MODES = ("Binary", "Inverted")


def threshold_image(frame: np.ndarray, threshold: int, mode: str = "Binary",
                    keep_color: bool = False) -> tuple[np.ndarray, dict]:
    """Threshold a BGR or gray frame. Returns (result image, info for msg.payload)."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kind = cv2.THRESH_BINARY_INV if mode == "Inverted" else cv2.THRESH_BINARY
    _t, mask = cv2.threshold(gray, int(threshold), 255, kind)
    white = int(np.count_nonzero(mask))
    info = {"threshold": int(threshold), "mode": mode, "white_pixels": white,
            "white_ratio": round(white / mask.size, 4) if mask.size else 0.0}
    result = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if keep_color else mask
    return result, info
