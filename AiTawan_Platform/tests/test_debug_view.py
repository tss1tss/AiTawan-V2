"""Debug view keeps up with camera loops: only the newest waiting frame is drawn, large frames are shrunk first."""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from AiTawan.core.shm_manager import SharedMemoryManager  # noqa: E402
from AiTawan.messages.schemas import NodeSpec  # noqa: E402
from AiTawan.ui.canvas import node_item  # noqa: E402
from AiTawan.ui.canvas.node_item import NodeGraphicsItem  # noqa: E402


@pytest.fixture
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)


def _wait(qapp, cond, seconds=1.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    return False


def test_burst_of_updates_draws_first_and_newest_only(qapp, monkeypatch):
    item = NodeGraphicsItem("dbg", NodeSpec(node_type="DebugNode", name="Debug"))
    drawn = []
    real = item.update_debug_data
    monkeypatch.setattr(item, "update_debug_data",
                        lambda payload=None, img_name=None: (drawn.append(payload["n"]), real(payload, img_name)))
    for n in range(50):                                   # 50 messages arrive at once (UI was busy)
        item.set_status("debug", data={"payload": {"n": n}, "img": None})
    assert drawn == [0]                                   # first one at once (no added delay)
    assert _wait(qapp, lambda: drawn[-1] == 49)
    assert drawn == [0, 49]                               # the 48 in between are skipped, never queued
    assert '"n": 49' in item.debug_json_text


def test_large_frame_is_shrunk_before_conversion(qapp):
    item = NodeGraphicsItem("dbg2", NodeSpec(node_type="DebugNode", name="Debug"))
    big = np.zeros((2048, 2448, 3), np.uint8)
    big[:, :, 2] = 200                                    # red (BGR)
    name = SharedMemoryManager.write(big)
    try:
        item.update_debug_data(payload={}, img_name=name)
        pm = item.debug_pixmap
        assert max(pm.width(), pm.height()) == node_item.DEBUG_MAX_SIDE
        assert abs(pm.width() / pm.height() - 2448 / 2048) < 0.01
        assert pm.toImage().pixelColor(5, 5).red() == 200
    finally:
        SharedMemoryManager.release(name)
    small = np.zeros((100, 120, 3), np.uint8)
    assert node_item._shrink_for_display(small) is small   # small frames untouched
