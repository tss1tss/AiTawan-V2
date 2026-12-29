"""Tests of My Box (template). Run in this folder with the platform's Python:  python -m pytest -q tests"""

from pathlib import Path

import numpy as np
import pytest

from AiTawan.sdk import NodeUserError, images
from AiTawan.sdk.testing import load_plugin, make_image_message, run_node

PLUGIN = Path(__file__).resolve().parents[1]


@pytest.fixture
def node():
    nodes = load_plugin(PLUGIN)                      # loads the folder exactly like the platform
    box = nodes["MyBoxNode"]("my_box_test")
    yield box
    box.dispose()


def test_threshold_known_values(node):
    frame = np.array([[[10, 10, 10], [200, 200, 200]]], np.uint8)          # 1 x 2 BGR: dark, bright
    node.update_params({"threshold": 100})
    out = run_node(node, make_image_message(frame))
    assert images.read(out.img).tolist() == [[0, 255]]
    assert out.payload["my_box"]["white_pixels"] == 1


def test_inverted_and_color(node):
    frame = np.full((4, 5, 3), 200, np.uint8)
    node.update_params({"threshold": 100, "mode": "Inverted", "keep_color": True})
    result = images.read(run_node(node, make_image_message(frame)).img)
    assert result.shape == (4, 5, 3) and int(result.max()) == 0


def test_no_image_is_a_clear_error(node):
    with pytest.raises(NodeUserError, match="needs an image"):
        run_node(node)
