"""Image Slide node: folder order, subfolders, loop / stop at the end, unreadable files, Thai paths."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from AiTawan.builtin_nodes.image_slide import END_STOP, ImageSlideNode, list_images, natural_key  # noqa: E402
from AiTawan.core.base_node import NodeUserError  # noqa: E402
from AiTawan.messages.schemas import NodeMessage  # noqa: E402
from AiTawan.sdk import images  # noqa: E402


def _img(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", np.full((6, 8, 3), value, np.uint8))
    assert ok
    buf.tofile(str(path))                       # works with non-ASCII paths


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "ภาพทดสอบ"
    for name, v in (("img10.png", 10), ("img2.png", 2), ("IMG1.jpg", 1)):
        _img(root / name, v)
    _img(root / "b_sub" / "x1.png", 101)
    _img(root / "a_sub" / "y1.png", 100)
    (root / "notes.txt").write_text("not an image")
    return root


def _run(node):
    return asyncio.run(node.process(NodeMessage(payload={"keep": 1})))


def test_natural_order_and_subfolders(folder):
    names = [p.split("\\")[-1].split("/")[-1] for p in list_images(str(folder), False)]
    assert names == ["IMG1.jpg", "img2.png", "img10.png"]
    rel = [p[len(str(folder)) + 1:].replace("\\", "/") for p in list_images(str(folder), True)]
    assert rel == ["IMG1.jpg", "img2.png", "img10.png", "a_sub/y1.png", "b_sub/x1.png"]
    assert natural_key("a2") < natural_key("A10")


def test_loop_back_to_first(folder):
    node = ImageSlideNode("s1", params={"folder": str(folder)})
    try:
        seen = []
        for _ in range(4):
            out = _run(node)
            info = out.payload["image_slide"]
            seen.append((info["name"], info["index"], info["count"]))
            assert out.payload["keep"] == 1 and int(images.read(out.img)[0, 0, 0]) in (1, 2, 10)
        assert seen == [("IMG1.jpg", 1, 3), ("img2.png", 2, 3), ("img10.png", 3, 3), ("IMG1.jpg", 1, 3)]
        assert node.status == "1/3"
    finally:
        node.dispose()


def test_stop_at_last_then_restart(folder):
    node = ImageSlideNode("s2", params={"folder": str(folder), "subfolders": True, "at_end": END_STOP})
    try:
        outs = [_run(node) for _ in range(6)]
        assert [o.payload["image_slide"]["relative_path"] for o in outs[:5]] == [
            "IMG1.jpg", "img2.png", "img10.png", "a_sub/y1.png", "b_sub/x1.png"]
        assert outs[5] is None and node.status == "end 5/5"
        assert _run(node) is None                                  # still stopped
        node.on_flow_halted()                                      # Stop / Start Flow -> from the first image
        assert _run(node).payload["image_slide"]["index"] == 1
        node.update_params({"subfolders": False})                  # a settings change also restarts
        assert _run(node).payload["image_slide"]["count"] == 3
    finally:
        node.dispose()


def test_errors_are_clear_and_unreadable_files_are_skipped(tmp_path, folder):
    node = ImageSlideNode("s3")
    with pytest.raises(NodeUserError, match="No image folder"):
        _run(node)
    node.update_params({"folder": str(tmp_path / "missing")})
    with pytest.raises(NodeUserError, match="not found"):
        _run(node)
    empty = tmp_path / "empty"
    empty.mkdir()
    node.update_params({"folder": str(empty)})
    with pytest.raises(NodeUserError, match="subfolders are off"):
        _run(node)
    (folder / "img3.png").write_bytes(b"broken")
    node.update_params({"folder": str(folder)})
    try:
        assert _run(node).payload["image_slide"]["name"] == "IMG1.jpg"
        assert _run(node).payload["image_slide"]["name"] == "img2.png"
        with pytest.raises(NodeUserError, match="img3.png"):
            _run(node)
        assert _run(node).payload["image_slide"]["name"] == "img10.png"     # skipped, continues
    finally:
        node.dispose()


def test_registered():
    from AiTawan.core.node_registry import global_node_registry

    spec = global_node_registry.get_spec("ImageSlideNode")
    assert spec is not None and spec.get_param("folder").type == "folder"
    assert spec.get_param("at_end").options == ["Loop back to the first image", "Stop at the last image"]
