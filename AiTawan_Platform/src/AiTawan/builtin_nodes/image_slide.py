"""Image Slide Node: outputs the next image of a folder every time a message arrives.

    Trigger -> Image Slide -> (model / Debug ...)        one press = one image
    loop the output back into the Trigger                 = play the whole folder

* folder chosen in the settings, optionally with all subfolders
* order: natural file-name order like Windows Explorer (img2 before img10); subfolders sorted the same way
* at the end: loop back to the first image (the folder is scanned again, so new images are picked up), or stop:
  then the node outputs nothing more (status "end 120/120") until Stop / Start Flow or a settings change
* the image goes to a node-owned shared-memory block (AGENTS.md rules 3 & 7); folder scan and image decoding run
  in a worker thread (rule 6). Paths with Thai / non-ASCII characters work (read with numpy, decoded with OpenCV).
* an unreadable image is reported on the node (red) and skipped: the next message continues with the next image
"""

from __future__ import annotations

import asyncio
import os
import re
import threading
from typing import Any, Optional

import numpy as np

from AiTawan.core.base_node import BaseNode, NodeUserError
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
END_LOOP = "Loop back to the first image"
END_STOP = "Stop at the last image"
_DIGITS = re.compile(r"(\d+)")


def natural_key(text: str) -> tuple:
    """'img2' < 'img10' < 'img10a', 'img' < 'img2' (case-insensitive, extension compared last),
    close to Windows Explorer."""
    stem, ext = os.path.splitext(text)

    def parts(t: str) -> tuple:
        return tuple((0, int(p), "") if p.isdigit() else (1, 0, p.casefold()) for p in _DIGITS.split(t) if p)

    return parts(stem) + ((-1, 0, ""),) + parts(ext) + ((-1, 0, text),)


def list_images(folder: str, subfolders: bool) -> list[str]:
    """Absolute paths of the images in ``folder`` (and its subfolders), in natural order.
    Files of the folder itself come before its subfolders."""
    folder = os.path.abspath(folder)
    found: list[str] = []

    def walk(d: str) -> None:
        try:
            entries = list(os.scandir(d))
        except OSError:
            return
        for e in entries:
            try:
                if e.is_file() and e.name.lower().endswith(IMAGE_EXTENSIONS):
                    found.append(e.path)
                elif subfolders and e.is_dir(follow_symlinks=False) and not e.name.startswith((".", "$")):
                    walk(e.path)
            except OSError:
                continue

    walk(folder)

    def key(p: str) -> tuple:
        rel = os.path.relpath(p, folder).replace("\\", "/")
        parts = rel.split("/")
        return tuple((1, natural_key(x)) for x in parts[:-1]) + ((0, natural_key(parts[-1])),)

    found.sort(key=key)
    return found


def read_image(path: str) -> np.ndarray:
    """BGR (or grayscale) frame; works with non-ASCII paths on Windows (cv2.imread does not)."""
    import cv2

    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a readable image")
    return img


class ImageSlideNode(BaseNode):
    """One image per incoming message, from a folder."""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="ImageSlideNode",
            name="Image Slide",
            category="AI Vision",
            description="Outputs the next image of a folder each time a message arrives "
                        "(msg.img = shared-memory name). Natural file-name order; optionally includes subfolders; "
                        "at the end loops back or stops.",
            params=[
                ParamSpec(name="folder", type="folder", default="", label="Image folder",
                          description="Folder that contains the images"),
                ParamSpec(name="subfolders", type="bool", default=False, label="Include subfolders",
                          description="Also take the images of every subfolder (sorted by folder name)"),
                ParamSpec(name="at_end", type="select", options=[END_LOOP, END_STOP], default=END_LOOP,
                          label="After the last image",
                          description="Loop: start again from the first image. Stop: output nothing more until "
                                      "Stop / Start Flow or a settings change"),
            ],
            inputs=1,
            outputs=1,
        )

    def __init__(self, node_id: str, **kwargs: Any) -> None:
        self._files: Optional[list[str]] = None
        self._config: Optional[tuple] = None
        self._index = 0                 # next image to output
        self._lock = threading.Lock()
        super().__init__(node_id, **kwargs)

    # -- state -------------------------------------------------------------------------------
    def _current_config(self) -> tuple:
        folder = str(self.get_param("folder", "") or "").strip().strip('"')
        return folder, bool(self.get_param("subfolders", False))

    def reset(self) -> None:
        with self._lock:
            self._files, self._config, self._index = None, None, 0

    def on_flow_halted(self) -> None:
        self.reset()                    # Stop Flow -> the next Start begins with the first image

    def update_params(self, new_params: dict[str, Any]) -> None:
        super().update_params(new_params)
        if {"folder", "subfolders", "at_end"} & set(new_params):
            self.reset()

    # -- worker thread -------------------------------------------------------------------------
    def _next(self) -> Optional[tuple[str, int, int, Optional[np.ndarray], Optional[str]]]:
        """(path, number, count, frame or None, error or None); None = stopped at the end."""
        folder, sub = self._current_config()
        loop = str(self.get_param("at_end", END_LOOP)) != END_STOP
        with self._lock:
            if not folder:
                raise NodeUserError("No image folder selected - open the settings (gear) and choose a folder")
            if not os.path.isdir(folder):
                raise NodeUserError(f"Image folder not found: {folder}")
            if self._files is None or self._config != (folder, sub):
                self._files, self._config, self._index = list_images(folder, sub), (folder, sub), 0
            if self._index >= len(self._files):
                if not loop:
                    return None
                self._files, self._index = list_images(folder, sub), 0      # rescan: new images are picked up
            if not self._files:
                where = "this folder or its subfolders" if sub else "this folder (subfolders are off)"
                raise NodeUserError(f"No images ({', '.join(IMAGE_EXTENSIONS)}) in {where}: {folder}")
            path, number, count = self._files[self._index], self._index + 1, len(self._files)
            self._index += 1
        try:
            return path, number, count, read_image(path), None
        except (OSError, ValueError) as exc:
            return path, number, count, None, str(exc)

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        from AiTawan.sdk import images

        result = await asyncio.to_thread(self._next)
        if result is None:
            count = len(self._files or [])
            self.set_status(f"end {count}/{count}")
            return None
        path, number, count, frame, error = result
        if frame is None:
            raise NodeUserError(f"Cannot read image {number}/{count}: {path} ({error}) - skipped, "
                                "the next message continues with the next image")
        out = msg if msg is not None else NodeMessage()
        out.img = await asyncio.to_thread(images.write, frame, self, "slide")
        folder = self._current_config()[0]
        out.payload["image_slide"] = {
            "path": path,
            "name": os.path.basename(path),
            "relative_path": os.path.relpath(path, folder).replace("\\", "/"),
            "index": number,
            "count": count,
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
        }
        self.set_status(f"{number}/{count}")
        return out


__all__ = ["ImageSlideNode", "list_images", "natural_key", "read_image"]
