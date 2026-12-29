"""Commands to a running training (engine-gui-design 2.6): pause / resume / stop / save_now / export.

``FileControl`` (``runs/<id>/control.json``) is used by the CLI and works without any network library.
The GUI will add a ZMQ channel with the same ``poll()`` interface.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

from aitawan_trainer.protocol.run import now_iso, write_json_atomic

COMMANDS = ("pause", "resume", "stop", "save_now", "export")


def send_file_command(control_json: Path, command: str) -> int:
    if command not in COMMANDS:
        raise ValueError(f"unknown command {command!r}")
    try:
        seq = json.loads(Path(control_json).read_text(encoding="utf-8")).get("seq", 0)
    except (OSError, json.JSONDecodeError):
        seq = 0
    write_json_atomic(control_json, {"seq": seq + 1, "command": command, "t": now_iso()})
    return seq + 1


class FileControl:
    def __init__(self, control_json: Path):
        self.path = Path(control_json)
        self._seen = self._read().get("seq", 0)   # ignore commands written before this training started

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def poll(self) -> list[str]:
        data = self._read()
        seq = data.get("seq", 0)
        if seq > self._seen and data.get("command") in COMMANDS:
            self._seen = seq
            return [data["command"]]
        return []


class QueueControl:
    """In-process control (tests, embedding)."""

    def __init__(self):
        self.queue: deque[str] = deque()

    def send(self, command: str) -> None:
        if command not in COMMANDS:
            raise ValueError(command)
        self.queue.append(command)

    def poll(self) -> list[str]:
        out = list(self.queue)
        self.queue.clear()
        return out


class NoControl:
    def poll(self) -> list[str]:
        return []
