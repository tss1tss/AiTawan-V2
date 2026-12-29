"""``train_log.jsonl``: one JSON object per line, append-only (engine-gui-design 1.4).

Every event: ``{"t": iso-time, "type": ..., "epoch": int, "step": int, ...}``. A reader must tolerate a
half-written last line (power loss), so ``read_events`` skips lines that are not valid JSON.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

from aitawan_trainer.protocol.run import now_iso

EVENT_TYPES = ("run_start", "resume", "step", "epoch_end", "eval", "checkpoint", "warning", "state",
               "test_report", "error", "run_end", "export")


class EventWriter:
    def __init__(self, path: Path, *, fsync_every: int = 20, listeners: list[Callable[[dict], None]] | None = None,
                 step_interval_s: float = 1.0, step_every: int = 20):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8", newline="\n")  # noqa: SIM115 - long-lived handle
        self._since_sync = 0
        self.fsync_every = fsync_every
        self.listeners = list(listeners or [])
        self.step_interval_s = step_interval_s
        self.step_every = step_every
        self._last_step_emit = 0.0
        self._steps_since_emit = 0

    def emit(self, type_: str, **data) -> dict:
        if type_ not in EVENT_TYPES:
            raise ValueError(f"unknown event type {type_!r}")
        event = {"t": now_iso(), "type": type_, **data}
        self._f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        self._f.flush()
        self._since_sync += 1
        if type_ != "step" or self._since_sync >= self.fsync_every:
            os.fsync(self._f.fileno())
            self._since_sync = 0
        for fn in self.listeners:
            fn(event)
        return event

    def step(self, **data) -> dict | None:
        """Throttled ``step`` event: every ``step_every`` steps or ``step_interval_s`` seconds."""
        self._steps_since_emit += 1
        now = time.monotonic()
        if self._steps_since_emit >= self.step_every or now - self._last_step_emit >= self.step_interval_s:
            self._steps_since_emit = 0
            self._last_step_emit = now
            return self.emit("step", **data)
        return None

    def close(self) -> None:
        if not self._f.closed:
            self._f.flush()
            os.fsync(self._f.fileno())
            self._f.close()


def read_events(path: Path, types: set[str] | None = None) -> list[dict]:
    out = []
    p = Path(path)
    if not p.is_file():
        return out
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn last line after a crash
            if types is None or ev.get("type") in types:
                out.append(ev)
    return out
