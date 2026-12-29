"""Process-level guards (engine-gui-design 2.8): one training per GPU, keep Windows awake while training."""

from __future__ import annotations

import json
import os
from pathlib import Path

from aitawan_trainer.protocol.run import now_iso, pid_alive


def default_lock_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "AiTawan" / "trainer" / "gpu.lock"


class GpuBusy(Exception):
    pass


class GpuLock:
    """Exclusive lock file with the owner's PID; a lock whose PID is gone is taken over."""

    def __init__(self, path: Path | None = None, run_id: str = ""):
        self.path = Path(path or default_lock_path())
        self.run_id = run_id
        self.held = False

    def owner(self) -> dict | None:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                owner = self.owner()
                if owner and pid_alive(owner.get("pid")) and owner.get("pid") != os.getpid():
                    raise GpuBusy(f"another training is running on this PC (run {owner.get('run_id')}, "
                                  f"pid {owner.get('pid')})") from None
                self.path.unlink(missing_ok=True)   # stale lock
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"pid": os.getpid(), "run_id": self.run_id, "since": now_iso()}, f)
            self.held = True
            return
        raise GpuBusy(f"cannot create {self.path}")

    def release(self) -> None:
        if self.held:
            owner = self.owner()
            if owner and owner.get("pid") == os.getpid():
                self.path.unlink(missing_ok=True)
            self.held = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


class KeepAwake:
    """Windows: prevent sleep while training (screen may still turn off). No-op elsewhere."""

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def __enter__(self):
        if os.name == "nt":
            import ctypes  # noqa: PLC0415

            ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED)
        return self

    def __exit__(self, *exc):
        if os.name == "nt":
            import ctypes  # noqa: PLC0415

            ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
