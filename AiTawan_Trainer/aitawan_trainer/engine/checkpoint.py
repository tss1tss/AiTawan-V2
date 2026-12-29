"""Checkpoint files (engine-gui-design 3): atomic write, ``last`` / ``last.prev`` rotation, sidecar JSON
with SHA256, fallback to ``last.prev`` when ``last`` is damaged.

The serializer is injected: ``torch.save`` / ``torch.load(weights_only=True)`` in the trainer, pickle in the
backend-free tests. Everything here is independent of PyTorch.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path

from aitawan_trainer.protocol.run import now_iso, replace_retry, write_json_atomic

CKPT_FORMAT = "aitawan-ckpt/1"
EXT = ".pt"


class CheckpointError(Exception):
    pass


class NoCheckpoint(CheckpointError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def _fsync_file(path: Path) -> None:
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


class CheckpointStore:
    def __init__(self, directory: Path, save_fn: Callable[[object, Path], None], load_fn: Callable[[Path], object]):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.save_fn = save_fn
        self.load_fn = load_fn

    def path(self, name: str) -> Path:
        return self.dir / f"{name}{EXT}"

    def meta_path(self, name: str) -> Path:
        return self.dir / f"{name}.json"

    def cleanup_tmp(self) -> list[str]:
        removed = []
        for p in self.dir.glob("*.tmp"):
            p.unlink()
            removed.append(p.name)
        return removed

    def _write(self, name: str, payload: object, meta: dict) -> dict:
        final = self.path(name)
        tmp = final.with_name(final.name + ".tmp")
        self.save_fn(payload, tmp)
        _fsync_file(tmp)
        info = {"format": CKPT_FORMAT, "file": final.name, "sha256": _sha256(tmp), "size": tmp.stat().st_size,
                "saved": now_iso(), **meta}
        return {"tmp": tmp, "final": final, "info": info}

    def save(self, name: str, payload: object, meta: dict) -> dict:
        """Atomic write of ``name`` (no rotation) - used for best / epoch_NNNN."""
        w = self._write(name, payload, meta)
        replace_retry(w["tmp"], w["final"])
        write_json_atomic(self.meta_path(name), w["info"])
        return w["info"]

    def save_last(self, payload: object, meta: dict) -> dict:
        """``last`` with rotation: previous ``last`` becomes ``last.prev`` (always one complete fallback)."""
        w = self._write("last", payload, meta)
        if self.path("last").exists():
            replace_retry(self.path("last"), self.path("last.prev"))
            if self.meta_path("last").exists():
                replace_retry(self.meta_path("last"), self.meta_path("last.prev"))
        replace_retry(w["tmp"], w["final"])
        write_json_atomic(self.meta_path("last"), w["info"])
        return w["info"]

    def read_meta(self, name: str) -> dict | None:
        try:
            return json.loads(self.meta_path(name).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def verify(self, name: str) -> tuple[bool, str]:
        p, meta = self.path(name), self.read_meta(name)
        if not p.is_file():
            return False, "file missing"
        if meta is None:
            return False, "sidecar .json missing"
        if p.stat().st_size != meta.get("size"):
            return False, "size differs from sidecar"
        if _sha256(p) != meta.get("sha256"):
            return False, "SHA256 differs from sidecar"
        return True, "ok"

    def load(self, name: str) -> tuple[object, dict]:
        ok, why = self.verify(name)
        if not ok:
            raise CheckpointError(f"{name}{EXT}: {why}")
        try:
            return self.load_fn(self.path(name)), self.read_meta(name)
        except Exception as exc:  # noqa: BLE001 - any unpickling / torch error = damaged
            raise CheckpointError(f"{name}{EXT}: cannot be loaded ({type(exc).__name__}: {exc})") from exc

    # -- backups: full copies of last.pt every N epochs (fallback when last and last.prev are both damaged)
    def backup_names(self) -> list[str]:
        """Newest first, as names usable with load(): ``backup/epoch_0004``."""
        d = self.dir / "backup"
        if not d.is_dir():
            return []
        return [f"backup/{p.stem}" for p in sorted(d.glob(f"*{EXT}"), reverse=True)]

    def backup_last(self, tag: str, keep: int) -> dict:
        ok, why = self.verify("last")
        if not ok:
            raise CheckpointError(f"cannot back up last{EXT}: {why}")
        (self.dir / "backup").mkdir(exist_ok=True)
        name = f"backup/{tag}"
        final = self.path(name)
        tmp = final.with_name(final.name + ".tmp")
        shutil.copyfile(self.path("last"), tmp)
        _fsync_file(tmp)
        replace_retry(tmp, final)
        info = {**self.read_meta("last"), "file": final.name, "backup_of": f"last{EXT}", "saved": now_iso()}
        write_json_atomic(self.meta_path(name), info)
        for old in self.backup_names()[keep:]:
            for p in (self.path(old), self.meta_path(old)):
                try:
                    p.unlink()
                except OSError:
                    pass
        return info

    def load_latest(self) -> tuple[object, dict, str, list[str]]:
        """(payload, meta, used_name, problems). Tries ``last``, ``last.prev``, then the backups (newest first)."""
        problems = []
        for name in ("last", "last.prev", *self.backup_names()):
            if not self.path(name).exists() and self.read_meta(name) is None:
                continue
            try:
                payload, meta = self.load(name)
                return payload, meta, name, problems
            except CheckpointError as exc:
                problems.append(str(exc))
        if problems:
            raise CheckpointError("no usable checkpoint: " + "; ".join(problems))
        raise NoCheckpoint(f"no checkpoint in {self.dir}")
