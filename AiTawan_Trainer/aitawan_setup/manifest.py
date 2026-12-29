"""File manifests: list every file of a folder with size + SHA256 and verify it later.

Used for the Python/PyTorch runtime pack (``runtime-manifest.json``) so the installer and ``doctor``
can prove that the extracted runtime is complete and unmodified.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

MANIFEST_SCHEMA = "aitawan-file-manifest/1"
IGNORED_DIR_NAMES = {"__pycache__"}
IGNORED_SUFFIXES = {".pyc"}


def sha256_file(path: Path, chunk: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def iter_files(root: Path, exclude: set[str] | None = None):
    """Yield (relative posix path, Path) for all regular files, sorted, skipping caches."""
    root = Path(root)
    exclude = exclude or set()
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIR_NAMES)
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix in IGNORED_SUFFIXES:
                continue
            rel = p.relative_to(root).as_posix()
            if rel in exclude:
                continue
            out.append((rel, p))
    return sorted(out)


def build_manifest(root: Path, info: dict | None = None, exclude: set[str] | None = None) -> dict:
    files = []
    total = 0
    for rel, p in iter_files(root, exclude):
        size = p.stat().st_size
        total += size
        files.append({"path": rel, "size": size, "sha256": sha256_file(p)})
    return {"schema": MANIFEST_SCHEMA, **(info or {}), "file_count": len(files), "total_size": total,
            "files": files}


def write_manifest(path: Path, manifest: dict) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def read_manifest(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{path}: not a file manifest (schema {data.get('schema')!r})")
    return data


@dataclass
class VerifyResult:
    checked: int
    missing: list[str]
    size_mismatch: list[str]
    hash_mismatch: list[str]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.size_mismatch or self.hash_mismatch)

    def summary(self, limit: int = 10) -> str:
        if self.ok:
            return f"OK - {self.checked} files verified"
        parts = []
        for label, items in (("missing", self.missing), ("wrong size", self.size_mismatch),
                             ("modified", self.hash_mismatch)):
            if items:
                shown = ", ".join(items[:limit]) + (" ..." if len(items) > limit else "")
                parts.append(f"{len(items)} {label}: {shown}")
        return "; ".join(parts)


def verify_manifest(root: Path, manifest: dict, *, deep: bool = True, progress=None) -> VerifyResult:
    """``deep=False`` checks existence + size only (seconds); ``deep=True`` also SHA256 (minutes for GBs)."""
    root = Path(root)
    missing, size_bad, hash_bad = [], [], []
    files = manifest["files"]
    for i, entry in enumerate(files):
        p = root / Path(*entry["path"].split("/"))
        if not p.is_file():
            missing.append(entry["path"])
        elif p.stat().st_size != entry["size"]:
            size_bad.append(entry["path"])
        elif deep and sha256_file(p) != entry["sha256"]:
            hash_bad.append(entry["path"])
        if progress is not None:
            progress(i + 1, len(files))
    return VerifyResult(len(files), missing, size_bad, hash_bad)
