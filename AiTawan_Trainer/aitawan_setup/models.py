"""Offline model store (``C:\\ProgramData\\AiTawan\\models``).

Every model pack adds ONE catalog fragment, so installing / removing packs never has to merge a shared
file::

    models\\
        catalog.d\\dinov2-small-base.json      <- fragment of pack "dinov2-small-base"
        pretrained\\dinov2\\dinov2_vits14.pth
        LICENSES\\dinov2.txt

Fragment::

    {"schema": "aitawan-model-pack/1", "pack": "dinov2-small-base", "version": "1",
     "entries": [{"id": "dinov2-vits14", "task": "backbone", "file": "pretrained/dinov2/dinov2_vits14.pth",
                  "sha256": "...", "size": 88283115, "license": "Apache-2.0", "license_file": "LICENSES/dinov2.txt"}]}

The trainer loads weights ONLY through this catalog (docs: trainer-design section 7, "catalog-only").
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from aitawan_setup.manifest import sha256_file

PACK_SCHEMA = "aitawan-model-pack/1"
CATALOG_DIR = "catalog.d"


def default_models_dir() -> Path:
    env = os.environ.get("AITAWAN_MODELS_DIR")
    if env:
        return Path(env)
    base = os.environ.get("PROGRAMDATA") or os.environ.get("ALLUSERSPROFILE") or str(Path.home())
    return Path(base) / "AiTawan" / "models"


@dataclass
class ModelEntry:
    id: str
    task: str
    file: str
    sha256: str
    size: int
    license: str
    license_file: str
    pack: str


@dataclass
class Catalog:
    root: Path
    entries: dict[str, ModelEntry] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def path_of(self, model_id: str) -> Path:
        e = self.entries[model_id]
        return self.root / Path(*PurePosixPath(e.file).parts)


def _safe_rel(rel: str) -> bool:
    p = PurePosixPath(rel)
    return bool(rel) and not p.is_absolute() and ".." not in p.parts and ":" not in p.parts[0]


def load_catalog(models_dir: Path | None = None) -> Catalog:
    root = Path(models_dir or default_models_dir())
    cat = Catalog(root)
    frag_dir = root / CATALOG_DIR
    if not frag_dir.is_dir():
        return cat
    for frag in sorted(frag_dir.glob("*.json")):
        try:
            data = json.loads(frag.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            cat.problems.append(f"{frag.name}: unreadable ({exc})")
            continue
        if data.get("schema") != PACK_SCHEMA:
            cat.problems.append(f"{frag.name}: unknown schema {data.get('schema')!r}")
            continue
        for raw in data.get("entries", []):
            try:
                entry = ModelEntry(pack=data["pack"], **{k: raw[k] for k in (
                    "id", "task", "file", "sha256", "size", "license", "license_file")})
            except KeyError as exc:
                cat.problems.append(f"{frag.name}: entry without {exc}")
                continue
            if not (_safe_rel(entry.file) and _safe_rel(entry.license_file)):
                cat.problems.append(f"{frag.name}: unsafe path in entry {entry.id}")
                continue
            if entry.id in cat.entries:
                cat.problems.append(f"{frag.name}: model id {entry.id} also in pack {cat.entries[entry.id].pack}")
                continue
            cat.entries[entry.id] = entry
    return cat


def verify_catalog(cat: Catalog, *, deep: bool = False) -> list[str]:
    problems = list(cat.problems)
    for e in cat.entries.values():
        p = cat.path_of(e.id)
        lic = cat.root / Path(*PurePosixPath(e.license_file).parts)
        if not p.is_file():
            problems.append(f"{e.id}: file missing ({e.file})")
            continue
        if p.stat().st_size != e.size:
            problems.append(f"{e.id}: wrong size")
        elif deep and sha256_file(p) != e.sha256:
            problems.append(f"{e.id}: SHA256 mismatch (file damaged or replaced)")
        if not lic.is_file():
            problems.append(f"{e.id}: license file missing ({e.license_file})")
    return problems


# ---------------------------------------------------------------------------
# Building a pack (team side)
# ---------------------------------------------------------------------------


def build_pack_tree(spec: dict, source_dir: Path, staging: Path) -> dict:
    """Copy the files named in ``spec`` into ``staging`` and write the catalog fragment.

    spec = {"pack": "dinov2-small-base", "version": "1",
            "entries": [{"id", "task", "source", "file", "license", "license_source", "license_file"}]}
    Refuses entries without a license file: nothing enters a pack without its license text.
    """
    staging = Path(staging)
    if staging.exists():
        shutil.rmtree(staging)
    entries = []
    for item in spec["entries"]:
        for key in ("id", "task", "source", "file", "license", "license_source", "license_file"):
            if not item.get(key):
                raise ValueError(f"pack entry {item.get('id')!r}: '{key}' is required")
        if not (_safe_rel(item["file"]) and _safe_rel(item["license_file"])):
            raise ValueError(f"pack entry {item['id']}: unsafe destination path")
        src = Path(source_dir) / item["source"]
        lic = Path(source_dir) / item["license_source"]
        if not src.is_file():
            raise FileNotFoundError(f"weights not found: {src}")
        if not lic.is_file():
            raise FileNotFoundError(f"license text not found: {lic}")
        dst = staging / Path(*PurePosixPath(item["file"]).parts)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        ldst = staging / Path(*PurePosixPath(item["license_file"]).parts)
        ldst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lic, ldst)
        entries.append({"id": item["id"], "task": item["task"], "file": item["file"],
                        "sha256": sha256_file(dst), "size": dst.stat().st_size,
                        "license": item["license"], "license_file": item["license_file"]})
    fragment = {"schema": PACK_SCHEMA, "pack": spec["pack"], "version": str(spec.get("version", "1")),
                "entries": entries}
    frag_path = staging / CATALOG_DIR / f"{spec['pack']}.json"
    frag_path.parent.mkdir(parents=True, exist_ok=True)
    frag_path.write_text(json.dumps(fragment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return fragment
