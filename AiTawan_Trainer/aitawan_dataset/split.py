"""``aitawan-dataset split``: reproducible train / val / test split (docs/trainer-design.md, section 3).

Unit of assignment is a *group* (all images of one group always land in the same subset):
    group_by=None           every image is its own group
    group_by="group"        the ``group`` field of the annotation
    group_by="regex:<re>"   first capture group (or whole match) of the regex on the image path
    merge_near_duplicates   images whose perceptual hashes are within N bits are merged into one group

Methods:
    stratified (default)    iterative stratification (Sechidis et al., 2011) over the per-group label
                            counts, so every class keeps the requested ratio as closely as possible.
                            Reproducible for a fixed dataset + seed. To keep earlier assignments when
                            images are added, pass ``base=<previous split>``.
    hash                    subset = f(sha256(seed, group)): no stratification, but an image never moves
                            when other images are added or removed.

Test lock: with ``base`` or ``reuse_test`` the test list may not change unless ``allow_test_change``;
overwriting an existing split whose test list would change needs the same flag. The SHA256 of every list
is stored in ``split.json`` and any change is recorded in ``report.json``.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from aitawan_dataset.format import Annotation, DatasetInfo, Project, read_json, write_json
from aitawan_dataset.imaging import ImageReadError, dhash, near_duplicate_pairs
from aitawan_dataset.stats import compute_stats
from aitawan_dataset.validate import load_valid_annotations

SUBSETS = ("train", "val", "test")
SPLIT_FORMAT = "aitawan-split/1"
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
BACKGROUND = "__background__"
NO_CLASS = "__no_classification__"


class SplitError(Exception):
    pass


@dataclass
class SplitConfig:
    name: str
    ratios: tuple[float, ...] = (0.7, 0.2, 0.1)
    seed: int = 42
    method: str = "stratified"          # "stratified" | "hash"
    stratify_by: str = "auto"           # "auto" | "objects" | "image_classes" | "none"
    group_by: str | None = None         # None | "group" | "regex:<pattern>"
    merge_near_duplicates: int | None = None
    min_per_class: int = 1
    base: Path | None = None
    reuse_test: Path | None = None
    allow_test_change: bool = False
    force: bool = False


@dataclass
class SplitResult:
    split_dir: Path
    assignment: dict[str, str]                      # item (labels/<rel>.json) -> subset
    counts: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    split_json: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def normalize_ratios(ratios: tuple[float, ...] | list[float]) -> tuple[float, float, float]:
    r = list(ratios)
    if len(r) == 2:
        r.append(0.0)
    if len(r) != 3:
        raise SplitError("ratios need 2 or 3 numbers: train val [test]")
    if any(x < 0 for x in r) or sum(r) <= 0:
        raise SplitError("ratios must be >= 0 and not all zero")
    if r[0] <= 0:
        raise SplitError("train ratio must be > 0")
    total = sum(r)
    return (r[0] / total, r[1] / total, r[2] / total)


def list_sha256(items: list[str]) -> str:
    return hashlib.sha256("".join(i + "\n" for i in sorted(items)).encode("utf-8")).hexdigest()


def read_split(split_dir: Path) -> tuple[dict, dict[str, list[str]]]:
    split_dir = Path(split_dir)
    meta_path = split_dir / "split.json"
    if not meta_path.is_file():
        raise SplitError(f"{split_dir} is not a split folder (split.json missing)")
    meta = read_json(meta_path)
    lists: dict[str, list[str]] = {}
    for s in SUBSETS:
        p = split_dir / f"{s}.txt"
        lists[s] = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] \
            if p.is_file() else []
    return meta, lists


def _item_key(ann: Annotation) -> str:
    return "labels/" + Project.label_rel_for_image(ann.image)


class _UnionFind:
    def __init__(self, keys: list[str]):
        self.parent = {k: k for k in keys}

    def find(self, k: str) -> str:
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra


def build_groups(project: Project, anns: dict[str, Annotation], group_by: str | None,
                 merge_near_duplicates: int | None, warnings: list[str]) -> dict[str, str]:
    """item -> group id."""
    items = {_item_key(a): a for a in anns.values()}
    group_of: dict[str, str] = {}
    missing = 0
    pattern = None
    if group_by and group_by.startswith("regex:"):
        try:
            pattern = re.compile(group_by[len("regex:"):])
        except re.error as exc:
            raise SplitError(f"bad --group-by regex: {exc}") from None
    elif group_by not in (None, "none", "group"):
        raise SplitError("--group-by must be 'none', 'group' or 'regex:<pattern>'")

    for key, ann in items.items():
        g = None
        if group_by == "group":
            g = ann.group
        elif pattern is not None:
            m = pattern.search(ann.image)
            if m:
                g = m.group(1) if m.groups() else m.group(0)
        if g is None:
            if group_by not in (None, "none"):
                missing += 1
            g = "item:" + key
        else:
            g = "group:" + g
        group_of[key] = g
    if missing:
        warnings.append(f"{missing} image(s) had no group ({group_by}); each is treated as its own group")

    if merge_near_duplicates is not None and merge_near_duplicates >= 0:
        keys = sorted(items)
        hashes, hashed = [], []
        for k in keys:
            try:
                hashes.append(dhash(project.image_path(items[k].image)))
                hashed.append(k)
            except ImageReadError:
                continue
        uf = _UnionFind(sorted(set(group_of.values())))
        merged = 0
        for i, j, _ in near_duplicate_pairs(hashes, merge_near_duplicates):
            a, b = group_of[hashed[i]], group_of[hashed[j]]
            if uf.find(a) != uf.find(b):
                uf.union(a, b)
                merged += 1
        if merged:
            warnings.append(f"{merged} group merge(s) because of near-duplicate images "
                            f"(distance <= {merge_near_duplicates})")
        group_of = {k: uf.find(g) for k, g in group_of.items()}
    return group_of


def label_vector(ann: Annotation, mode: str) -> dict[str, int]:
    if mode == "objects":
        if not ann.objects:
            return {BACKGROUND: 1}
        counts: dict[str, int] = defaultdict(int)
        for o in ann.objects:
            counts[o.cls] += 1
        return dict(counts)
    if mode == "image_classes":
        return {c: 1 for c in ann.classification} or {NO_CLASS: 1}
    return {}


def resolve_stratify(info: DatasetInfo, stratify_by: str) -> str:
    if stratify_by == "auto":
        if "detect" in info.tasks or "segment" in info.tasks:
            return "objects"
        return "image_classes"
    if stratify_by not in ("objects", "image_classes", "none"):
        raise SplitError("--stratify must be auto, objects, image_classes or none")
    return stratify_by


# ---------------------------------------------------------------------------
# assignment algorithms
# ---------------------------------------------------------------------------


def _hash_unit(seed: int, group: str) -> float:
    h = hashlib.sha256(f"{seed}\x00{group}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def assign_hash(groups: list[str], ratios: tuple[float, float, float], seed: int,
                allowed: list[bool]) -> dict[str, int]:
    r = np.array([ratios[s] if allowed[s] else 0.0 for s in range(3)])
    if r.sum() <= 0:
        raise SplitError("no subset is open for new images")
    cum = np.cumsum(r / r.sum())
    return {g: int(min(np.searchsorted(cum, _hash_unit(seed, g), side="right"), 2)) for g in groups}


def assign_stratified(groups: list[str], counts: np.ndarray, sizes: np.ndarray,
                      desired_label: np.ndarray, desired_size: np.ndarray, allowed: list[bool],
                      rng: np.random.Generator) -> dict[str, int]:
    """Iterative stratification. counts: G x L label counts, sizes: G images per group.
    desired_*: remaining wish per subset (already reduced by fixed assignments)."""
    G = len(groups)
    out: dict[str, int] = {}
    if G == 0:
        return out
    open_idx = [s for s in range(3) if allowed[s]]
    if not open_idx:
        raise SplitError("no subset is open for new images")
    order = rng.permutation(G)
    rank = np.empty(G, dtype=np.int64)
    rank[order] = np.arange(G)
    unassigned = np.ones(G, dtype=bool)
    tiebreak = rng.random(3)

    def choose(label: int | None, g: int) -> int:
        best = None
        for s in open_idx:
            key = (desired_label[s, label] if label is not None else 0.0, desired_size[s], tiebreak[s])
            if best is None or key > best[0]:
                best = (key, s)
        return best[1]

    def place(g: int, s: int) -> None:
        out[groups[g]] = s
        unassigned[g] = False
        desired_label[s] -= counts[g]
        desired_size[s] -= sizes[g]

    L = counts.shape[1]
    while unassigned.any():
        remaining = counts[unassigned].sum(axis=0) if L else np.zeros(0)
        candidates = np.nonzero(remaining > 0)[0] if L else np.zeros(0, dtype=np.int64)
        if candidates.size == 0:
            for g in sorted(np.nonzero(unassigned)[0], key=lambda i: rank[i]):
                place(g, choose(None, g))
            break
        label = int(candidates[np.argmin(remaining[candidates])])
        members = [g for g in np.nonzero(unassigned & (counts[:, label] > 0))[0]]
        for g in sorted(members, key=lambda i: rank[i]):
            place(g, choose(label, g))
    return out


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------


def make_split(project: Project, cfg: SplitConfig) -> SplitResult:
    if not NAME_RE.match(cfg.name):
        raise SplitError("split name may only contain letters, digits, '_', '-', '.'")
    if cfg.method not in ("stratified", "hash"):
        raise SplitError("--method must be 'stratified' or 'hash'")
    if cfg.base is not None and cfg.reuse_test is not None:
        raise SplitError("use either --base or --reuse-test, not both")
    ratios = normalize_ratios(cfg.ratios)
    split_dir = project.splits_dir / cfg.name
    if split_dir.exists() and not cfg.force:
        raise SplitError(f"split '{cfg.name}' already exists (use a new name, or --force to overwrite)")

    info, anns, vreport = load_valid_annotations(project)
    warnings: list[str] = []
    unlabeled = sum(1 for i in vreport.issues if i.code == "IMAGE_WITHOUT_LABEL")
    if unlabeled:
        warnings.append(f"{unlabeled} image(s) without a label file are not in the split "
                        "('aitawan-dataset add-negatives' marks them as background)")
    if not anns:
        raise SplitError("no labelled images to split")

    items = sorted(_item_key(a) for a in anns.values())
    ann_of = {_item_key(a): a for a in anns.values()}
    group_of = build_groups(project, anns, cfg.group_by, cfg.merge_near_duplicates, warnings)
    members: dict[str, list[str]] = defaultdict(list)
    for k in items:
        members[group_of[k]].append(k)
    groups = sorted(members)

    # --- fixed assignments from an earlier split ----------------------------------
    fixed_item: dict[str, int] = {}
    ref_dir = cfg.base or cfg.reuse_test
    ref_lists: dict[str, list[str]] = {}
    if ref_dir is not None:
        _, ref_lists = read_split(Path(ref_dir))
        wanted = SUBSETS if cfg.base is not None else ("test",)
        for s_idx, s in enumerate(SUBSETS):
            if s in wanted:
                for k in ref_lists[s]:
                    fixed_item[k] = s_idx
        gone = sorted(k for k in fixed_item if k not in ann_of)
        gone_test = [k for k in gone if fixed_item[k] == 2]
        if gone_test and not cfg.allow_test_change:
            raise SplitError(f"{len(gone_test)} test image(s) of {ref_dir} no longer exist or are invalid "
                             f"(e.g. {gone_test[0]}); the test set would change - pass --allow-test-change")
        if gone:
            warnings.append(f"{len(gone)} image(s) of {ref_dir} no longer exist and were dropped")
    test_locked = ref_dir is not None and not cfg.allow_test_change

    fixed_group: dict[str, int] = {}
    for g in groups:
        subsets = {fixed_item[k] for k in members[g] if k in fixed_item}
        if len(subsets) > 1:
            names = sorted(SUBSETS[s] for s in subsets)
            raise SplitError(f"group '{g}' is spread over {names} in {ref_dir}; with the current --group-by "
                             "the earlier assignment cannot be kept")
        if subsets:
            fixed_group[g] = subsets.pop()

    free = [g for g in groups if g not in fixed_group]
    allowed = [ratios[0] > 0, ratios[1] > 0, ratios[2] > 0]
    if test_locked:
        allowed[2] = False
        if cfg.reuse_test is not None:
            warnings.append("test set reused unchanged; the remaining images were split into train/val")

    mode = resolve_stratify(info, cfg.stratify_by)
    labels: list[str] = []
    if cfg.method == "stratified" and mode != "none":
        seen: dict[str, None] = {}
        for k in items:
            for lab in label_vector(ann_of[k], mode):
                seen.setdefault(lab, None)
        labels = list(seen)
    lab_idx = {lab: i for i, lab in enumerate(labels)}
    counts = np.zeros((len(groups), len(labels)), dtype=np.float64)
    sizes = np.zeros(len(groups), dtype=np.float64)
    g_idx = {g: i for i, g in enumerate(groups)}
    for g in groups:
        for k in members[g]:
            sizes[g_idx[g]] += 1
            for lab, n in label_vector(ann_of[k], mode).items():
                if lab in lab_idx:
                    counts[g_idx[g], lab_idx[lab]] += n

    r = np.array(ratios)
    desired_label = r[:, None] * counts.sum(axis=0)[None, :]
    desired_size = r * sizes.sum()
    for g, s in fixed_group.items():
        desired_label[s] -= counts[g_idx[g]]
        desired_size[s] -= sizes[g_idx[g]]

    if not any(allowed) and free:
        raise SplitError("no subset can take the new images")
    if cfg.method == "hash":
        assigned = assign_hash(free, ratios, cfg.seed, allowed)
    else:
        free_idx = [g_idx[g] for g in free]
        assigned = assign_stratified(free, counts[free_idx], sizes[free_idx], desired_label, desired_size,
                                     allowed, np.random.default_rng(cfg.seed))
    group_subset = {**fixed_group, **assigned}

    lists: dict[str, list[str]] = {s: [] for s in SUBSETS}
    for g in groups:
        lists[SUBSETS[group_subset[g]]].extend(members[g])
    for s in SUBSETS:
        lists[s].sort()

    # --- test lock -------------------------------------------------------------------
    new_test_sha = list_sha256(lists["test"])
    previous_test_sha = None
    if ref_dir is not None:
        previous_test_sha = list_sha256(ref_lists["test"])
    elif split_dir.exists():
        try:
            _, old_lists = read_split(split_dir)
            previous_test_sha = list_sha256(old_lists["test"])
        except SplitError:
            previous_test_sha = None
    test_changed = previous_test_sha is not None and previous_test_sha != new_test_sha
    if test_changed and not cfg.allow_test_change:
        raise SplitError("the test set would change (images grouped with test images, or overwriting a split "
                         "with a different test set) - pass --allow-test-change if this is intended")

    # --- checks & report ----------------------------------------------------------------
    subset_anns = {s: [ann_of[k] for k in lists[s]] for s in SUBSETS}
    subset_stats = {s: compute_stats(info, subset_anns[s]) for s in SUBSETS}
    real_labels = [lab for lab in labels if lab not in (BACKGROUND, NO_CLASS)]
    for s in SUBSETS:
        if s == "train" or not lists[s]:
            continue
        for lab in real_labels:
            n = sum(1 for a in subset_anns[s] if lab in label_vector(a, mode))
            if n < cfg.min_per_class:
                warnings.append(f"'{s}' has only {n} image(s) with class '{lab}' (minimum {cfg.min_per_class})")
    for lab in real_labels:
        if not any(lab in label_vector(a, mode) for a in subset_anns["train"]):
            warnings.append(f"'train' has no image with class '{lab}'")

    total = len(items)
    actual = {s: round(len(lists[s]) / total, 4) for s in SUBSETS}
    split_json = {
        "format": SPLIT_FORMAT,
        "name": cfg.name,
        "dataset": info.name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "ratios": {s: round(x, 4) for s, x in zip(SUBSETS, ratios, strict=True)},
        "actual_ratios": actual,
        "seed": cfg.seed,
        "method": cfg.method,
        "stratify_by": mode if cfg.method == "stratified" else "none",
        "group_by": cfg.group_by or "none",
        "merge_near_duplicates": cfg.merge_near_duplicates,
        "min_per_class": cfg.min_per_class,
        "base": str(cfg.base) if cfg.base else None,
        "reuse_test": str(cfg.reuse_test) if cfg.reuse_test else None,
        "counts": {s: {"images": len(lists[s]),
                       "groups": sum(1 for g in groups if SUBSETS[group_subset[g]] == s)} for s in SUBSETS},
        "sha256": {s: list_sha256(lists[s]) for s in SUBSETS},
        "test_locked": test_locked,
        "test_changed": test_changed,
        "previous_test_sha256": previous_test_sha,
    }
    report = {"split": cfg.name, "warnings": warnings, "subsets": subset_stats}

    split_dir.mkdir(parents=True, exist_ok=True)
    for s in SUBSETS:
        path = split_dir / f"{s}.txt"
        if lists[s] or ratios[SUBSETS.index(s)] > 0:
            path.write_text("".join(k + "\n" for k in lists[s]), encoding="utf-8", newline="\n")
        elif path.exists():
            path.unlink()
    write_json(split_dir / "split.json", split_json)
    write_json(split_dir / "report.json", report)

    assignment = {k: s for s in SUBSETS for k in lists[s]}
    return SplitResult(split_dir, assignment, {s: len(lists[s]) for s in SUBSETS}, warnings, split_json)


def format_split(result: SplitResult) -> str:
    sj = result.split_json
    lines = [f"Split '{sj['name']}' -> {result.split_dir}",
             f"method={sj['method']} stratify={sj['stratify_by']} group_by={sj['group_by']} seed={sj['seed']}"]
    for s in SUBSETS:
        c = sj["counts"][s]
        lines.append(f"  {s:<6} {c['images']:>7} images  {c['groups']:>7} groups  "
                     f"(asked {sj['ratios'][s]:.2f}, got {sj['actual_ratios'][s]:.2f})")
    if sj["test_locked"]:
        lines.append("  test set locked (unchanged from the reference split)")
    if sj["test_changed"]:
        lines.append("  NOTE: test set changed (--allow-test-change)")
    for w in result.warnings:
        lines.append(f"  [WARNING] {w}")
    return "\n".join(lines)
