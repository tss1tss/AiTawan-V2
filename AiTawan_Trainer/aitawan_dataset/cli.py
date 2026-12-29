"""Command line: ``aitawan-dataset <command> ...`` (also ``python -m aitawan_dataset``).

    init           create an empty project
    import         yolo-txt | coco | labelme | folders  ->  project
    validate       check the dataset (exit code 1 when there are errors)
    stats          class / size statistics
    add-negatives  write empty labels for images that really contain no objects
    split          reproducible train / val / test split
    export         yolo-txt | coco
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from datetime import date
from pathlib import Path

from aitawan_dataset import __version__
from aitawan_dataset.format import TASKS, Annotation, DatasetInfo, FormatError, Project
from aitawan_dataset.imaging import ImageReadError, read_image_info


def _names(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [n.strip() for n in value.split(",") if n.strip()]


def cmd_init(args) -> int:
    project = Project(args.project)
    if project.exists() and not args.force:
        print(f"[ERROR] {project.info_path} already exists", file=sys.stderr)
        return 1
    tasks = args.task or ["detect"]
    seg = {"type": args.segmentation} if "segment" in tasks else None
    try:
        info = DatasetInfo(name=args.name or project.root.name, tasks=tasks, classes=_names(args.classes) or [],
                           image_classes=_names(args.image_classes) or [], segmentation=seg,
                           created=date.today().isoformat())
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    project.create(info)
    print(f"Created project {project.root}")
    return 0


def cmd_import(args) -> int:
    from aitawan_dataset import importers

    project = Project.locate(args.project)
    common = {"overwrite": args.overwrite, "prefix": args.prefix or "", "dataset_name": args.name}
    try:
        if args.format == "yolo-txt":
            result = importers.import_yolo_txt(project, Path(args.source), names=_names(args.names), **common)
        elif args.format == "coco":
            images = Path(args.images) if args.images else None
            result = importers.import_coco(project, Path(args.source), images_dir=images, **common)
        elif args.format == "labelme":
            result = importers.import_labelme(project, Path(args.source), **common)
        else:
            result = importers.import_folders(project, Path(args.source), **common)
    except (importers.ImportError_, FormatError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    print(result.summary())
    print("Next: aitawan-dataset validate", project.root)
    return 0


def cmd_validate(args) -> int:
    from aitawan_dataset.validate import format_report, validate_project

    project = Project.locate(args.project)
    report = validate_project(project, check_duplicates=not args.no_duplicates,
                              near_duplicate_distance=args.near_distance, deep=args.deep)
    info = None
    try:
        info = project.load_info()
    except FormatError:
        pass
    print(format_report(report, info, max_per_code=args.max_lines))
    if args.json:
        Path(args.json).write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Full report: {args.json}")
    if not report.ok:
        return 1
    if args.strict and report.warnings:
        return 1
    return 0


def cmd_stats(args) -> int:
    from aitawan_dataset.stats import format_stats
    from aitawan_dataset.validate import validate_project

    project = Project.locate(args.project)
    report = validate_project(project, check_duplicates=False)
    if report.stats is None:
        print(f"[ERROR] {report.errors[0].message}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report.stats, ensure_ascii=False, indent=2))
    else:
        print(format_stats(report.stats, project.load_info()))
        if report.errors:
            print(f"\n(statistics exclude {len(report.errors)} problem(s) - run 'validate')")
    return 0


def cmd_add_negatives(args) -> int:
    project = Project.locate(args.project)
    try:
        info = project.load_info()
    except FormatError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    if "detect" not in info.tasks and "segment" not in info.tasks:
        print("[ERROR] add-negatives is for detect/segment datasets (classification images need a class)",
              file=sys.stderr)
        return 1
    todo = [r for r in project.iter_images() if not project.label_path(r).is_file()
            and (not args.pattern or fnmatch.fnmatch(r, args.pattern))]
    if not todo:
        print("No unlabelled images" + (f" matching '{args.pattern}'" if args.pattern else "") + ".")
        return 0
    for rel in todo:
        if args.dry_run:
            print(f"would mark as background: images/{rel}")
            continue
        try:
            ii = read_image_info(project.image_path(rel))
        except ImageReadError as exc:
            print(f"[SKIP] images/{rel}: {exc}")
            continue
        project.save_annotation(Annotation(image=rel, width=ii.width, height=ii.height))
    verb = "Would mark" if args.dry_run else "Marked"
    print(f"{verb} {len(todo)} image(s) as background (no objects).")
    return 0


def cmd_split(args) -> int:
    from aitawan_dataset.split import SplitConfig, SplitError, format_split, make_split

    project = Project.locate(args.project)

    def ref(p: str | None) -> Path | None:
        if not p:
            return None
        cand = Path(p)
        if not cand.is_absolute() and not cand.exists():
            cand = project.root / p
        return cand

    cfg = SplitConfig(
        name=args.name, ratios=tuple(args.ratios), seed=args.seed, method=args.method,
        stratify_by=args.stratify, group_by=args.group_by, merge_near_duplicates=args.merge_near_duplicates,
        min_per_class=args.min_per_class, base=ref(args.base), reuse_test=ref(args.reuse_test),
        allow_test_change=args.allow_test_change, force=args.force,
    )
    try:
        result = make_split(project, cfg)
    except (SplitError, ValueError, FormatError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    print(format_split(result))
    return 0


def cmd_export(args) -> int:
    from aitawan_dataset.exporters import export_coco, export_yolo_txt

    project = Project.locate(args.project)
    split_dir = None
    if args.split:
        split_dir = Path(args.split)
        if not split_dir.is_absolute() and not split_dir.exists():
            split_dir = project.splits_dir / args.split
    subsets = _names(args.subsets)
    try:
        if args.format == "yolo-txt":
            summary = export_yolo_txt(project, Path(args.out), task=args.task, split_dir=split_dir,
                                      subsets=subsets, copy_images=not args.no_images)
        else:
            summary = export_coco(project, Path(args.out), split_dir=split_dir, subsets=subsets)
    except (FormatError, FileNotFoundError, ValueError, KeyError) as exc:
        print(f"[ERROR] {exc} (run 'validate' first)", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aitawan-dataset", description="AiTawan dataset tools (aitawan-yolo-json/1)")
    p.add_argument("--version", action="version", version=f"aitawan-dataset {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="create an empty project")
    s.add_argument("project")
    s.add_argument("--name")
    s.add_argument("--task", action="append", choices=TASKS, help="repeat for several tasks (default detect)")
    s.add_argument("--classes", help="object classes, comma separated")
    s.add_argument("--image-classes", help="image-level classes for classification, comma separated")
    s.add_argument("--segmentation", choices=("polygon", "mask"), default="polygon")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("import", help="import yolo-txt / coco / labelme / folders into a project")
    s.add_argument("format", choices=("yolo-txt", "coco", "labelme", "folders"))
    s.add_argument("source", help="source folder (coco: the .json file)")
    s.add_argument("project")
    s.add_argument("--names", help="yolo-txt: class names in index order, comma separated")
    s.add_argument("--images", help="coco: images folder (default: next to the json)")
    s.add_argument("--prefix", help="put imported images under this sub-folder, e.g. batch2")
    s.add_argument("--name", help="dataset name for a new project")
    s.add_argument("--overwrite", action="store_true", help="replace existing images/labels with the same name")
    s.set_defaults(func=cmd_import)

    s = sub.add_parser("validate", help="check the dataset")
    s.add_argument("project")
    s.add_argument("--json", help="write the full report to this file")
    s.add_argument("--no-duplicates", action="store_true", help="skip duplicate / near-duplicate search")
    s.add_argument("--near-distance", type=int, default=4, help="max hash distance for near duplicates (-1 = off)")
    s.add_argument("--deep", action="store_true", help="fully decode every image (slow, finds truncated files)")
    s.add_argument("--strict", action="store_true", help="exit code 1 also for warnings")
    s.add_argument("--max-lines", type=int, default=20, help="issues printed per issue type")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("stats", help="dataset statistics")
    s.add_argument("project")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("add-negatives", help="write empty labels (background) for unlabelled images")
    s.add_argument("project")
    s.add_argument("--pattern", help="only images whose path matches, e.g. 'empty_belt/*'")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(func=cmd_add_negatives)

    s = sub.add_parser("split", help="train / val / test split")
    s.add_argument("project")
    s.add_argument("--name", required=True, help="split name, e.g. split_v1")
    s.add_argument("--ratios", type=float, nargs="+", default=[0.7, 0.2, 0.1], metavar="R",
                   help="train val [test], e.g. 0.7 0.2 0.1 or 0.8 0.2")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--method", choices=("stratified", "hash"), default="stratified")
    s.add_argument("--stratify", choices=("auto", "objects", "image_classes", "none"), default="auto")
    s.add_argument("--group-by", help="'group' (annotation field) or 'regex:<pattern>' on the image path")
    s.add_argument("--merge-near-duplicates", type=int, metavar="DIST",
                   help="put near-duplicate images (hash distance <= DIST, e.g. 4) in the same group")
    s.add_argument("--min-per-class", type=int, default=1, help="warn when val/test has fewer images of a class")
    s.add_argument("--base", help="keep all assignments of an earlier split; only new images are placed")
    s.add_argument("--reuse-test", help="keep the test set of an earlier split; re-split the rest")
    s.add_argument("--allow-test-change", action="store_true")
    s.add_argument("--force", action="store_true", help="overwrite an existing split with the same name")
    s.set_defaults(func=cmd_split)

    s = sub.add_parser("export", help="export to yolo-txt / coco")
    s.add_argument("format", choices=("yolo-txt", "coco"))
    s.add_argument("project")
    s.add_argument("out", help="output folder")
    s.add_argument("--split", help="split folder or name: export its subsets separately")
    s.add_argument("--subsets", help="e.g. train,val (default: all lists of the split)")
    s.add_argument("--task", choices=("detect", "segment"), default="detect", help="yolo-txt only")
    s.add_argument("--no-images", action="store_true", help="yolo-txt: write labels only")
    s.set_defaults(func=cmd_export)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
