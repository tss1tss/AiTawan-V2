"""``python -m aitawan_setup <command>``

    doctor          is this PC ready to train?            (exit 0 = ready, 1 = not ready)
    verify-runtime  check the runtime files against runtime-manifest.json
    post-install    run by the installer: full runtime verify + doctor, writes a report
    models          list / verify the offline model store
    build-model-pack  (team) stage a model pack folder from weights + license texts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aitawan_setup import __version__


def _print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:  # legacy Windows console code page
        sys.stdout.buffer.write((text + "\n").encode("utf-8", "replace"))


def cmd_doctor(args) -> int:
    from aitawan_setup.doctor import format_checks, run_doctor, to_json

    checks, info = run_doctor(args.runtime, args.models, deep=args.deep, gpu=not args.no_gpu)
    text = format_checks(checks, info)
    _print(text)
    if args.json:
        Path(args.json).write_text(to_json(checks, info), encoding="utf-8")
    return 0 if not any(c.status == "fail" for c in checks) else 1


def cmd_verify_runtime(args) -> int:
    from aitawan_setup.doctor import runtime_root
    from aitawan_setup.manifest import read_manifest, verify_manifest

    root = Path(args.runtime or runtime_root())
    manifest = read_manifest(root / "runtime-manifest.json")
    total = len(manifest["files"])

    def progress(i, n):
        if i % 500 == 0 or i == n:
            print(f"  {i}/{n}", flush=True)

    res = verify_manifest(root, manifest, deep=not args.quick, progress=progress if total > 500 else None)
    _print(f"{manifest.get('runtime_id')}: {res.summary()}")
    return 0 if res.ok else 2


def cmd_post_install(args) -> int:
    """Exit codes: 0 ready · 1 installed but PC not ready (driver/GPU) · 2 runtime damaged."""
    from aitawan_setup.doctor import format_checks, run_doctor, runtime_root, to_json
    from aitawan_setup.manifest import read_manifest, verify_manifest

    root = Path(args.runtime or runtime_root())
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(root / "runtime-manifest.json")
    res = verify_manifest(root, manifest, deep=True)
    lines = [f"Runtime verify ({manifest.get('runtime_id')}): {res.summary(limit=50)}", ""]
    if not res.ok:
        (report_dir / "install-report.txt").write_text("\n".join(lines), encoding="utf-8")
        _print(lines[0])
        return 2
    checks, info = run_doctor(root, args.models, deep=True, gpu=True)
    text = "\n".join(lines) + format_checks(checks, info)
    (report_dir / "install-report.txt").write_text(text, encoding="utf-8")
    (report_dir / "install-report.json").write_text(to_json(checks, info), encoding="utf-8")
    _print(text)
    return 0 if not any(c.status == "fail" for c in checks) else 1


def cmd_models(args) -> int:
    from aitawan_setup.models import load_catalog, verify_catalog

    cat = load_catalog(args.models)
    if args.action == "list":
        for e in sorted(cat.entries.values(), key=lambda e: e.id):
            _print(f"{e.id:<22} {e.task:<10} {e.size / 1e6:>9.1f} MB  {e.license:<12} pack={e.pack}")
        if not cat.entries:
            _print(f"(no models in {cat.root})")
        return 0
    problems = verify_catalog(cat, deep=True)
    for p in problems:
        _print(f"[FAIL] {p}")
    _print("OK" if not problems else f"{len(problems)} problem(s)")
    return 0 if not problems else 1


def cmd_build_model_pack(args) -> int:
    from aitawan_setup.models import build_pack_tree

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    fragment = build_pack_tree(spec, Path(args.source), Path(args.staging))
    _print(json.dumps(fragment, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aitawan_setup", description="AiTawan Trainer setup / support tools")
    p.add_argument("--version", action="version", version=f"aitawan_setup {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("doctor")
    s.add_argument("--runtime", type=Path)
    s.add_argument("--models", type=Path)
    s.add_argument("--deep", action="store_true", help="also SHA256 of every runtime/model file (slow)")
    s.add_argument("--no-gpu", action="store_true", help="skip driver / PyTorch / CUDA checks")
    s.add_argument("--json", help="also write the result as JSON")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("verify-runtime")
    s.add_argument("--runtime", type=Path)
    s.add_argument("--quick", action="store_true", help="size only, no SHA256")
    s.set_defaults(func=cmd_verify_runtime)

    s = sub.add_parser("post-install")
    s.add_argument("--runtime", type=Path)
    s.add_argument("--models", type=Path)
    s.add_argument("--report-dir", required=True)
    s.set_defaults(func=cmd_post_install)

    s = sub.add_parser("models")
    s.add_argument("action", choices=("list", "verify"))
    s.add_argument("--models", type=Path)
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("build-model-pack")
    s.add_argument("spec")
    s.add_argument("--source", required=True, help="folder with the downloaded weights and license texts")
    s.add_argument("--staging", required=True)
    s.set_defaults(func=cmd_build_model_pack)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
