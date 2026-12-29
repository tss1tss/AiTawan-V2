"""``aitawan-train`` command line (also ``python -m aitawan_trainer``).

    aitawan-train selftest [--backend torch|numpy] [--device auto|cuda|cpu] [--keep DIR]
    aitawan-train selftest --task detect [--arch yolov4-tiny|...|all] [--epochs 40]
    aitawan-train run PROJECT --split split_v1 [--arch tinycnn] [--preset fast|balanced|accurate] [...]
    aitawan-train resume RUN_DIR            aitawan-train train-more RUN_DIR --epochs N
    aitawan-train stop|pause|continue|save-now RUN_DIR      (from a second terminal)
    aitawan-train runs PROJECT
    aitawan-train start RUN_DIR                         (a run folder created by the GUI)
    aitawan-train probe PROJECT --config cfg.json       (VRAM check, prints JSON)
    aitawan-train predict RUN_DIR|EXPORT_DIR --input FILES/FOLDERS [--out result.json]
    aitawan-train serve RUN_DIR|EXPORT_DIR|model.json [--device cpu]   (JSON lines on stdin/stdout)
    aitawan-train aimodel EXPORT_DIR [--out model.aimodel] [--title NAME] [--formats onnx,torchscript]
    aitawan-train export RUN_DIR [--current]           (test model in runs/<id>/exports)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aitawan_trainer import __version__


def _execute(run, cfg, mode: str, new_epochs: int | None = None) -> int:
    import os  # noqa: PLC0415

    from aitawan_trainer.data_items import DataError  # noqa: PLC0415
    from aitawan_trainer.engine.control import FileControl  # noqa: PLC0415
    from aitawan_trainer.engine.loop import ResumeRefused, TrainingFailed  # noqa: PLC0415
    from aitawan_trainer.runtime_guards import GpuBusy, GpuLock, KeepAwake  # noqa: PLC0415
    from aitawan_trainer.session import ConsolePrinter, build_torch_loop  # noqa: PLC0415

    before = run.read_status().get("state", "created")
    try:
        with GpuLock(run_id=run.run_id), KeepAwake():
            # after the lock: a second start of the same run fails on the lock without touching its status
            run.write_status(state="preparing", phase="เริ่ม process ของ trainer", pid=os.getpid(), message=None)
            loop = build_torch_loop(run, cfg, FileControl(run.control_json), listeners=[ConsolePrinter()])
            try:
                state = loop.start(mode, new_epochs=new_epochs)
            finally:
                loop.events.close()
    except GpuBusy as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        if before == "created":             # a new run that never started: show why
            run.write_status(state="failed", message=str(exc))
        return 1
    except (ResumeRefused, TrainingFailed, DataError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        if run.read_status().get("state") not in ("failed",):
            keep = before if before not in ("preparing", "running", "paused", "evaluating_test") else "stopped"
            run.write_status(state="failed" if mode == "new" else keep, message=str(exc))
        return 1
    except Exception as exc:
        import traceback  # noqa: PLC0415

        run.logs.mkdir(parents=True, exist_ok=True)
        (run.logs / "trainer-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        run.write_status(state="failed", message=f"{type(exc).__name__}: {exc} (logs/trainer-error.txt)")
        raise
    print(f"run {run.run_id}: {state}  ({run.root})")
    return 0 if state in ("completed", "stopped") else 1


def cmd_run(args) -> int:
    from aitawan_trainer.projects import fingerprint, open_project, split_classes  # noqa: PLC0415
    from aitawan_trainer.protocol.config import ARCHS, TrainConfig, dinov2_model, preset  # noqa: PLC0415
    from aitawan_trainer.protocol.run import create_run  # noqa: PLC0415

    project = open_project(args.project)
    if args.config:
        cfg = TrainConfig.model_validate(json.loads(Path(args.config).read_text(encoding="utf-8")))
    else:
        extra = {}
        if ARCHS.get(args.arch, {}).get("pretrained"):
            extra["model"] = dinov2_model(args.arch, args.mode or "linear", args.k)
        elif args.mode or args.k:
            raise SystemExit(f"[ERROR] --mode / --k are for DINOv2 models only, not {args.arch}")
        cfg = preset(args.task, args.arch, args.preset, args.split, **extra)
        data = cfg.to_json_dict()
        if args.epochs:
            data["schedule"]["epochs"] = args.epochs
        if args.batch:
            data["batch"]["size"] = args.batch
        if args.lr:
            data["optim"]["lr"] = args.lr
        if args.workers is not None:
            data["data"]["workers"] = args.workers
        data["device"] = args.device
        data["precision"] = args.precision or ("fp16" if args.device == "cuda" else "fp32")
        cfg = TrainConfig.model_validate(data)
    fp, shas = fingerprint(project, cfg.split)
    run = create_run(project.root, cfg, dataset_fingerprint=fp, split_sha256=shas,
                     classes=split_classes(project, cfg.split), trainer_version=__version__)
    print(f"run {run.run_id} created")
    return _execute(run, cfg, "new")


def _run_dir(path: str):
    from aitawan_trainer.protocol.run import RunDir  # noqa: PLC0415

    rd = RunDir(Path(path).resolve())
    if not rd.run_json.is_file():
        raise SystemExit(f"[ERROR] {path} is not a run folder (run.json missing)")
    return rd


def cmd_resume(args) -> int:
    run = _run_dir(args.run)
    cfg = run.load_config()
    if args.device:
        cfg = cfg.model_copy(update={"device": args.device})
    return _execute(run, cfg, "resume")


def cmd_train_more(args) -> int:
    run = _run_dir(args.run)
    data = run.load_config().to_json_dict()
    data["schedule"]["epochs"] = args.epochs
    from aitawan_trainer.protocol.config import TrainConfig  # noqa: PLC0415

    return _execute(run, TrainConfig.model_validate(data), "train_more", new_epochs=args.epochs)


def cmd_control(args) -> int:
    from aitawan_trainer.engine.control import send_file_command  # noqa: PLC0415

    run = _run_dir(args.run)
    command = {"continue": "resume", "save-now": "save_now"}.get(args.command, args.command)
    send_file_command(run.control_json, command)
    print(f"sent '{command}' to {run.run_id} (applied after the current training step)")
    return 0


def cmd_start(args) -> int:
    run = _run_dir(args.run)
    return _execute(run, run.load_config(), "new")


def cmd_probe(args) -> int:
    from aitawan_trainer.projects import open_project, split_classes  # noqa: PLC0415
    from aitawan_trainer.protocol.config import TrainConfig  # noqa: PLC0415
    from aitawan_trainer.torch_backend.probe import probe  # noqa: PLC0415

    cfg = TrainConfig.model_validate(json.loads(Path(args.config).read_text(encoding="utf-8")))
    try:
        n = len(split_classes(open_project(args.project), cfg.split))
    except Exception:  # noqa: BLE001 - the probe only needs a class count
        n = 2
    result = probe(cfg, max(2, n))
    text = json.dumps(result, ensure_ascii=False)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


def cmd_predict(args) -> int:
    from aitawan_trainer.torch_backend.predict import predict  # noqa: PLC0415

    result = predict(Path(args.run), args.input, device=args.device, weights=args.weights)
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{result['count']} image(s) -> {args.out}")
    else:
        for r in result["results"]:
            print(f"{r['pred']:<16} {r['conf']:.3f}  {r['path']}")
    return 0


def cmd_serve(args) -> int:
    from aitawan_trainer.torch_backend.predict import serve  # noqa: PLC0415

    try:
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    return serve(args.target, device=args.device)


def cmd_export(args) -> int:
    run = _run_dir(args.run)
    if args.current:
        from aitawan_trainer.engine.control import send_file_command  # noqa: PLC0415

        send_file_command(run.control_json, "export")
        print(f"asked {run.run_id} to export its current weights (runs/<id>/exports, after the current step)")
        return 0
    from aitawan_trainer.model_export import export_best  # noqa: PLC0415

    print(f"exported -> {export_best(run)}")
    return 0


def cmd_aimodel(args) -> int:
    from aitawan_trainer.torch_backend.aimodel_export import AimodelExportError, build_aimodel  # noqa: PLC0415

    formats = tuple(f.strip() for f in args.formats.split(",") if f.strip())
    try:
        result = build_aimodel(args.target, args.out, title=args.title, formats=formats)
    except (AimodelExportError, FileNotFoundError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)
        return 1
    print(json.dumps({"ok": True, **result}, ensure_ascii=False), flush=True)
    return 0


def cmd_runs(args) -> int:
    from aitawan_trainer.projects import open_project  # noqa: PLC0415
    from aitawan_trainer.protocol.run import list_runs  # noqa: PLC0415

    runs = list_runs(open_project(args.project).root)
    for r in runs:
        best = f"{r['best']['metric']}={r['best']['value']:.4f}" if r.get("best") else "-"
        print(f"{r['run_id']:<42} {r['state']:<12} {r['split']:<12} {best}")
    if not runs:
        print("(no runs)")
    return 0


def cmd_selftest(args) -> int:
    from aitawan_trainer.selftest import run_selftest  # noqa: PLC0415

    epochs = args.epochs if args.epochs is not None else (40 if args.task == "detect" else 6)
    return run_selftest(args.backend, args.device, Path(args.keep) if args.keep else None, epochs,
                        args.workers, args.task, args.arch)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aitawan-train", description="AiTawan Trainer (offline, CUDA)")
    p.add_argument("--version", action="version", version=f"aitawan-train {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("selftest", help="check that training / checkpoint / resume work on this PC")
    s.add_argument("--backend", choices=("torch", "numpy"), default="torch")
    s.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    s.add_argument("--keep", help="keep the synthetic project and run in this (empty) folder")
    s.add_argument("--epochs", type=int, default=None, help="default 6 (classify) / 40 (detect)")
    s.add_argument("--workers", type=int, default=2, help="DataLoader worker processes")
    s.add_argument("--task", choices=("classify", "detect"), default="classify")
    s.add_argument("--arch", default="yolov4-tiny", help="detection model, or 'all' to try every detection model")
    s.set_defaults(func=cmd_selftest)

    s = sub.add_parser("run", help="start a new training run")
    s.add_argument("project")
    s.add_argument("--split", required=True)
    s.add_argument("--task", default="classify")
    s.add_argument("--arch", default="tinycnn")
    s.add_argument("--mode", choices=("linear", "finetune_last_k", "full"),
                   help="DINOv2 only: linear (default) = train the head only")
    s.add_argument("--k", type=int, help="DINOv2 finetune_last_k: number of last blocks that learn")
    s.add_argument("--preset", choices=("fast", "balanced", "accurate"), default="balanced")
    s.add_argument("--epochs", type=int)
    s.add_argument("--batch", type=int)
    s.add_argument("--lr", type=float)
    s.add_argument("--workers", type=int)
    s.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    s.add_argument("--precision", choices=("fp16", "bf16", "fp32"))
    s.add_argument("--config", help="full TrainConfig JSON (overrides the options above)")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("resume", help="continue a stopped / interrupted run")
    s.add_argument("run")
    s.add_argument("--device", choices=("cuda", "cpu"))
    s.set_defaults(func=cmd_resume)

    s = sub.add_parser("train-more", help="add epochs to a completed run")
    s.add_argument("run")
    s.add_argument("--epochs", type=int, required=True, help="new total number of epochs")
    s.set_defaults(func=cmd_train_more)

    for name in ("stop", "pause", "continue", "save-now"):
        s = sub.add_parser(name, help=f"send '{name}' to a running training")
        s.add_argument("run")
        s.set_defaults(func=cmd_control, command=name)

    s = sub.add_parser("start", help="start a run folder that was prepared (e.g. by the GUI)")
    s.add_argument("run")
    s.set_defaults(func=cmd_start)

    s = sub.add_parser("probe", help="measure the GPU memory a config needs (prints JSON)")
    s.add_argument("project")
    s.add_argument("--config", required=True)
    s.add_argument("--json", help="also write the result to this file")
    s.set_defaults(func=cmd_probe)

    s = sub.add_parser("predict", help="classify images with a trained run (best.pt) or an export folder")
    s.add_argument("run", help="run folder or runs/<id>/exports/<name> folder")
    s.add_argument("--input", nargs="+", required=True, help="image files and/or folders")
    s.add_argument("--out", help="write results as JSON")
    s.add_argument("--device", choices=("cuda", "cpu"))
    s.add_argument("--weights", choices=("best",), default="best")
    s.set_defaults(func=cmd_predict)
    s = sub.add_parser("serve", help="keep a model loaded and answer JSON-line requests on stdin (GUI Predict)")
    s.add_argument("target", help="run folder, export folder or model.json")
    s.add_argument("--device", choices=("cuda", "cpu"))
    s.set_defaults(func=cmd_serve)
    s = sub.add_parser("export", help="save a test model into runs/<id>/exports (best.pt copy, or --current)")
    s.add_argument("run")
    s.add_argument("--current", action="store_true",
                   help="ask the running training to export its current weights at the next step")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("aimodel", help="build an encrypted .aimodel for AiTawan Platform (ONNX + TorchScript)")
    s.add_argument("target", help="export folder (model.pt + model.json), its model.json, or a run folder")
    s.add_argument("--out", help="output file (default: <folder>/<title>.aimodel)")
    s.add_argument("--title", help="model name shown in AiTawan Platform")
    s.add_argument("--formats", default="onnx,torchscript", help="onnx,torchscript (default both)")
    s.set_defaults(func=cmd_aimodel)

    s = sub.add_parser("runs", help="list runs of a project")
    s.add_argument("project")
    s.set_defaults(func=cmd_runs)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
