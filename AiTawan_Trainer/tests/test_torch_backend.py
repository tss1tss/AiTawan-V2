"""PyTorch backend - runs only where torch is installed (skipped elsewhere).

On the training PC:  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
then  pytest tests/test_torch_backend.py -v
"""

from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")

from aitawan_trainer.engine.control import QueueControl  # noqa: E402
from aitawan_trainer.protocol.config import preset  # noqa: E402
from aitawan_trainer.protocol.fingerprint import dataset_fingerprint  # noqa: E402
from aitawan_trainer.protocol.run import create_run  # noqa: E402
from aitawan_trainer.session import build_torch_loop, torch_load  # noqa: E402
from aitawan_trainer.synthetic import make_synthetic_project  # noqa: E402
from aitawan_trainer.torch_backend.models import TinyCNN  # noqa: E402

CUDA = torch.cuda.is_available()


def _cfg(device, epochs=3, **over):
    base = dict(device=device, precision="fp16" if device == "cuda" else "fp32",
                schedule={"epochs": epochs, "warmup_epochs": 1 if epochs > 1 else 0},
                data={"workers": 0}, augment={"preset": "standard", "crop_scale": 0.7, "rotate": 10.0, "hue": 0.02},
                checkpoint={"every_minutes": 0}, early_stop={"patience": 0}, batch={"size": 16})
    base.update(over)
    return preset("classify", "tinycnn", "fast", "split_v1", **base)


def _new_run(tmp_path, name, cfg, per_class=20):
    project = make_synthetic_project(tmp_path / name, per_class=per_class, size=32, seed=1)
    fp, shas = dataset_fingerprint(project, "split_v1")
    return create_run(project.root, cfg, dataset_fingerprint=fp, split_sha256=shas,
                      classes=project.load_info().image_classes, run_id="r")


def test_tinycnn_shapes():
    out = TinyCNN(3)(torch.zeros(2, 3, 32, 32))
    assert out.shape == (2, 3)


def test_cpu_stop_resume_bit_exact(tmp_path):
    torch.use_deterministic_algorithms(True)
    try:
        cfg = _cfg("cpu")
        ref = _new_run(tmp_path, "ref", cfg)
        loop = build_torch_loop(ref, cfg, QueueControl())
        assert loop.start() == "completed"
        loop.events.close()
        ref_w = loop.stepper.state_dict()["model"]

        run = _new_run(tmp_path, "a", cfg)
        ctl = QueueControl()
        loop = build_torch_loop(run, cfg, ctl, step_every=1)
        loop.events.listeners.append(lambda ev: ctl.send("stop") if ev["type"] == "step" and ev["step"] == 5 else None)
        assert loop.start() == "stopped"
        loop.events.close()
        loop = build_torch_loop(run, cfg, QueueControl())
        assert loop.start("resume") == "completed"
        loop.events.close()
        got = loop.stepper.state_dict()["model"]
        assert all(torch.equal(ref_w[k], got[k]) for k in ref_w)
    finally:
        torch.use_deterministic_algorithms(False)


def test_checkpoint_is_weights_only_loadable(tmp_path):
    cfg = _cfg("cpu", epochs=1)
    run = _new_run(tmp_path, "w", cfg)
    loop = build_torch_loop(run, cfg, QueueControl())
    assert loop.start() == "completed"
    loop.events.close()
    ck = torch_load(run.checkpoints / "last.pt")            # weights_only=True inside
    assert ck["format"] == "aitawan-ckpt/1" and "optimizer" in ck["backend"]
    best = torch_load(run.checkpoints / "best.pt")
    assert "weights" in best


@pytest.mark.skipif(not CUDA, reason="needs an NVIDIA GPU")
def test_cuda_training_learns(tmp_path):
    # fp16 on GeForce GTX 16xx cards gives NaN/Inf steps and the model does not learn (owner's GTX 1650:
    # accuracy 0.33 = chance); the advice for those cards is fp32, so the test uses it there.
    name = torch.cuda.get_device_name(0)
    precision = "fp32" if "GTX 16" in name else "fp16"
    cfg = _cfg("cuda", epochs=8, batch={"size": 16}, precision=precision)
    run = _new_run(tmp_path, "g", cfg, per_class=60)
    loop = build_torch_loop(run, cfg, QueueControl())
    assert loop.start() == "completed"
    loop.events.close()
    report = json.loads((run.eval_dir / "test_report.json").read_text())
    assert report["metrics"]["accuracy"] >= 0.8
    env = json.loads(run.env_json.read_text())
    assert env["cuda_available"] is True and env["gpu"]


@pytest.mark.parametrize("arch", ["mobilenet_v3_large", "efficientnet_b0", "resnet18", "convnext_tiny", "vit_b_16"])
def test_torchvision_models_build(arch):
    pytest.importorskip("torchvision")
    from aitawan_trainer.torch_backend.models import build_model

    size = 224 if arch == "vit_b_16" else 64
    m = build_model(arch, 3, size).eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, size, size)).shape == (2, 3)


def test_probe_cpu_and_predict(tmp_path):
    from aitawan_trainer.torch_backend.predict import predict
    from aitawan_trainer.torch_backend.probe import probe

    cfg = _cfg("cpu", epochs=2)
    assert probe(cfg, 3)["code"] == "CPU"
    run = _new_run(tmp_path, "p", cfg)
    loop = build_torch_loop(run, cfg, QueueControl())
    assert loop.start() == "completed"
    loop.events.close()
    images = run.root.parent.parent / "dataset" / "images"
    out = predict(run.root, [images / "circle"], device="cpu")
    assert out["count"] == 20 and out["results"][0]["pred"] in out["classes"]
    report = json.loads((run.eval_dir / "test_report.json").read_text())
    assert len(report["extra"]["samples"]) == report["metrics"]["samples"]


def test_class_folder_project_train_export_backup_predict(tmp_path):
    """The GUI flow without the GUI: images stay in <root>/<class>/, backup every 2 epochs, export while
    training, predict with the export."""
    from aitawan_dataset.class_folders import ClassFolderProject, make_class_split
    from aitawan_trainer.model_export import list_models
    from aitawan_trainer.projects import fingerprint
    from aitawan_trainer.synthetic import make_synthetic_class_folders
    from aitawan_trainer.torch_backend.predict import predict

    src = make_synthetic_class_folders(tmp_path / "images", per_class=16, size=32)
    project = ClassFolderProject.create(tmp_path / "proj", src)
    project.scan()
    make_class_split(project, "split_v1")
    cfg = _cfg("cpu", epochs=4, checkpoint={"every_minutes": 0, "backup_every_epochs": 2, "backup_keep": 3})
    fp, shas = fingerprint(project, "split_v1")
    run = create_run(project.root, cfg, dataset_fingerprint=fp, split_sha256=shas,
                     classes=project.split_classes("split_v1"), run_id="r")
    ctl = QueueControl()
    loop = build_torch_loop(run, cfg, ctl, step_every=1)
    loop.events.listeners.append(lambda ev: ctl.send("export") if ev["type"] == "step" and ev["step"] == 3 else None)
    assert loop.start() == "completed"
    loop.events.close()
    assert sorted(p.name for p in (run.checkpoints / "backup").glob("*.pt")) == ["epoch_0002.pt", "epoch_0004.pt"]
    exports = [m for m in list_models(project.root) if m["kind"] == "export"]
    assert len(exports) == 1
    out = predict(exports[0]["path"], [src / "square"], device="cpu")
    assert out["count"] == 16 and set(out["classes"]) == {"circle", "square", "triangle"}
    assert not (project.root / "dataset").exists()          # nothing was copied into the project
    import io

    from aitawan_trainer.torch_backend.predict import serve

    one = str(src / "circle" / "circle_0000.png")
    reqs = io.StringIO(json.dumps({"id": 1, "paths": [one, str(tmp_path / "missing.png")]}) + "\n"
                       + json.dumps({"quit": True}) + "\n")
    out = io.StringIO()
    assert serve(exports[0]["path"] + "/model.json", device="cpu", stdin=reqs, stdout=out) == 0
    msgs = [json.loads(x) for x in out.getvalue().splitlines()]
    assert msgs[0]["ready"] and msgs[1]["id"] == 1
    assert msgs[1]["results"][0]["pred"] in msgs[0]["classes"] and "error" in msgs[1]["results"][1]


@pytest.mark.skipif(not CUDA, reason="needs an NVIDIA GPU")
def test_probe_cuda_ok_and_too_big():
    from aitawan_trainer.torch_backend.probe import probe

    ok = probe(_cfg("cuda", batch={"size": 8}), 3)
    assert ok["ok"] and ok["peak_mb"] > 0
    huge = preset("classify", "vit_b_16", "fast", "split_v1", device="cuda", precision="fp32",
                  batch={"size": 512})
    res = probe(huge, 3)
    assert res["code"] == "VRAM_NOT_ENOUGH" and (res["max_batch"] is None or res["max_batch"] < 512)


def test_probe_out_of_memory_reported_late_is_not_a_crash(monkeypatch):
    """CUDA may report an out-of-memory error of earlier work only at empty_cache() (GTX 1650, torch 2.14)."""
    from aitawan_trainer.torch_backend import probe as probe_mod

    def late_oom():
        raise RuntimeError("CUDA error: out of memory")

    def other_error():
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(torch.cuda, "empty_cache", late_oom)
    assert probe_mod._empty_cache() is False
    monkeypatch.setattr(torch.cuda, "empty_cache", other_error)
    with pytest.raises(RuntimeError, match="illegal memory access"):
        probe_mod._empty_cache()
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    assert probe_mod._empty_cache() is True


def test_skipped_step_restores_batchnorm_statistics():
    """A NaN/Inf batch must not leave NaN BatchNorm running statistics behind (fp16 on a GTX 1650 did)."""
    from torch import nn

    from aitawan_trainer.torch_backend.stepper import TorchStepper

    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 3))
    st = TorchStepper(model, None, class_names=["a", "b", "c"], device="cpu", precision="fp32", optimizer="adamw",
                      lr=1e-3, weight_decay=0.0, momentum=0.9, ema_decay=0.999, metric="macro_f1", eval_batch=4)
    bn = st.model[1]
    y = torch.tensor([0, 1, 2, 0])
    st.zero_grad()
    st.forward_backward((torch.randn(4, 3, 8, 8), y), 1.0)
    assert st.optimizer_step()
    good_mean, good_var = bn.running_mean.clone(), bn.running_var.clone()
    tracked = int(bn.num_batches_tracked)

    st.zero_grad()
    bad = torch.randn(4, 3, 8, 8)
    bad[0, 0, 0, 0] = float("nan")
    losses = st.forward_backward((bad, y), 1.0)
    assert not all(math.isfinite(v) for v in losses.values())
    assert torch.isnan(bn.running_mean).any()            # what the forward did...
    st.discard_step()
    assert torch.equal(bn.running_mean, good_mean) and torch.equal(bn.running_var, good_var)   # ...undone
    assert int(bn.num_batches_tracked) == tracked

    st.zero_grad()                                        # training goes on normally
    st.forward_backward((torch.randn(4, 3, 8, 8), y), 1.0)
    assert st.optimizer_step() and torch.isfinite(bn.running_mean).all()
    assert all(torch.isfinite(v).all() for v in st.ema.state_dict().values() if v.dtype.is_floating_point)
