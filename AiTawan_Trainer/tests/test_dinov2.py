"""DINOv2 classification (aitawan_trainer.torch_backend.dinov2) - runs where torch is installed.

Most tests use a FAKE model store with a randomly initialised ViT-S/14 (same file layout and catalog as a real
model pack), so they need no download. ``test_official_weights_load_strict`` uses the real
``dinov2_vits14_pretrain.pth`` if it was downloaded with ``build_model_packs.py fetch`` (skipped otherwise).
"""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from aitawan_setup.manifest import sha256_file  # noqa: E402
from aitawan_trainer.engine.control import QueueControl  # noqa: E402
from aitawan_trainer.protocol.config import dinov2_model, preset  # noqa: E402
from aitawan_trainer.protocol.fingerprint import dataset_fingerprint  # noqa: E402
from aitawan_trainer.protocol.run import create_run  # noqa: E402
from aitawan_trainer.session import build_torch_loop, torch_load  # noqa: E402
from aitawan_trainer.synthetic import make_synthetic_project  # noqa: E402
from aitawan_trainer.torch_backend import dinov2 as d2  # noqa: E402
from aitawan_trainer.torch_backend.models import build_model  # noqa: E402

ARCH = "dinov2-vits14"
REAL = (Path(__file__).resolve().parents[2] / "AiTawan_Installer" / "trainer" / "build" / "cache" / "models-src"
        / "dinov2_vits14_pretrain.pth")


def _write_store(root: Path, weights: Path) -> None:
    rel = "pretrained/dinov2/dinov2_vits14.pth"
    dst = root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(weights.read_bytes())
    (root / "LICENSES").mkdir(exist_ok=True)
    (root / "LICENSES" / "dinov2.txt").write_text("Apache License 2.0 (test)", encoding="utf-8")
    (root / "catalog.d").mkdir(exist_ok=True)
    frag = {"schema": "aitawan-model-pack/1", "pack": "dinov2-small-base", "version": "1",
            "entries": [{"id": ARCH, "task": "backbone", "file": rel, "sha256": sha256_file(dst),
                         "size": dst.stat().st_size, "license": "Apache-2.0", "license_file": "LICENSES/dinov2.txt"}]}
    (root / "catalog.d" / "dinov2-small-base.json").write_text(json.dumps(frag), encoding="utf-8")


@pytest.fixture(scope="session")
def fake_weights(tmp_path_factory) -> Path:
    torch.manual_seed(0)
    dim, depth, heads = d2.DINOV2_SPECS[ARCH]
    path = tmp_path_factory.mktemp("w") / "dinov2_vits14_random.pth"
    torch.save(d2.DinoVisionTransformer(dim, depth, heads).state_dict(), path)
    return path


@pytest.fixture
def store(tmp_path, fake_weights, monkeypatch) -> Path:
    root = tmp_path / "models"
    _write_store(root, fake_weights)
    monkeypatch.setenv("AITAWAN_MODELS_DIR", str(root))
    return root


def test_official_weights_load_strict():
    """The real file has exactly the parameter names and shapes of our ViT-S/14 (strict=True)."""
    if not REAL.is_file():
        pytest.skip(f"{REAL} not downloaded (python models\\build_model_packs.py fetch)")
    state = d2.load_backbone_state(REAL)
    model = d2.Dinov2Classifier(ARCH, 3, 224, backbone_state=state)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 3) and torch.isfinite(out).all()


def test_store_checks(tmp_path, fake_weights, monkeypatch):
    root = tmp_path / "models"
    monkeypatch.setenv("AITAWAN_MODELS_DIR", str(root))
    with pytest.raises(d2.PretrainedMissing, match="PRETRAINED_MISSING"):
        build_model(ARCH, 3, 224)
    _write_store(root, fake_weights)
    frag = root / "catalog.d" / "dinov2-small-base.json"
    data = json.loads(frag.read_text(encoding="utf-8"))
    data["entries"][0]["sha256"] = "0" * 64
    frag.write_text(json.dumps(data), encoding="utf-8")
    d2._VERIFIED.clear()
    with pytest.raises(d2.PretrainedMissing, match="PRETRAINED_DAMAGED"):
        build_model(ARCH, 3, 224)


def test_linear_mode_saves_only_the_head(store):
    m = build_model(ARCH, 3, 224, mode="linear")
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable == {"head.weight", "head.bias"}
    sd = m.state_dict()
    assert set(sd) == {"head.weight", "head.bias", "_extra_state"}
    assert sd["_extra_state"]["backbone_sha256"] == m.backbone_sha256 and len(m.backbone_sha256) == 64
    assert m.pos_embed_fixed.shape == (1, 1 + 16 * 16, 384)
    # another model (inference) gets the backbone from the store and the head from the checkpoint
    other = build_model(ARCH, 3, 224)
    other.load_state_dict(sd)
    m.eval()
    other.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(m(x), other(x), atol=1e-5)
    # EMA copy: frozen backbone shared (no second copy in memory), head copied
    ema = copy.deepcopy(m)
    assert ema.backbone.blocks[0].attn.qkv.weight is m.backbone.blocks[0].attn.qkv.weight
    assert ema.head.weight is not m.head.weight and torch.equal(ema.head.weight, m.head.weight)
    assert set(ema.state_dict()) == set(sd)
    # export: a plain module (ONNX / TorchScript tracing reads the whole state_dict, which must be tensors only)
    exp = m.export_module().eval()
    esd = exp.state_dict()
    assert "_extra_state" not in esd and "backbone.blocks.0.attn.qkv.weight" in esd
    with torch.no_grad():
        assert torch.equal(exp(x), m(x))


def test_finetune_last_k_and_strict_loading(store):
    m = build_model(ARCH, 3, 224, mode="finetune_last_k", k=2)
    trainable = {".".join(n.split(".")[:3]) if n.startswith("backbone.blocks.") else ".".join(n.split(".")[:2])
                 for n, p in m.named_parameters() if p.requires_grad}
    assert trainable == {"backbone.blocks.10", "backbone.blocks.11", "backbone.norm", "head.weight", "head.bias"}
    sd = m.state_dict()
    assert any(k.startswith("backbone.blocks.11.") for k in sd) and not any(k.startswith("backbone.blocks.0.")
                                                                             for k in sd)
    fresh = build_model(ARCH, 3, 224)                     # inference model: blocks 10, 11 come from sd
    fresh.load_state_dict(sd)
    bad = dict(sd)
    bad.pop("head.bias")
    with pytest.raises(RuntimeError, match="head.bias"):
        fresh.load_state_dict(bad)
    other = dict(sd)
    other["_extra_state"] = {**sd["_extra_state"], "backbone_sha256": "f" * 64}
    with pytest.raises(RuntimeError, match="PRETRAINED_CHANGED"):
        fresh.load_state_dict(other)


def _run(tmp_path, cfg):
    project = make_synthetic_project(tmp_path / "p", per_class=12, size=32, seed=1)
    fp, shas = dataset_fingerprint(project, "split_v1")
    return create_run(project.root, cfg, dataset_fingerprint=fp, split_sha256=shas,
                      classes=project.load_info().image_classes, run_id="r")


def test_train_resume_and_export_on_cpu(tmp_path, store):
    cfg = preset("classify", ARCH, "fast", "split_v1", model=dinov2_model(ARCH, "linear"), device="cpu",
                 precision="fp32", input={"size": 28}, batch={"size": 8},
                 schedule={"epochs": 2, "warmup_epochs": 0}, data={"workers": 0},
                 checkpoint={"every_minutes": 0}, early_stop={"patience": 0})
    run = _run(tmp_path, cfg)
    loop = build_torch_loop(run, cfg, QueueControl())
    assert loop.start() == "completed"
    loop.events.close()
    assert (run.eval_dir / "test_report.json").is_file()
    assert (run.checkpoints / "best.pt").stat().st_size < 1_000_000      # head only, no backbone
    ck = torch_load(run.checkpoints / "last.pt")
    assert not any(k.startswith("backbone.blocks") for k in ck["backend"]["model"])

    from aitawan_trainer.torch_backend.predict import Predictor  # noqa: PLC0415

    pred = Predictor(run.root, device="cpu")
    imgs = sorted((run.root.parent.parent).rglob("*.png"))[:2]
    res = pred.predict_paths([str(p) for p in imgs])
    assert len(res) == 2 and all("pred" in r for r in res)

    pytest.importorskip("cryptography")
    from aitawan_trainer.aimodel_format import unpack  # noqa: PLC0415
    from aitawan_trainer.torch_backend.aimodel_export import build_aimodel  # noqa: PLC0415

    try:
        import onnx  # noqa: F401, PLC0415
        formats = ("onnx", "torchscript")
    except ImportError:
        formats = ("torchscript",)
    out = tmp_path / "m.aimodel"
    build_aimodel(run.root, out, title="dinov2 test", formats=formats)
    _head, files = unpack(out.read_bytes())
    spec = json.loads(files["model.json"])
    assert spec["arch"] == ARCH and spec["input"]["size"] == 28 and spec["input"]["mean"]
    ts = torch.jit.load(io.BytesIO(files["model.ts"]), map_location="cpu")
    x = torch.rand(1, 3, 28, 28)
    with torch.no_grad():
        assert torch.allclose(ts(x), pred.model.cpu()(x), atol=1e-4, rtol=1e-4)
