"""Developer check (needs internet ONCE): our DINOv2 backbone == the official DINOv2 code.

    cd /d E:\\dev\\AiTawan_V2.0.0.0\\AiTawan_Installer\\trainer
    ..\\..\\AiTawan_Trainer\\.venv\\Scripts\\python models\\verify_dinov2.py [--repo E:\\dev\\dinov2-main]

--repo: the official repository already on disk (github.com/facebookresearch/dinov2 -> Code -> Download ZIP,
extracted); used when Python cannot reach github.com itself (e.g. SSL inspection on the network).

Loads the official model with torch.hub (github.com/facebookresearch/dinov2, code only: pretrained=False) and
the weights downloaded by ``build_model_packs.py fetch`` into both models, then compares the normalised tokens
for the same random images at several input sizes. Not part of the product; the trainer never uses torch.hub.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paths import SOURCE_ROOT  # noqa: E402

sys.path.insert(0, str(SOURCE_ROOT))
from aitawan_trainer.torch_backend import dinov2 as d2  # noqa: E402

SRC = HERE.parent / "build" / "cache" / "models-src"
HUB = {"dinov2-vits14": "dinov2_vits14", "dinov2-vitb14": "dinov2_vitb14", "dinov2-vitl14": "dinov2_vitl14"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, help="folder of the official dinov2 repository (contains hubconf.py)")
    args = ap.parse_args(argv)
    if args.repo and not (args.repo / "hubconf.py").is_file():
        print(f"[ERROR] {args.repo} has no hubconf.py (extract the ZIP and point to the folder with hubconf.py)")
        return 1
    worst = 0.0
    for arch, hub_name in HUB.items():
        path = SRC / f"{hub_name}_pretrain.pth"
        if not path.is_file():
            print(f"skip {arch}: {path} not downloaded")
            continue
        state = d2.load_backbone_state(path)
        if args.repo:
            official = torch.hub.load(str(args.repo), hub_name, source="local", pretrained=False).eval()
        else:
            official = torch.hub.load("facebookresearch/dinov2", hub_name, pretrained=False).eval()
        official.load_state_dict(state, strict=True)
        for size in (224, 448, 518):
            ours = d2.Dinov2Classifier(arch, 2, size, backbone_state=state).eval()
            x = torch.randn(2, 3, size, size, generator=torch.Generator().manual_seed(size))
            with torch.no_grad():
                ref = official.forward_features(x)
                ref_tokens = torch.cat((ref["x_norm_clstoken"][:, None], ref["x_norm_patchtokens"]), dim=1)
                got = ours.backbone(x, ours.pos_embed_fixed)
            diff = float((got - ref_tokens).abs().max())
            worst = max(worst, diff)
            print(f"{arch} input {size}: tokens {tuple(got.shape)}  max |diff| = {diff:.2e}")
    ok = worst < 1e-3
    print("OK - same as the official DINOv2 code" if ok else f"DIFFERENT (max {worst:.2e})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
