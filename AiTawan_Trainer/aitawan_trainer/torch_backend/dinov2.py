"""DINOv2 classification: ViT-S/14, ViT-B/14, ViT-L/14 backbones + a linear head (TD 4.1, engine-gui-design 1.3).

The backbone architecture follows the official DINOv2 code (github.com/facebookresearch/dinov2, Apache License 2.0,
Copyright (c) Meta Platforms, Inc. and affiliates): ``dinov2/models/vision_transformer.py`` and ``dinov2/layers``
(PatchEmbed, Attention without xformers, Mlp, LayerScale, Block), with the settings of ``dinov2/hub/backbones.py``
(img_size 518, patch 14, init_values 1.0, no register tokens, interpolate_offset 0.1, no antialias). The parameter
names are the official ones, so the official ``dinov2_vit*14_pretrain.pth`` files load with ``strict=True``.
The head is the one of ``dinov2/hub/classifiers.py`` (layers=1): Linear(concat(cls token, mean of patch tokens)).

Weights come ONLY from the offline model store (aitawan_setup.models catalog, size + SHA256 checked) - never from
the internet (TD 7). Not trained parts are not saved: a checkpoint holds the head (and the fine-tuned blocks); the
rest is loaded again from the model store, and the store file's SHA256 is kept in the checkpoint and checked.

Modes (``model.mode``):
    linear           backbone frozen, only the head learns (little data, little VRAM)
    finetune_last_k  the last k blocks + the final norm + the head learn
    full             every block + the final norm + the head learn
In every mode the patch embedding, cls token and position embedding stay frozen, so the position embedding for the
chosen input size is computed once (exported graphs contain it as a constant, no bicubic resize inside the model).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

# arch -> (embed_dim, depth, num_heads); values of vit_small / vit_base / vit_large in the official code
DINOV2_SPECS: dict[str, tuple[int, int, int]] = {
    "dinov2-vits14": (384, 12, 6),
    "dinov2-vitb14": (768, 12, 12),
    "dinov2-vitl14": (1024, 24, 16),
}
PATCH = 14
PRETRAIN_IMG = 518           # pos_embed of the released weights: 1 + (518 / 14) ** 2 = 1370 tokens
INTERPOLATE_OFFSET = 0.1
MODES = ("linear", "finetune_last_k", "full")


class PretrainedMissing(NotImplementedError):
    """The DINOv2 weights are not in the model store (or damaged). NotImplementedError: the VRAM probe reports
    MODEL_NOT_AVAILABLE for it."""


# ---------------------------------------------------------------------------
# architecture (official parameter names)
# ---------------------------------------------------------------------------


class PatchEmbed(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=PATCH, stride=PATCH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)          # B, HW, C


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        x = F.scaled_dot_product_attention(q, k, v)             # scale = head_dim ** -0.5 (default)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * 4)
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class DinoVisionTransformer(nn.Module):
    """Backbone. ``forward`` returns the normalised tokens (B, 1 + HW, C); token 0 is the cls token."""

    def __init__(self, embed_dim: int, depth: int, num_heads: int):
        super().__init__()
        n_patches = (PRETRAIN_IMG // PATCH) ** 2
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))     # only used by DINOv2 pre-training
        self.blocks = nn.ModuleList(Block(embed_dim, num_heads) for _ in range(depth))
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)

    @torch.no_grad()
    def interpolated_pos_embed(self, size: int) -> torch.Tensor:
        """``interpolate_pos_encoding`` of the official code for a square ``size`` x ``size`` input."""
        pos_embed = self.pos_embed.float()
        n = pos_embed.shape[1] - 1
        w0 = h0 = size // PATCH
        if w0 * h0 == n:
            return pos_embed.clone()
        m = int(math.sqrt(n))
        assert m * m == n
        sx = float(w0 + INTERPOLATE_OFFSET) / m
        sy = float(h0 + INTERPOLATE_OFFSET) / m
        patch_pos = F.interpolate(pos_embed[:, 1:].reshape(1, m, m, -1).permute(0, 3, 1, 2),
                                  scale_factor=(sx, sy), mode="bicubic", antialias=False)
        assert (w0, h0) == tuple(patch_pos.shape[-2:])
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, pos_embed.shape[-1])
        return torch.cat((pos_embed[:, :1], patch_pos), dim=1)

    def forward(self, x: torch.Tensor, pos_embed: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = x + pos_embed.to(x.dtype)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


# ---------------------------------------------------------------------------
# model store
# ---------------------------------------------------------------------------

_VERIFIED: dict[tuple[str, int, int], str] = {}      # (path, size, mtime_ns) -> sha256, once per process


def store_weights(arch: str, models_dir: Path | None = None) -> tuple[Path, str]:
    """Path + SHA256 of the backbone file in the model store; size and SHA256 are checked against the catalog."""
    from aitawan_setup.models import load_catalog  # noqa: PLC0415
    from aitawan_setup.manifest import sha256_file  # noqa: PLC0415

    cat = load_catalog(models_dir)
    if arch not in cat.entries:
        raise PretrainedMissing(
            f"ไม่พบ weights ของ {arch} ใน model store ({cat.root}) - ติดตั้ง DINOv2 model pack ของ AiTawan Trainer "
            "(ViT-L อยู่ใน pack 'dinov2-large' ที่เลือกติดตั้งแยก) หรือตั้ง AITAWAN_MODELS_DIR (PRETRAINED_MISSING)")
    entry = cat.entries[arch]
    path = cat.path_of(arch)
    if not path.is_file():
        raise PretrainedMissing(f"ไฟล์ {path} หายไปจาก model store - ติดตั้ง model pack ใหม่ (PRETRAINED_MISSING)")
    st = path.stat()
    if st.st_size != entry.size:
        raise PretrainedMissing(f"ไฟล์ {path} ขนาดไม่ตรงกับ catalog (ไฟล์เสีย) - ติดตั้ง model pack ใหม่ "
                                "(PRETRAINED_DAMAGED)")
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _VERIFIED:
        digest = sha256_file(path)
        if digest != entry.sha256:
            raise PretrainedMissing(f"ไฟล์ {path} SHA256 ไม่ตรงกับ catalog (ไฟล์เสียหรือถูกแทนที่) - ติดตั้ง model pack "
                                    "ใหม่ (PRETRAINED_DAMAGED)")
        _VERIFIED[key] = digest
    return path, _VERIFIED[key]


def load_backbone_state(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "pos_embed" not in state:
        for key in ("model", "state_dict", "teacher"):        # not used by the official files; tolerated
            if isinstance(state.get(key), dict):
                state = state[key]
                break
    return state


# ---------------------------------------------------------------------------
# classifier
# ---------------------------------------------------------------------------


class Dinov2Classifier(nn.Module):
    def __init__(self, arch: str, n_classes: int, input_size: int, *, mode: str | None = "linear",
                 k: int | None = None, backbone_state: dict | None = None, backbone_sha256: str = ""):
        super().__init__()
        if arch not in DINOV2_SPECS:
            raise ValueError(f"unknown DINOv2 model {arch}")
        if input_size % PATCH:
            raise ValueError(f"{arch}: input size must be a multiple of {PATCH}")
        mode = mode or "linear"
        if mode not in MODES:
            raise ValueError(f"{arch}: unknown mode {mode}")
        dim, depth, heads = DINOV2_SPECS[arch]
        if mode == "finetune_last_k" and not (k and 1 <= k <= depth):
            raise ValueError(f"{arch}: k must be 1..{depth} for finetune_last_k")
        self.arch, self.mode, self.k, self.input_size = arch, mode, k, input_size
        self.backbone_sha256 = backbone_sha256
        self.backbone = DinoVisionTransformer(dim, depth, heads)
        if backbone_state is not None:
            self.backbone.load_state_dict(backbone_state, strict=True)
        self.head = nn.Linear(2 * dim, n_classes)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("pos_embed_fixed", self.backbone.interpolated_pos_embed(input_size), persistent=False)

        if mode == "full":
            trained = set(range(depth))
        elif mode == "finetune_last_k":
            trained = set(range(depth - k, depth))
        else:
            trained = set()
        self._frozen: set[str] = set()
        for name, p in self.backbone.named_parameters():
            parts = name.split(".")
            train = (parts[0] == "blocks" and int(parts[1]) in trained) or (parts[0] == "norm" and bool(trained))
            p.requires_grad_(train)
            if not train:
                self._frozen.add(f"backbone.{name}")

    # -- forward --------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone(x, self.pos_embed_fixed)
        feats = torch.cat((tokens[:, 0], tokens[:, 1:].mean(dim=1)), dim=1)
        return self.head(feats)

    def export_module(self) -> nn.Module:
        """Same network for ONNX / TorchScript export: plain state_dict (no extra state, nothing left out)."""
        return _ExportNet(self)

    # -- what is saved --------------------------------------------------------------
    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
        for name in self._frozen:
            sd.pop(prefix + name, None)
        return sd

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        result = super().load_state_dict(state_dict, strict=False, assign=assign)
        if strict:
            missing = [m for m in result.missing_keys if m not in self._frozen]   # frozen = from the model store
            if missing or result.unexpected_keys:
                raise RuntimeError(f"weights do not fit {self.arch}: missing {missing[:5]}, "
                                   f"unexpected {result.unexpected_keys[:5]}")
        return result

    def get_extra_state(self):
        return {"backbone": self.arch, "backbone_sha256": self.backbone_sha256, "mode": self.mode,
                "k": self.k, "input": self.input_size}

    def set_extra_state(self, state) -> None:
        if not isinstance(state, dict):
            return
        saved = state.get("backbone_sha256")
        if saved and self.backbone_sha256 and saved != self.backbone_sha256:
            raise RuntimeError(f"weights were trained on another {self.arch} file (SHA256 {saved[:12]}..., now "
                               f"{self.backbone_sha256[:12]}...) - install the model pack used for training "
                               "(PRETRAINED_CHANGED)")
        if state.get("input") not in (None, self.input_size):
            raise RuntimeError(f"weights were trained for input {state.get('input')}, model built for "
                               f"{self.input_size}")

    # -- EMA copy shares the frozen backbone (no second copy in VRAM) ----------------------
    def __deepcopy__(self, memo):
        for name, p in self.named_parameters():
            if name in self._frozen:
                memo[id(p)] = p
        cls = type(self)
        new = cls.__new__(cls)
        memo[id(self)] = new
        for key, value in self.__dict__.items():
            new.__dict__[key] = copy.deepcopy(value, memo)
        return new


class _ExportNet(nn.Module):
    """Shares backbone + head with the classifier; the fixed position embedding becomes a normal buffer."""

    def __init__(self, model: Dinov2Classifier):
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head
        self.register_buffer("pos_embed_fixed", model.pos_embed_fixed.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone(x, self.pos_embed_fixed)
        return self.head(torch.cat((tokens[:, 0], tokens[:, 1:].mean(dim=1)), dim=1))


def build_dinov2(arch: str, n_classes: int, input_size: int, mode: str | None = None, k: int | None = None,
                 models_dir: Path | None = None) -> Dinov2Classifier:
    path, digest = store_weights(arch, models_dir)
    return Dinov2Classifier(arch, n_classes, input_size, mode=mode, k=k, backbone_state=load_backbone_state(path),
                            backbone_sha256=digest)
