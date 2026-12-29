"""Classification models.

* ``tinycnn``: small CNN for self-tests
* torchvision architectures built FROM SCRATCH (``weights=None``, BSD-3 code, no pretrained weights - TD 7)
* DINOv2 ViT-S/B/L (Apache-2.0, weights only from the offline model store): ``dinov2.py``
"""

from __future__ import annotations

import torch
from torch import nn

TORCHVISION_ARCHS = ("mobilenet_v3_large", "efficientnet_b0", "resnet18", "resnet50", "convnext_tiny", "vit_b_16")


class TinyCNN(nn.Module):
    def __init__(self, n_classes: int, width: int = 32):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, width), block(width, width * 2), block(width * 2, width * 4))
        self.head = nn.Linear(width * 4, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.head(torch.flatten(nn.functional.adaptive_avg_pool2d(x, 1), 1))


def build_model(arch: str, n_classes: int, input_size: int = 224, mode: str | None = None,
                k: int | None = None) -> nn.Module:
    """``mode`` / ``k``: DINOv2 only (which parts learn); None = frozen backbone (inference, export)."""
    if arch.startswith("dinov2-"):
        from aitawan_trainer.torch_backend.dinov2 import build_dinov2  # noqa: PLC0415

        return build_dinov2(arch, n_classes, input_size, mode=mode, k=k)
    if arch == "tinycnn":
        return TinyCNN(n_classes)
    if arch in TORCHVISION_ARCHS:
        try:
            import torchvision.models as tvm  # noqa: PLC0415
        except ImportError as exc:
            raise NotImplementedError(f"model '{arch}' needs torchvision (pip install torchvision with the same "
                                      "--index-url as torch)") from exc
        if arch == "vit_b_16":
            return tvm.vit_b_16(weights=None, num_classes=n_classes, image_size=input_size)
        return getattr(tvm, arch)(weights=None, num_classes=n_classes)
    raise NotImplementedError(f"model '{arch}' is not implemented in this version")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
