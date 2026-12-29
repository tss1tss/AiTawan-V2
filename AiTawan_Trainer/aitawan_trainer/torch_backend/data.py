"""Image data for classification: deterministic per-sample augmentation, worker-count independent."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from aitawan_trainer.augment import augment_image, is_active, load_rgb, resize_plain
from aitawan_trainer.engine.sampler import sample_rng

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(path: str, size: int, rng: np.random.Generator | None, augment=None) -> torch.Tensor:
    """``augment``: AugmentConfig (or dict) used only when ``rng`` is given (training)."""
    try:
        img = load_rgb(path)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"IMAGE_UNREADABLE: cannot read image {path} ({type(exc).__name__}: {exc})") from None
    if rng is not None and is_active(augment):
        arr = augment_image(img, size, rng, augment)
    else:
        arr = np.asarray(resize_plain(img, size), dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class ClassifyDataset(Dataset):
    """Training keys are (index, epoch, position) -> augmentation RNG = sample_rng(seed, epoch, position).
    Evaluation keys are plain indexes (no augmentation)."""

    def __init__(self, items: list[tuple[str, int]], size: int, seed: int, augment):
        self.items = items
        self.size = size
        self.seed = seed
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            index, epoch, position = key
            rng = sample_rng(self.seed, epoch, position)
        else:
            index, rng = key, None
        path, label = self.items[index]
        return load_image(path, self.size, rng, self.augment), label


class TorchClassifyData:
    """DataSource for TrainLoop: yields the micro-batches of each optimizer step."""

    def __init__(self, items: dict[str, list[tuple[str, int]]], *, size: int, seed: int, augment,
                 workers: int, pin_memory: bool):
        self.items = items
        self.train = ClassifyDataset(items["train"], size, seed, augment)
        self.workers = workers
        self.pin = pin_memory

    def size(self, subset: str) -> int:
        return len(self.items.get(subset, []))

    def iter_steps(self, epoch, order, plans):
        micro_keys = [[(int(order[p]), epoch, p) for p in range(a, b)] for plan in plans for a, b in plan.micro]
        loader = DataLoader(self.train, batch_sampler=micro_keys, num_workers=self.workers, pin_memory=self.pin,
                            persistent_workers=False)
        it = iter(loader)
        try:
            for plan in plans:
                yield plan, [next(it) for _ in plan.micro]
        finally:
            del it

    def eval_loader(self, subset: str, batch_size: int) -> DataLoader:
        ds = ClassifyDataset(self.items[subset], self.train.size, self.train.seed, None)
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=self.workers, pin_memory=self.pin)
