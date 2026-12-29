"""Detection data for the TrainLoop: deterministic per-sample augmentation (incl. mosaic), worker independent."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from aitawan_trainer.augment import is_active, load_rgb
from aitawan_trainer.detection.augment import augment_sample, eval_sample
from aitawan_trainer.engine.sampler import sample_rng

Item = tuple[str, list]          # (image path, [(points, class index), ...])


def _load(items: list[Item], i: int) -> tuple[Image.Image, list]:
    path, objs = items[i]
    try:
        img = load_rgb(path)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"IMAGE_UNREADABLE: cannot read image {path} ({type(exc).__name__}: {exc})") from None
    return img, [(np.asarray(p, dtype=np.float64), int(c)) for p, c in objs]


class DetectDataset(Dataset):
    """Training keys (index, epoch, position) -> augmented; evaluation keys: index -> letterbox only."""

    def __init__(self, items: list[Item], size: int, seed: int, augment):
        self.items = items
        self.size = size
        self.seed = seed
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def load(self, i: int):
        return _load(self.items, i)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            index, epoch, position = key
            rng = sample_rng(self.seed, epoch, position)
            if is_active(self.augment):
                arr, boxes, labels = augment_sample(self.load, index, len(self.items), self.size, rng, self.augment)
            else:
                arr, boxes, labels, _ = eval_sample(*self.load(index), self.size)
            meta = None
        else:
            index = key
            img, objs = self.load(index)
            arr, boxes, labels, (r, px, py) = eval_sample(img, objs, self.size)
            meta = {"index": index, "r": r, "px": px, "py": py, "w": img.width, "h": img.height}
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        return x, {"boxes": torch.from_numpy(boxes), "labels": torch.from_numpy(labels)}, meta


def collate(batch):
    xs, ts, metas = zip(*batch, strict=True)
    return torch.stack(xs), list(ts), list(metas)


class TorchDetectData:
    def __init__(self, items: dict[str, list[Item]], *, size: int, seed: int, augment, workers: int,
                 pin_memory: bool):
        self.items = items
        self.train = DetectDataset(items["train"], size, seed, augment)
        self.size_px = size
        self.workers = workers
        self.pin = pin_memory

    def size(self, subset: str) -> int:
        return len(self.items.get(subset, []))

    def iter_steps(self, epoch, order, plans):
        micro_keys = [[(int(order[p]), epoch, p) for p in range(a, b)] for plan in plans for a, b in plan.micro]
        loader = DataLoader(self.train, batch_sampler=micro_keys, num_workers=self.workers, pin_memory=self.pin,
                            collate_fn=collate, persistent_workers=False)
        it = iter(loader)
        try:
            for plan in plans:
                yield plan, [next(it) for _ in plan.micro]
        finally:
            del it

    def eval_loader(self, subset: str, batch_size: int) -> DataLoader:
        ds = DetectDataset(self.items[subset], self.size_px, self.train.seed, None)
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=self.workers, pin_memory=self.pin,
                          collate_fn=collate)
