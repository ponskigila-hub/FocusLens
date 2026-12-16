"""Dataset klip dari cache .npz: frames uint8 [T, H, W, 3] -> tensor ternormalisasi [T, 3, H, W]."""
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet, dipakai semua model

# v2 memakai parameter acak yang sama untuk seluruh frame dalam satu tensor [T, C, H, W].
AUGMENT = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),  # sudut & posisi wajah
    v2.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.2),  # variasi pencahayaan
    v2.RandomErasing(p=0.25, scale=(0.02, 0.1)),  # oklusi sebagian
])
NORMALIZE = v2.Normalize(MEAN, STD)


def to_tensor(frames: np.ndarray) -> torch.Tensor:
    """uint8 [T, H, W, 3] -> float [T, 3, H, W] di rentang 0-1."""
    return torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255)


def cache_path(cache: Path, split: str, clip_id: str) -> Path:
    return cache / split / f"{clip_id}.npz"


def read_manifest(path: Path, split: str, cache: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return [r for r in rows if cache_path(cache, split, r["clip_id"]).exists()]


class ClipDataset(Dataset):
    def __init__(self, rows: list[dict], cache: Path, augment: bool = False):
        self.rows, self.cache, self.augment = rows, cache, augment
        self.labels = [int(r["label_idx"]) for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with np.load(cache_path(self.cache, r["split"], r["clip_id"])) as z:
            x = to_tensor(z["frames"])
        if self.augment:
            x = AUGMENT(x)
        return NORMALIZE(x), self.labels[i]
