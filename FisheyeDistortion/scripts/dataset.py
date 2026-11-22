"""
Dataset + label normalization for Phase 2 (TinyViT KB-parameter regression).

Reads dataset/<split>/labels.csv + images, returns (image_tensor, label_tensor[8]).
Labels are z-scored with train-split mean/std from dataset/norm_stats.json.

IMPORTANT: only photometric augmentation is used. Geometric ops (flip/crop/rotate)
would change the true intrinsics/distortion and corrupt the labels.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LabelNormalizer:
    """z-score normalize / denormalize the 8-param label vector using train stats."""

    def __init__(self, norm_stats_path: Path):
        with open(norm_stats_path) as f:
            stats = json.load(f)
        self.mean = np.array([stats[c]["mean"] for c in LABEL_COLS], dtype=np.float32)
        self.std = np.array([stats[c]["std"] for c in LABEL_COLS], dtype=np.float32)
        # guard against zero std
        self.std = np.where(self.std < 1e-8, 1.0, self.std)

    def normalize(self, y: np.ndarray) -> np.ndarray:
        return (y - self.mean) / self.std

    def denormalize(self, y):
        """Accepts np.ndarray or torch.Tensor; returns same type in real units."""
        if isinstance(y, torch.Tensor):
            mean = torch.as_tensor(self.mean, device=y.device, dtype=y.dtype)
            std = torch.as_tensor(self.std, device=y.device, dtype=y.dtype)
            return y * std + mean
        return y * self.std + self.mean


def build_transforms(img_size: int, mean=IMAGENET_MEAN, std=IMAGENET_STD, train: bool = True):
    """Resize -> (photometric aug if train) -> ToTensor -> Normalize."""
    ops = [transforms.Resize((img_size, img_size))]
    if train:
        ops += [
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3),
            transforms.RandomGrayscale(p=0.05),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(ops)


class FisheyeDataset(Dataset):
    def __init__(
        self,
        dataset_root: Path,
        split: str,
        normalizer: LabelNormalizer,
        img_size: int = 224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        train: bool = True,
        subset: int | None = None,
    ):
        self.root = Path(dataset_root)
        self.split = split
        self.img_dir = self.root / split / "images"
        self.normalizer = normalizer

        df = pd.read_csv(self.root / split / "labels.csv")
        if subset is not None:
            df = df.iloc[:subset].reset_index(drop=True)
        self.df = df
        self.labels = df[LABEL_COLS].to_numpy(dtype=np.float32)
        self.filenames = df["filename"].tolist()
        self.tf = build_transforms(img_size, mean, std, train=train)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        img = Image.open(self.img_dir / self.filenames[idx]).convert("RGB")
        x = self.tf(img)
        y = torch.from_numpy(self.normalizer.normalize(self.labels[idx]))
        return x, y
