"""PyTorch dataset over preprocessed (cached) images, joined by ``sample_id``."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from tb_screening.data.augment import AugmentConfig, augment
from tb_screening.data.io import read_grayscale
from tb_screening.data.preprocess import normalize

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_cached_image(row: pd.Series | dict[str, Any], aug_cfg: AugmentConfig) -> np.ndarray:
    """Load the CLAHE uint8 image for a manifest row; regenerate augmented children exactly."""
    image = read_grayscale(row["cache_path"])
    if bool(row["is_augmented"]):
        image, _ = augment(image, int(row["transform_seed"]), aug_cfg)
    return image


def to_model_tensor(
    image: np.ndarray,
    input_size: int,
    mean: tuple[float, ...] = IMAGENET_MEAN,
    std: tuple[float, ...] = IMAGENET_STD,
) -> torch.Tensor:
    """uint8 HxW -> normalised float 3xSxS (grayscale replicated to RGB)."""
    if image.shape != (input_size, input_size):
        image = cv2.resize(image, (input_size, input_size), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(normalize(image)).unsqueeze(0).repeat(3, 1, 1)
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (x - m) / s


class RadiographDataset(Dataset):
    """Rows must carry ``cache_path``; training-time on-the-fly augmentation is optional."""

    def __init__(
        self,
        rows: pd.DataFrame,
        input_size: int,
        aug_cfg: AugmentConfig,
        train_augment: bool = False,
        seed: int = 0,
        mean: tuple[float, ...] = IMAGENET_MEAN,
        std: tuple[float, ...] = IMAGENET_STD,
    ) -> None:
        if "cache_path" not in rows:
            raise KeyError("rows need a cache_path column (run preprocessing first)")
        self.rows = rows.reset_index(drop=True)
        self.input_size = input_size
        self.aug_cfg = aug_cfg
        self.train_augment = train_augment
        self.seed = seed
        self.epoch = 0
        self.mean, self.std = mean, std

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        row = self.rows.iloc[index]
        image = load_cached_image(row, self.aug_cfg)
        if self.train_augment:
            seed = (self.seed * 1_000_003 + self.epoch * 10_007 + index) % (2**31 - 1)
            image, _ = augment(image, seed, self.aug_cfg)
        tensor = to_model_tensor(image, self.input_size, self.mean, self.std)
        return tensor, int(row["label"]), str(row["sample_id"])
