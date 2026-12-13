"""Histogram of Oriented Gradients descriptor (paper Section 2.7, Eqs. 11-16).

Working resolution: width 64 x height 128 (array 128x64), the stated 1:2 aspect ratio. The paper
states L2-Hys clipping at tau = 0.2 and 16x16-pixel blocks. Orientation count and cell size are not
stated; the default reconstruction is 9 unsigned orientations, 8x8-pixel cells and 2x2-cell
(=16x16-pixel) overlapping blocks, giving 15 x 7 blocks x 36 = 3780 features.
``block_norm='L2-Hys'`` in scikit-image implements Eqs. 14-16 per block (L2 normalise,
clip at 0.2, renormalise).
``global_l2`` optionally applies one more L2 normalisation to the concatenated vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from skimage.feature import hog


@dataclass(frozen=True)
class HOGConfig:
    resize_hw: tuple[int, int] = (128, 64)
    orientations: int = 9
    pixels_per_cell: int = 8
    cells_per_block: int = 2
    block_norm: str = "L2-Hys"
    global_l2: bool = False

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> HOGConfig:
        return cls(
            resize_hw=tuple(int(x) for x in cfg.get("resize_hw", (128, 64))),
            orientations=int(cfg.get("orientations", 9)),
            pixels_per_cell=int(cfg.get("pixels_per_cell", 8)),
            cells_per_block=int(cfg.get("cells_per_block", 2)),
            block_norm=str(cfg.get("block_norm", "L2-Hys")),
            global_l2=bool(cfg.get("global_l2", False)),
        )


def expected_dim(cfg: HOGConfig) -> int:
    h, w = cfg.resize_hw
    cy, cx = h // cfg.pixels_per_cell, w // cfg.pixels_per_cell
    by, bx = cy - cfg.cells_per_block + 1, cx - cfg.cells_per_block + 1
    return by * bx * cfg.cells_per_block**2 * cfg.orientations


def prepare_hog_input(image: np.ndarray, cfg: HOGConfig) -> np.ndarray:
    if image.dtype != np.uint8 or image.ndim != 2:
        raise TypeError("HOG input must be a 2-D uint8 grayscale image")
    h, w = cfg.resize_hw
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def hog_descriptor(image: np.ndarray, cfg: HOGConfig, visualize: bool = False):
    """Return the HOG vector (float32), and the HOG visualisation image if requested."""
    x = prepare_hog_input(image, cfg)
    result = hog(
        x,
        orientations=cfg.orientations,
        pixels_per_cell=(cfg.pixels_per_cell, cfg.pixels_per_cell),
        cells_per_block=(cfg.cells_per_block, cfg.cells_per_block),
        block_norm=cfg.block_norm,
        visualize=visualize,
        feature_vector=True,
        channel_axis=None,
    )
    vec, vis = result if visualize else (result, None)
    vec = np.asarray(vec, dtype=np.float32)
    if cfg.global_l2:
        vec = vec / np.sqrt(np.sum(vec**2) + 1e-12)
    if vec.shape != (expected_dim(cfg),):
        raise ValueError(f"HOG dim {vec.shape} != expected {expected_dim(cfg)}")
    if not np.all(np.isfinite(vec)):
        raise ValueError("HOG descriptor contains non-finite values")
    return (vec, vis) if visualize else vec


def hog_matrix(images: list[np.ndarray], cfg: HOGConfig) -> np.ndarray:
    return np.stack([hog_descriptor(img, cfg) for img in images]).astype(np.float32)
