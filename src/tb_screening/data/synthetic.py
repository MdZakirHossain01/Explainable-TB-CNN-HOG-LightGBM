"""SYNTHETIC radiograph-like fixtures for tests and the CPU smoke pipeline.

These images are procedurally generated shapes and noise. They are not chest radiographs, carry
no clinical meaning, and every number produced from them is a software test result only.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from tb_screening.data.io import write_png

SYNTHETIC_NOTICE = (
    "SYNTHETIC TEST DATA - procedurally generated, not radiographs, no clinical meaning."
)


def synthetic_radiograph(rng: np.random.Generator, size: int, tb: bool) -> np.ndarray:
    """Two dark 'lung fields' on a brighter body with rib-like stripes; 'TB' adds bright
    upper-zone nodules and fine reticular texture."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    tilt = rng.uniform(-0.15, 0.15)
    img = (0.5 + rng.uniform(-0.08, 0.08) + 0.15 * (1 - np.abs(xx - 0.5) * 2)
           + tilt * (yy - 0.5))
    dx, dy = rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)
    for cx in (0.31, 0.69):
        ax_x, ax_y = rng.uniform(0.13, 0.19), rng.uniform(0.27, 0.36)
        lung = ((xx - cx - dx) / ax_x) ** 2 + ((yy - 0.52 - dy) / ax_y) ** 2 < 1.0
        img = np.where(lung, img - rng.uniform(0.22, 0.36), img)
    img = img + 0.05 * np.sin(yy * size * rng.uniform(0.3, 0.6) + rng.uniform(0, 6.28))
    field = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0),
                             size / 10)
    img = img + 0.6 * field / (np.abs(field).max() + 1e-6) * 0.15
    if tb:
        for _ in range(int(rng.integers(3, 7))):
            cx = rng.choice([0.31, 0.69]) + rng.uniform(-0.08, 0.08)
            cy = rng.uniform(0.25, 0.5)
            r = rng.uniform(0.02, 0.05)
            blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r**2)))
            img = img + 0.35 * blob
        img = img + 0.05 * np.sin(xx * size * 1.3) * np.sin(yy * size * 1.1) * (yy < 0.55)
    img = img + 0.04 * rng.standard_normal((size, size))
    img = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0)
    return np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)


def make_synthetic_dataset(
    root: str | Path, n_per_class: int, size: int, seed: int, with_duplicates: bool = True
) -> Path:
    """Write ``root/Normal`` and ``root/Tuberculosis`` PNGs; optionally plant one exact and one
    near duplicate so the duplicate audit is exercised."""
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    rng = np.random.default_rng(seed)
    for folder, tb in (("Normal", False), ("Tuberculosis", True)):
        for i in range(1, n_per_class + 1):
            write_png(root / folder / f"{folder}-{i}.png", synthetic_radiograph(rng, size, tb))
    if with_duplicates:
        shutil.copyfile(root / "Normal" / "Normal-1.png", root / "Normal" / "Normal-dup.png")
        from tb_screening.data.io import read_grayscale

        near = read_grayscale(root / "Tuberculosis" / "Tuberculosis-1.png").astype(np.int16) + 2
        write_png(
            root / "Tuberculosis" / "Tuberculosis-near.png",
            np.clip(near, 0, 255).astype(np.uint8),
        )
    (root / "SYNTHETIC_README.txt").write_text(SYNTHETIC_NOTICE + "\n", encoding="utf-8")
    return root
