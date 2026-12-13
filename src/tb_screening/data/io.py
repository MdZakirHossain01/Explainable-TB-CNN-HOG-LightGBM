"""Unicode-safe image reading and writing (OpenCV cannot open non-ASCII paths on Windows)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tb_screening.reproducibility import atomic_write_bytes


class ImageReadError(OSError):
    """Raised when a file cannot be decoded as an image."""


def read_grayscale(path: str | Path) -> np.ndarray:
    """Decode any supported image file to a 2-D uint8 grayscale array."""
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise ImageReadError(f"cannot read {Path(path).name}: {exc}") from exc
    if buffer.size == 0:
        raise ImageReadError(f"empty file: {Path(path).name}")
    image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2 or min(image.shape) < 8:
        raise ImageReadError(f"undecodable or degenerate image: {Path(path).name}")
    return image


def write_png(path: str | Path, image: np.ndarray) -> Path:
    if image.dtype != np.uint8:
        raise TypeError(f"write_png expects uint8, got {image.dtype}")
    ok, encoded = cv2.imencode(".png", image)
    if not ok:  # pragma: no cover - cv2 only fails on invalid arrays
        raise OSError(f"PNG encoding failed for {path}")
    return atomic_write_bytes(path, encoded.tobytes())
