"""Heat-map overlays with fixed colormap and fixed [0, 1] scaling across all models."""

from __future__ import annotations

import cv2
import matplotlib
import numpy as np


def overlay(
    gray: np.ndarray, heat: np.ndarray, alpha: float = 0.4, cmap: str = "jet"
) -> np.ndarray:
    """Blend a [0, 1] heat map over a uint8 grayscale image; returns float RGB in [0, 1]."""
    if gray.dtype != np.uint8:
        raise TypeError("overlay expects a uint8 grayscale image")
    if heat.shape != gray.shape:
        heat = cv2.resize(heat.astype(np.float32), gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    heat = np.clip(np.nan_to_num(heat), 0.0, 1.0)
    rgb = np.repeat((gray.astype(np.float32) / 255.0)[..., None], 3, axis=2)
    colored = matplotlib.colormaps[cmap](heat)[..., :3]
    return np.clip((1 - alpha) * rgb + alpha * colored, 0.0, 1.0)
