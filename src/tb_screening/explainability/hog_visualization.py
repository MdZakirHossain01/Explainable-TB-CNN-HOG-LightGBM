"""HOG orientation-energy visualisation for the HOG-only model.

This is NOT Grad-CAM: HOG has no gradient path to a class score. The map shows where oriented
gradient energy is strong (scikit-image's HOG rendering), which is what the HOG branch encodes.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage import exposure

from tb_screening.features.hog import HOGConfig, hog_descriptor


def hog_energy_map(image: np.ndarray, cfg: HOGConfig, out_size: int | None = None) -> np.ndarray:
    """Return the HOG rendering rescaled to [0, 1], resized to ``out_size`` (square) if given."""
    _, vis = hog_descriptor(image, cfg, visualize=True)
    vis = exposure.rescale_intensity(np.asarray(vis, float), out_range=(0.0, 1.0))
    if out_size:
        vis = cv2.resize(
            vis.astype(np.float32), (out_size, out_size), interpolation=cv2.INTER_LINEAR
        )
    return np.nan_to_num(vis).astype(np.float32)
