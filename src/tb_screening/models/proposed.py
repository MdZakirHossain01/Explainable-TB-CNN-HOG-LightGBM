"""The proposed screening model and its frozen, hash-verified bundle.

Proposed pipeline (paper Figs. 2-3): preprocessed radiograph -> [CNN pre-logits embedding ||
HOG descriptor] -> LightGBM -> optional isotonic calibration -> fixed validation-chosen threshold.
Grad-CAM runs on the CNN branch only and never influences the prediction.

The same frozen bundle format serves all six variants; they differ only in feature sources.
A bundle is only usable once ``frozen.json`` exists and every file hash matches it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tb_screening.evaluation.calibration import IsotonicCalibrator
from tb_screening.models.lightgbm_head import load_booster, predict_raw, sigmoid
from tb_screening.reproducibility import read_json, sha256_file

FEATURE_SOURCES = {
    "fusion": ("cnn", "hog"),
    "hog": ("hog",),
    "convnextv2": ("cnn",),
    "nfnet_f0": ("cnn",),
    "edgenext_small": ("cnn",),
    "inceptionv3": ("cnn",),
}
BUNDLE_FILES = ("booster.txt", "calibrator.json", "threshold.json")


class FrozenModelError(RuntimeError):
    """Raised when a model bundle is not frozen or its files changed after freezing."""


def cnn_for(model_id: str, fusion_cnn: str) -> str | None:
    if model_id == "fusion":
        return fusion_cnn
    return model_id if "cnn" in FEATURE_SOURCES[model_id] else None


@dataclass
class FrozenScreeningModel:
    model_id: str
    booster: Any
    calibrator: IsotonicCalibrator | None
    threshold: float
    meta: dict[str, Any]

    @classmethod
    def load(cls, bundle_dir: Path) -> FrozenScreeningModel:
        frozen_path = bundle_dir / "frozen.json"
        if not frozen_path.is_file():
            raise FrozenModelError(f"{bundle_dir.name}: not frozen (frozen.json missing)")
        meta = read_json(frozen_path)
        for name in BUNDLE_FILES:
            path = bundle_dir / name
            if not path.is_file():
                raise FrozenModelError(f"{bundle_dir.name}: missing {name}")
            if sha256_file(path) != meta["file_sha256"][name]:
                raise FrozenModelError(f"{bundle_dir.name}: {name} changed after freezing")
        calib = read_json(bundle_dir / "calibrator.json")
        calibrator = IsotonicCalibrator.from_json(calib) if calib.get("method") != "none" else None
        threshold = float(read_json(bundle_dir / "threshold.json")["threshold"])
        return cls(
            meta["model_id"], load_booster(bundle_dir / "booster.txt"), calibrator, threshold, meta
        )

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        raw_score = predict_raw(self.booster, x)
        raw_prob = sigmoid(raw_score)
        cal = self.calibrator.transform(raw_prob) if self.calibrator else raw_prob
        return {
            "raw_score": raw_score,
            "raw_prob": raw_prob,
            "calibrated_prob": cal,
            "prediction": (cal >= self.threshold).astype(int),
        }
