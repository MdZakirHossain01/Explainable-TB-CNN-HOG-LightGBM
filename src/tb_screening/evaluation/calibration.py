"""Isotonic probability calibration fitted on held-out development predictions only.

Serialised as JSON breakpoints (no pickle), applied by monotone linear interpolation with clipping,
which matches scikit-learn's ``IsotonicRegression(out_of_bounds='clip')``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression


@dataclass
class IsotonicCalibrator:
    x: np.ndarray
    y: np.ndarray

    @classmethod
    def fit(cls, raw_prob: np.ndarray, labels: np.ndarray) -> IsotonicCalibrator:
        raw_prob, labels = np.asarray(raw_prob, float), np.asarray(labels, float)
        if len(np.unique(labels)) < 2:
            raise ValueError("calibration data must contain both classes")
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True)
        iso.fit(raw_prob, labels)
        return cls(np.asarray(iso.X_thresholds_, float), np.asarray(iso.y_thresholds_, float))

    def transform(self, raw_prob: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(raw_prob, float), self.x, self.y)

    def to_json(self) -> dict[str, Any]:
        return {"method": "isotonic", "x": self.x.tolist(), "y": self.y.tolist()}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> IsotonicCalibrator:
        x, y = np.asarray(data["x"], float), np.asarray(data["y"], float)
        if x.shape != y.shape or np.any(np.diff(x) < 0) or np.any(np.diff(y) < -1e-12):
            raise ValueError("invalid isotonic calibrator: breakpoints must be monotone")
        return cls(x, y)


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bins == b
        rows.append(
            {
                "bin": b,
                "low": b / n_bins,
                "high": (b + 1) / n_bins,
                "count": int(mask.sum()),
                "mean_predicted": float(p[mask].mean()) if mask.any() else None,
                "observed_rate": float(y[mask].mean()) if mask.any() else None,
            }
        )
    return rows
