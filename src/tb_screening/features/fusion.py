"""Late fusion by concatenation ``[cnn_embedding, hog_descriptor]`` aligned on sample ids.

No learned gating (paper Section 4.2 lists that as future work). Optional standardisation is fitted
on training rows only and serialised as JSON.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class FeatureAlignmentError(ValueError):
    """Raised when feature tables do not cover the same sample ids."""


def align(ids: list[str], matrix: np.ndarray, wanted: list[str]) -> np.ndarray:
    """Return rows of ``matrix`` reordered to ``wanted``; every id must be present exactly once."""
    if len(ids) != len(set(ids)):
        raise FeatureAlignmentError("duplicate ids in feature table")
    index = {sid: i for i, sid in enumerate(ids)}
    missing = [sid for sid in wanted if sid not in index]
    if missing:
        raise FeatureAlignmentError(f"{len(missing)} ids missing from features, e.g. {missing[:3]}")
    return matrix[[index[sid] for sid in wanted]]


def concat_features(wanted: list[str], tables: list[tuple[list[str], np.ndarray]]) -> np.ndarray:
    """Concatenate several (ids, matrix) tables column-wise in the order of ``wanted``."""
    if not tables:
        raise FeatureAlignmentError("no feature tables given")
    return np.concatenate([align(ids, m, wanted) for ids, m in tables], axis=1).astype(np.float32)


@dataclass
class TrainOnlyStandardizer:
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> TrainOnlyStandardizer:
        self.mean = x_train.mean(axis=0)
        std = x_train.std(axis=0)
        self.scale = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None:
            raise RuntimeError("standardizer not fitted")
        return ((x - self.mean) / self.scale).astype(np.float32)

    def to_json(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> TrainOnlyStandardizer:
        return cls(np.asarray(data["mean"]), np.asarray(data["scale"]))
