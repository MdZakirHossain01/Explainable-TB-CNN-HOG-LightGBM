"""Post-hoc descriptive analyses of a frozen run.

Nothing here changes a frozen bundle or the primary operating point. Two questions are answered:

1. How much does each feature group contribute to a fused LightGBM model? (share of split gain
   and split count per contiguous block of columns, in the order the design matrix was built.)
2. What would the confusion counts be at a fixed, pre-specified cutoff of 0.5 on the calibrated
   probability? This is a secondary, descriptive view: the cutoff is not tuned on the test set,
   and the primary operating point remains the frozen threshold chosen on the calibration split.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tb_screening.evaluation.metrics import Confusion, confusion_metrics

FIXED_CUTOFF = 0.5


def feature_group_share(
    gain: np.ndarray, split: np.ndarray, groups: Sequence[tuple[str, int]]
) -> dict[str, dict[str, float | int]]:
    """Share of total gain and split count for each contiguous column block."""
    gain, split = np.asarray(gain, dtype=float), np.asarray(split, dtype=float)
    if gain.shape != split.shape:
        raise ValueError("gain and split importances differ in shape")
    if sum(size for _, size in groups) != gain.size:
        raise ValueError(
            f"group sizes sum to {sum(s for _, s in groups)}, booster has {gain.size} features"
        )
    total_gain, total_split = gain.sum(), split.sum()
    out: dict[str, dict[str, float | int]] = {}
    start = 0
    for name, size in groups:
        g, s = gain[start : start + size], split[start : start + size]
        out[name] = {
            "n_features": int(size),
            "n_features_used": int((s > 0).sum()),
            "gain_share": float(g.sum() / total_gain) if total_gain > 0 else 0.0,
            "split_count": int(s.sum()),
            "split_share": float(s.sum() / total_split) if total_split > 0 else 0.0,
        }
        start += size
    return out


def fixed_cutoff_metrics(preds: pd.DataFrame, cutoff: float = FIXED_CUTOFF) -> dict[str, Any]:
    """Confusion metrics per model at ``calibrated_prob >= cutoff`` on the test split."""
    test = preds[preds["split"] == "test"] if "split" in preds.columns else preds
    out: dict[str, Any] = {}
    for model_id, frame in test.groupby("model_id", sort=True):
        y = frame["true_label"].to_numpy(int)
        y_hat = (frame["calibrated_prob"].to_numpy(float) >= cutoff).astype(int)
        out[str(model_id)] = confusion_metrics(Confusion.from_predictions(y, y_hat))
    return out


def fusion_group_share(run_dir: Path) -> dict[str, Any]:
    """Feature-group contribution for the frozen fusion booster of ``run_dir``."""
    import json

    import lightgbm as lgb

    from tb_screening.models.proposed import FEATURE_SOURCES, cnn_for
    from tb_screening.training.feature_cache import load_features

    meta = json.loads((run_dir / "models" / "fusion" / "frozen.json").read_text(encoding="utf-8"))
    fusion_cnn = meta["fusion_cnn"]
    groups: list[tuple[str, int]] = []
    for source in FEATURE_SOURCES["fusion"]:
        name = "hog.npz" if source == "hog" else f"cnn_{cnn_for('fusion', fusion_cnn)}.npz"
        _, matrix, _ = load_features(run_dir / "features" / name)
        label = "hog" if source == "hog" else f"cnn:{fusion_cnn}"
        groups.append((label, int(matrix.shape[1])))
    booster = lgb.Booster(model_file=str(run_dir / "models" / "fusion" / "booster.txt"))
    return {
        "fusion_cnn": fusion_cnn,
        "groups": feature_group_share(
            booster.feature_importance("gain"), booster.feature_importance("split"), groups
        ),
    }
