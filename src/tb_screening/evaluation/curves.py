"""ROC and precision-recall curve points from persisted probabilities."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


def roc_points(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    fpr, tpr, thr = roc_curve(np.asarray(y).astype(int), np.asarray(p, float))
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thr.tolist()}


def pr_points(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    prec, rec, thr = precision_recall_curve(np.asarray(y).astype(int), np.asarray(p, float))
    return {"precision": prec.tolist(), "recall": rec.tolist(), "thresholds": thr.tolist()}


def operating_curve(y: np.ndarray, p: np.ndarray, n: int = 101) -> list[dict[str, float]]:
    """Sensitivity/specificity over a fixed threshold grid (exploratory; never re-selects)."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    pos, neg = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    rows = []
    for t in np.linspace(0, 1, n):
        pred = p >= t
        rows.append(
            {
                "threshold": float(t),
                "sensitivity": float((pred & (y == 1)).sum() / pos),
                "specificity": float((~pred & (y == 0)).sum() / neg),
                "referral_rate": float(pred.mean()),
            }
        )
    return rows
