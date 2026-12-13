"""Diagnostic metrics derived from confusion counts and from scores.

Undefined ratios (zero denominators) are returned as ``None`` with the reason in ``undefined``,
never as 0 or NaN. Percentages are not used internally; all values are fractions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from tb_screening.evaluation.wilson import wilson_interval


@dataclass(frozen=True)
class Confusion:
    tn: int
    fp: int
    fn: int
    tp: int

    @property
    def n(self) -> int:
        return self.tn + self.fp + self.fn + self.tp

    @classmethod
    def from_predictions(cls, y_true: np.ndarray, y_pred: np.ndarray) -> Confusion:
        y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred differ in shape")
        return cls(
            tn=int(((y_true == 0) & (y_pred == 0)).sum()),
            fp=int(((y_true == 0) & (y_pred == 1)).sum()),
            fn=int(((y_true == 1) & (y_pred == 0)).sum()),
            tp=int(((y_true == 1) & (y_pred == 1)).sum()),
        )


def _ratio(num: float, den: float, name: str, undefined: dict[str, str]) -> float | None:
    if den == 0:
        undefined[name] = "zero denominator"
        return None
    return num / den


def confusion_metrics(c: Confusion, confidence: float = 0.95) -> dict[str, Any]:
    """All count-based metrics plus Wilson CIs for accuracy, sensitivity and specificity."""
    und: dict[str, str] = {}
    pos, neg = c.tp + c.fn, c.tn + c.fp
    acc = _ratio(c.tp + c.tn, c.n, "accuracy", und)
    sens = _ratio(c.tp, pos, "sensitivity", und)
    spec = _ratio(c.tn, neg, "specificity", und)
    prec = _ratio(c.tp, c.tp + c.fp, "precision", und)
    npv = _ratio(c.tn, c.tn + c.fn, "npv", und)
    f1 = _ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn, "f1_positive", und)
    f1_neg = _ratio(2 * c.tn, 2 * c.tn + c.fn + c.fp, "f1_negative", und)
    out: dict[str, Any] = {
        "tn": c.tn,
        "fp": c.fp,
        "fn": c.fn,
        "tp": c.tp,
        "n": c.n,
        "n_positive": pos,
        "n_negative": neg,
        "accuracy": acc,
        "precision": prec,
        "sensitivity": sens,
        "specificity": spec,
        "npv": npv,
        "f1_positive": f1,
        "f1_macro": None if f1 is None or f1_neg is None else (f1 + f1_neg) / 2,
        "fpr": None if spec is None else 1 - spec,
        "fnr": None if sens is None else 1 - sens,
        "balanced_accuracy": None if sens is None or spec is None else (sens + spec) / 2,
    }
    if sens is None or spec is None:
        out["lr_positive"] = out["lr_negative"] = None
    else:
        out["lr_positive"] = _ratio(sens, 1 - spec, "lr_positive", und)
        out["lr_negative"] = _ratio(1 - sens, spec, "lr_negative", und)
    den = math.sqrt((c.tp + c.fp) * (c.tp + c.fn) * (c.tn + c.fp) * (c.tn + c.fn))
    out["mcc"] = _ratio(c.tp * c.tn - c.fp * c.fn, den, "mcc", und)
    for name, k, n in (
        ("accuracy", c.tp + c.tn, c.n),
        ("sensitivity", c.tp, pos),
        ("specificity", c.tn, neg),
    ):
        out[f"{name}_ci"] = list(wilson_interval(k, n, confidence)) if n > 0 else None
    out["undefined"] = und
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-width bins on [0, 1]; the last bin is closed on the right."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def score_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Threshold-free metrics; AUROC/AP are None when only one class is present."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    both = len(np.unique(y)) == 2
    return {
        "auroc": float(roc_auc_score(y, p)) if both else None,
        "average_precision": float(average_precision_score(y, p)) if both else None,
        "brier": brier_score(y, p),
        "ece": expected_calibration_error(y, p, n_bins),
        "ece_bins": n_bins,
    }
