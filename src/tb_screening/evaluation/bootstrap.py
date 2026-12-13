"""Paired, class-stratified (optionally cluster) bootstrap CIs for metric differences."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

MetricFn = Callable[[np.ndarray, np.ndarray, np.ndarray], float]


def _accuracy(y, _p, pred):
    return float((pred == y).mean())


def _sensitivity(y, _p, pred):
    return float((pred[y == 1] == 1).mean())


def _specificity(y, _p, pred):
    return float((pred[y == 0] == 0).mean())


def _auroc(y, p, _pred):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p))


def _ap(y, p, _pred):
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, p))


def _brier(y, p, _pred):
    return float(np.mean((p - y) ** 2))


METRICS: dict[str, MetricFn] = {
    "accuracy": _accuracy,
    "sensitivity": _sensitivity,
    "specificity": _specificity,
    "auroc": _auroc,
    "average_precision": _ap,
    "brier": _brier,
}


def _resample_indices(
    rng: np.random.Generator, y: np.ndarray, clusters: np.ndarray | None
) -> np.ndarray:
    parts = []
    for label in (0, 1):
        idx = np.flatnonzero(y == label)
        if clusters is None:
            parts.append(rng.choice(idx, size=len(idx), replace=True))
            continue
        ids = np.unique(clusters[idx])
        drawn = rng.choice(ids, size=len(ids), replace=True)
        parts.extend(idx[clusters[idx] == c] for c in drawn)
    return np.concatenate(parts)


def paired_bootstrap(
    y: np.ndarray,
    a: dict[str, np.ndarray],
    b: dict[str, np.ndarray],
    metrics: list[str],
    n_resamples: int,
    seed: int,
    confidence: float = 0.95,
    clusters: np.ndarray | None = None,
) -> dict[str, Any]:
    """CI of metric(A) - metric(B). ``a``/``b`` hold ``prob`` and ``pred`` arrays."""
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    draws = {m: [] for m in metrics}
    for _ in range(n_resamples):
        idx = _resample_indices(rng, y, clusters)
        yy = y[idx]
        for m in metrics:
            fn = METRICS[m]
            draws[m].append(
                fn(yy, a["prob"][idx], a["pred"][idx]) - fn(yy, b["prob"][idx], b["pred"][idx])
            )
    alpha = (1 - confidence) / 2
    for m in metrics:
        d = np.asarray(draws[m])
        point = METRICS[m](y, a["prob"], a["pred"]) - METRICS[m](y, b["prob"], b["pred"])
        out[m] = {
            "difference": float(point),
            "ci_low": float(np.quantile(d, alpha)),
            "ci_high": float(np.quantile(d, 1 - alpha)),
            "n_resamples": int(n_resamples),
        }
    return out
