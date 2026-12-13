"""Paired comparisons on predictions for the *same* held-out images.

* exact McNemar test on discordant correctness counts;
* DeLong test for correlated AUROCs (fast algorithm of Sun & Xu, 2014);
* Holm step-down correction across the planned fusion-vs-baseline family.

These require aligned per-image predictions. They are never computed from aggregate confusion
tables or inferred from overlapping confidence intervals.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest, norm


class AlignmentError(ValueError):
    """Raised when two prediction vectors do not refer to the same samples."""


def check_aligned(ids_a: list[str], ids_b: list[str]) -> None:
    if list(ids_a) != list(ids_b):
        raise AlignmentError("paired tests need identical sample ids in identical order")


def mcnemar_exact(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y).astype(int)
    correct_a = np.asarray(pred_a).astype(int) == y
    correct_b = np.asarray(pred_b).astype(int) == y
    b = int((correct_a & ~correct_b).sum())  # A right, B wrong
    c = int((~correct_a & correct_b).sum())  # A wrong, B right
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return {"a_only_correct": b, "b_only_correct": c, "discordant": b + c, "p_value": p}


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def _fast_delong(scores: np.ndarray, n_pos: int) -> tuple[np.ndarray, np.ndarray]:
    """scores: (k, n) with positives first. Returns (aucs, covariance)."""
    m, n = n_pos, scores.shape[1] - n_pos
    pos, neg = scores[:, :m], scores[:, m:]
    k = scores.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(scores[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_test(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("DeLong requires both classes")
    order = np.argsort(-y, kind="mergesort")
    scores = np.vstack([np.asarray(p_a, float)[order], np.asarray(p_b, float)[order]])
    aucs, cov = _fast_delong(scores, int(y.sum()))
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    diff = float(aucs[0] - aucs[1])
    if var <= 0:
        p, z = (1.0 if diff == 0 else 0.0), None
    else:
        z = diff / np.sqrt(var)
        p = float(2 * norm.sf(abs(z)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "difference": diff,
        "variance": var,
        "z": None if z is None else float(z),
        "p_value": p,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, monotone, capped at 1, in input order."""
    p = np.asarray(p_values, float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()
