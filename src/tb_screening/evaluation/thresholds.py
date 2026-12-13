"""Prespecified operating-point selection on development data.

Rule: among thresholds whose specificity on the selection data is >= ``target_specificity``,
choose the one with the highest sensitivity; ties go to the highest threshold (fewest referrals).
If no threshold meets the target, the threshold that maximises specificity is returned and the
shortfall is recorded. The threshold is frozen before any test prediction is made.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def select_threshold(y: np.ndarray, p: np.ndarray, target_specificity: float) -> dict[str, Any]:
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    if len(np.unique(y)) < 2:
        raise ValueError("threshold selection requires both classes")
    candidates = np.unique(np.concatenate([p, [np.nextafter(p.max(), np.inf)]]))
    pos, neg = (y == 1).sum(), (y == 0).sum()
    best: tuple[float, float, float] | None = None  # (sensitivity, threshold, specificity)
    fallback: tuple[float, float, float] | None = None  # (specificity, threshold, sensitivity)
    for t in candidates:
        pred = p >= t
        sens = float((pred & (y == 1)).sum() / pos)
        spec = float((~pred & (y == 0)).sum() / neg)
        if spec >= target_specificity and (best is None or (sens, t) > best[:2]):
            best = (sens, float(t), spec)
        if fallback is None or (spec, -t) > (fallback[0], -fallback[1]):
            fallback = (spec, float(t), sens)
    if best is not None:
        sens, thr, spec = best
        met = True
    else:
        spec, thr, sens = fallback  # type: ignore[misc]
        met = False
    return {
        "threshold": thr,
        "target_specificity": float(target_specificity),
        "selection_sensitivity": sens,
        "selection_specificity": spec,
        "target_met": met,
        "rule": "max sensitivity s.t. specificity >= target; ties -> highest threshold",
        "n_selection": int(len(y)),
    }
