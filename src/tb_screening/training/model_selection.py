"""Reproducible LightGBM hyperparameter search with an identical budget for every variant.

``holdout_val``: fit on train, early-stop and score on the validation split (out-of-sample for
the CNN, which never trains on validation images).
``cv``: stratified group k-fold over training rows (fold ids come from the manifest, so augmented
children stay with their parent). Training-split CNN features are in-sample for the CNN, which
makes CV scores optimistic; this is why holdout is the default.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from tb_screening.models.lightgbm_head import (
    build_params,
    fit_booster,
    sample_trial,
    scale_pos_weight,
)


def _score(history: dict[str, Any], best_iteration: int) -> float:
    curve = history["valid"]["binary_logloss"]
    index = (best_iteration or len(curve)) - 1
    return float(curve[index])


def search_lightgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    folds: np.ndarray,
    lgb_cfg: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return (best trial, table of all trials). Lower validation log loss wins; ties -> first."""
    space = lgb_cfg["search"]["space"]
    n_trials = int(lgb_cfg["search"]["n_trials"])
    strategy = lgb_cfg["data_sample_strategy"]
    early = int(lgb_cfg["early_stopping_rounds"])
    rng = np.random.default_rng(seed)
    rows = []
    for trial_id in range(n_trials):
        trial = sample_trial(rng, space)
        if lgb_cfg["selection"] == "holdout_val":
            params, rounds = build_params(trial, strategy, seed, scale_pos_weight(y_train))
            booster, hist = fit_booster(x_train, y_train, x_val, y_val, params, rounds, early)
            score, best_iter = _score(hist, booster.best_iteration), booster.best_iteration
        else:
            scores, iters = [], []
            for fold in sorted(f for f in np.unique(folds) if f >= 0):
                tr, va = folds != fold, folds == fold
                params, rounds = build_params(trial, strategy, seed, scale_pos_weight(y_train[tr]))
                booster, hist = fit_booster(
                    x_train[tr], y_train[tr], x_train[va], y_train[va], params, rounds, early
                )
                scores.append(_score(hist, booster.best_iteration))
                iters.append(booster.best_iteration)
            score, best_iter = float(np.mean(scores)), int(np.median(iters))
        rows.append(
            {"trial": trial_id, **trial, "score_logloss": score, "best_iteration": int(best_iter)}
        )
    table = pd.DataFrame(rows)
    best = table.sort_values(["score_logloss", "trial"]).iloc[0].to_dict()
    return best, table
