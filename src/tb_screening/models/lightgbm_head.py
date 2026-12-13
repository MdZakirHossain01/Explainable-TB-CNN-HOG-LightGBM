"""LightGBM decision head (paper Section 2.5).

Binary logistic objective, histogram splits, leaf-wise growth with a depth cap, exclusive feature
bundling (on by default in LightGBM), inverse-frequency positive weight, early stopping.

The paper lists GOSS *and* bagging fractions. In LightGBM >= 4 these are mutually exclusive:
``data_sample_strategy='goss'`` requires bagging to be disabled. Both strategies are supported and
validated; the default is GOSS with bagging off, and the ambiguity is documented.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

PAPER_SPACE = {
    "num_boost_round": [300, 1200],
    "learning_rate": [0.05, 0.10],
    "max_depth": [8, 12],
    "num_leaves": [31, 63],
    "min_data_in_leaf": [40, 80],
    "feature_fraction": [0.7, 0.9],
    "bagging_fraction": [0.7, 0.9],
    "min_gain_to_split": [0.0, 0.1],
    "lambda_l2": [0.0, 5.0],
}
INT_KEYS = {"num_boost_round", "max_depth", "num_leaves", "min_data_in_leaf"}


class LightGBMConfigError(ValueError):
    """Raised for incompatible LightGBM settings."""


def validate_params(params: dict[str, Any]) -> None:
    strategy = params.get("data_sample_strategy", "bagging")
    bag_frac = float(params.get("bagging_fraction", 1.0))
    bag_freq = int(params.get("bagging_freq", 0))
    if strategy == "goss" and (bag_frac < 1.0 or bag_freq > 0):
        raise LightGBMConfigError(
            "GOSS cannot be combined with bagging: set bagging_fraction=1.0 and bagging_freq=0, "
            "or use data_sample_strategy='bagging'."
        )
    if strategy == "bagging" and bag_frac < 1.0 and bag_freq <= 0:
        raise LightGBMConfigError("bagging_fraction < 1 has no effect unless bagging_freq > 0.")
    depth, leaves = int(params.get("max_depth", -1)), int(params.get("num_leaves", 31))
    if depth > 0 and leaves > 2**depth:
        raise LightGBMConfigError(f"num_leaves={leaves} exceeds 2**max_depth={2**depth}.")
    if leaves < 2:
        raise LightGBMConfigError("num_leaves must be >= 2")


def scale_pos_weight(y: np.ndarray) -> float:
    """Inverse-frequency positive weight n_neg / n_pos (1.0 on balanced data)."""
    y = np.asarray(y)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("training labels must contain both classes")
    return n_neg / n_pos


def sample_trial(rng: np.random.Generator, space: dict[str, list[float]]) -> dict[str, Any]:
    trial: dict[str, Any] = {}
    for key, (low, high) in space.items():
        if key in INT_KEYS:
            trial[key] = int(rng.integers(int(low), int(high) + 1))
        else:
            trial[key] = float(rng.uniform(float(low), float(high)))
    return trial


def build_params(
    trial: dict[str, Any], strategy: str, seed: int, pos_weight: float, n_jobs: int = 0
) -> tuple[dict[str, Any], int]:
    """Translate a sampled trial into LightGBM params; return (params, num_boost_round)."""
    trial = {k: (int(round(float(v))) if k in INT_KEYS else float(v)) for k, v in trial.items()}
    rounds = int(trial.pop("num_boost_round", 500))
    bagging_fraction = trial.pop("bagging_fraction", 1.0)
    depth = int(trial.get("max_depth", -1))
    if depth > 0:
        trial["num_leaves"] = min(int(trial.get("num_leaves", 31)), 2**depth)
    params: dict[str, Any] = {
        "objective": "binary",
        "metric": ["binary_logloss", "auc"],
        "boosting_type": "gbdt",
        "data_sample_strategy": strategy,
        "enable_bundle": True,
        "max_bin": 255,
        "scale_pos_weight": float(pos_weight),
        "seed": int(seed),
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": int(n_jobs),
        "verbosity": -1,
        **trial,
    }
    if strategy == "bagging":
        params.update(bagging_fraction=float(bagging_fraction), bagging_freq=1)
    else:
        params.update(bagging_fraction=1.0, bagging_freq=0)
    validate_params(params)
    return params, rounds


def fit_booster(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    params: dict[str, Any],
    num_boost_round: int,
    early_stopping_rounds: int,
) -> tuple[lgb.Booster, dict[str, Any]]:
    """Train with early stopping on the validation set; return (booster, evaluation history)."""
    validate_params(params)
    train_set = lgb.Dataset(x_train, label=y_train, free_raw_data=True)
    valid_set = lgb.Dataset(x_valid, label=y_valid, reference=train_set, free_raw_data=True)
    history: dict[str, Any] = {}
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=[train_set, valid_set],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, first_metric_only=True, verbose=False),
            lgb.record_evaluation(history),
        ],
    )
    return booster, history


def save_booster(booster: lgb.Booster, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path), num_iteration=booster.best_iteration or None)
    return path


def load_booster(path: Path) -> lgb.Booster:
    return lgb.Booster(model_file=str(path))


def predict_raw(booster: lgb.Booster, x: np.ndarray) -> np.ndarray:
    """Margin (log-odds) scores F_T(x) of Eq. 4."""
    return np.asarray(booster.predict(x, raw_score=True), dtype=np.float64)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))
