"""Deterministic selection of exemplar and error cases from persisted predictions."""

from __future__ import annotations

import pandas as pd


def outcome(row: pd.Series) -> str:
    y, p = int(row["true_label"]), int(row["prediction"])
    return {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}[(y, p)]


def error_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, outcome) with counts; ids of errors kept for review."""
    df = predictions.copy()
    df["outcome"] = df.apply(outcome, axis=1)
    counts = df.groupby(["model_id", "outcome"]).size().unstack(fill_value=0).reset_index()
    return counts


def select_exemplars(predictions: pd.DataFrame, model_id: str) -> dict[str, str | None]:
    """First (by sample_id) correctly classified Normal and TB, plus first FP and FN."""
    df = predictions[predictions["model_id"] == model_id].sort_values("sample_id").copy()
    df["outcome"] = df.apply(outcome, axis=1)
    pick = {}
    for name in ("TN", "TP", "FP", "FN"):
        hit = df[df["outcome"] == name]
        pick[name] = None if hit.empty else str(hit.iloc[0]["sample_id"])
    return pick


def discordant_cases(predictions: pd.DataFrame, model_a: str, model_b: str) -> pd.DataFrame:
    """Images where exactly one of two models is correct (the McNemar discordant set)."""
    wide = predictions.pivot_table(
        index=["sample_id", "true_label"], columns="model_id", values="prediction"
    ).reset_index()
    a_ok = wide[model_a] == wide["true_label"]
    b_ok = wide[model_b] == wide["true_label"]
    out = wide[a_ok != b_ok][["sample_id", "true_label", model_a, model_b]].copy()
    out["correct_model"] = [model_a if ok else model_b for ok in a_ok[a_ok != b_ok]]
    return out
