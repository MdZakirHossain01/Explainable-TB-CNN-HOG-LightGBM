"""Held-out test prediction with frozen bundles only.

Refuses to run when a bundle is not frozen, when bundle files or feature tables changed after
freezing, when the manifest differs from the one the model was frozen against, or when the
resulting predictions do not cover every test image exactly once.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tb_screening.models.proposed import FrozenModelError, FrozenScreeningModel
from tb_screening.reproducibility import read_json, sha256_file
from tb_screening.training.fit import design_matrix, load_manifest


class IncompletePredictionsError(RuntimeError):
    """Raised when predictions are missing, duplicated or non-finite."""


def check_complete(preds: pd.DataFrame, expected_ids: list[str]) -> None:
    got = list(preds["sample_id"])
    if len(got) != len(set(got)):
        raise IncompletePredictionsError("duplicate sample_id in predictions")
    missing = set(expected_ids) - set(got)
    if missing:
        raise IncompletePredictionsError(f"{len(missing)} test images lack predictions")
    if not np.all(np.isfinite(preds[["raw_score", "raw_prob", "calibrated_prob"]].to_numpy())):
        raise IncompletePredictionsError("non-finite scores in predictions")


def predict_test(run_dir: Path, model_id: str) -> pd.DataFrame:
    bundle = run_dir / "models" / model_id
    model = FrozenScreeningModel.load(bundle)
    meta = model.meta
    manifest_path = run_dir / "manifests" / "manifest.csv"
    if sha256_file(manifest_path) != meta["manifest_sha256"]:
        raise FrozenModelError(f"{model_id}: manifest changed since the model was frozen")
    for name, digest in meta["feature_tables"].items():
        sidecar = read_json((run_dir / "features" / name).with_suffix(".json"))
        if sidecar["sha256"] != digest:
            raise FrozenModelError(f"{model_id}: feature table {name} changed since freezing")
    manifest = load_manifest(run_dir)
    test = manifest[manifest.split == "test"].sort_values("sample_id")
    if test.is_augmented.any():
        raise FrozenModelError("test split contains augmented images")
    x = design_matrix(
        run_dir, model_id, meta.get("fusion_cnn") or "convnextv2", list(test.sample_id)
    )
    out = model.predict(x)
    preds = pd.DataFrame(
        {
            "sample_id": test.sample_id.to_numpy(),
            "true_label": test.label.to_numpy(),
            **out,
            "threshold": model.threshold,
            "model_id": model_id,
            "run_id": run_dir.name,
            "split": "test",
        }
    )
    check_complete(preds, list(test.sample_id))
    preds.to_csv(run_dir / "predictions" / f"{model_id}_test.csv", index=False)
    return preds


def predict_all(run_dir: Path, models: list[str]) -> pd.DataFrame:
    frames = [predict_test(run_dir, m) for m in models]
    long = pd.concat(frames, ignore_index=True)
    long.to_csv(run_dir / "predictions" / "test_predictions.csv", index=False)
    return long
