"""Feature tables saved as ``.npz`` (ids + float32 matrix, no pickle) with a JSON sidecar."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np

from tb_screening.reproducibility import (
    atomic_write_bytes,
    atomic_write_json,
    read_json,
    sha256_file,
)


class FeatureCacheError(RuntimeError):
    """Raised when a feature file is missing or its hash differs from the sidecar."""


def save_features(path: Path, ids: list[str], matrix: np.ndarray, meta: dict[str, Any]) -> str:
    if len(ids) != matrix.shape[0]:
        raise ValueError("ids and matrix rows differ")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids in feature table")
    buffer = io.BytesIO()
    np.savez(buffer, ids=np.asarray(ids, dtype=str), X=np.asarray(matrix, dtype=np.float32))
    atomic_write_bytes(path, buffer.getvalue())
    digest = sha256_file(path)
    atomic_write_json(
        path.with_suffix(".json"), {**meta, "sha256": digest, "shape": list(matrix.shape)}
    )
    return digest


def load_features(path: Path) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    sidecar = path.with_suffix(".json")
    if not path.is_file() or not sidecar.is_file():
        raise FeatureCacheError(f"missing feature table {path.name}")
    meta = read_json(sidecar)
    if sha256_file(path) != meta["sha256"]:
        raise FeatureCacheError(f"{path.name} does not match its recorded hash")
    with np.load(path, allow_pickle=False) as data:
        ids = [str(x) for x in data["ids"]]
        matrix = data["X"].astype(np.float32)
    return ids, matrix, meta
