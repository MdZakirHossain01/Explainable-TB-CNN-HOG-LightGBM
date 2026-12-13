"""Shared fixtures. All image data here is SYNTHETIC and carries no clinical meaning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tb_screening.config import load_config
from tb_screening.data.synthetic import make_synthetic_dataset, synthetic_radiograph

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO


@pytest.fixture()
def smoke_cfg() -> dict:
    return load_config(REPO / "configs" / "smoke.yaml")


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture()
def radiograph(rng) -> np.ndarray:
    return synthetic_radiograph(rng, 128, tb=True)


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("synthetic") / "data"
    return make_synthetic_dataset(root, n_per_class=24, size=96, seed=3)


def make_manifest(n_groups_per_class: int = 20, group_size: int = 1) -> pd.DataFrame:
    rows = []
    for label, name in ((0, "Normal"), (1, "Tuberculosis")):
        for g in range(n_groups_per_class):
            for k in range(group_size):
                sid = f"orig:{name}/{name}-{g}-{k}.png"
                rows.append(
                    {
                        "sample_id": sid,
                        "relative_path": sid[5:],
                        "sha256": f"{label}{g}{k}",
                        "dhash": "0" * 64,
                        "duplicate_group": f"{name}{g}",
                        "patient_id_if_available": None,
                        "source_if_available": None,
                        "label": label,
                        "label_name": name,
                        "split": None,
                        "fold": -1,
                        "is_augmented": False,
                        "parent_id": None,
                        "transform_seed": None,
                        "width": 64,
                        "height": 64,
                        "label_conflict": False,
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture()
def toy_manifest() -> pd.DataFrame:
    return make_manifest()
