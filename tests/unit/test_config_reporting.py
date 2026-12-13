"""Config validation, reproducibility helpers, LaTeX escaping, provenance and explainability."""

import json

import numpy as np
import pandas as pd
import pytest

from tb_screening.config import (
    ConfigError,
    config_hash,
    deep_merge,
    load_config,
    load_model_config,
    models_needing_cnn,
    public_config,
    validate_config,
)
from tb_screening.explainability.error_analysis import (
    discordant_cases,
    error_table,
    select_exemplars,
)
from tb_screening.explainability.hog_visualization import hog_energy_map
from tb_screening.explainability.overlay import overlay
from tb_screening.features.hog import HOGConfig
from tb_screening.reporting.latex import escape, to_latex, write_table
from tb_screening.reporting.provenance import build_manifest, write_manifest
from tb_screening.reproducibility import (
    atomic_write_json,
    environment_record,
    read_json,
    seed_everything,
    sha256_bytes,
)


def test_all_shipped_configs_validate(repo_root):
    for name in ("leakage_safe", "paper_reconstruction", "smoke"):
        cfg = load_config(repo_root / "configs" / f"{name}.yaml")
        for model_id in cfg["models"]:
            assert load_model_config(cfg, model_id)["id"] == model_id


@pytest.mark.parametrize(
    "patch,match",
    [
        ({"models": ["resnet"]}, "Unknown model"),
        ({"split": {"mode": "random"}}, "split.mode"),
        ({"split": {"test": {"mode": "fraction", "fraction": 1.5}}}, "fraction"),
        ({"split": {"test": {"mode": "counts", "counts": {}}}}, "counts"),
        ({"preprocess": {"denoise": {"method": "median"}}}, "denoise"),
        ({"lightgbm": {"data_sample_strategy": "dart"}}, "data_sample_strategy"),
        ({"threshold": {"target_specificity": 0}}, "target_specificity"),
        ({"hog": {"resize_hw": [8, 8]}}, "too small"),
        ({"fusion_cnn": "hog"}, "fusion_cnn"),
    ],
)
def test_invalid_configs_fail_with_message(smoke_cfg, patch, match):
    with pytest.raises(ConfigError, match=match):
        validate_config(deep_merge(smoke_cfg, patch))


def test_missing_section_and_file(smoke_cfg, tmp_path):
    cfg = dict(smoke_cfg)
    cfg.pop("hog")
    with pytest.raises(ConfigError, match="missing"):
        validate_config(cfg)
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")


def test_config_hash_ignores_local_paths(smoke_cfg):
    other = deep_merge(
        smoke_cfg, {"data": {"raw_dir": "/somewhere/else"}, "model_config_dir": "/x"}
    )
    assert config_hash(other) == config_hash(smoke_cfg)
    assert public_config(other)["data"]["raw_dir"] == "<local>"
    assert config_hash(deep_merge(smoke_cfg, {"run": {"seed": 99}})) != config_hash(smoke_cfg)


def test_models_needing_cnn(smoke_cfg):
    assert models_needing_cnn({**smoke_cfg, "models": ["fusion", "hog"]}) == ["convnextv2"]
    assert len(models_needing_cnn(smoke_cfg)) == 4


def test_reproducibility_helpers(tmp_path):
    seed_everything(5)
    a = np.random.rand(3)
    seed_everything(5)
    assert np.array_equal(a, np.random.rand(3))
    path = atomic_write_json(tmp_path / "x" / "a.json", {"b": 1})
    assert read_json(path) == {"b": 1}
    env = environment_record()
    assert env["python"] and "torch" in env["packages"]
    assert len(sha256_bytes(b"x")) == 64
    dumped = json.dumps(env)
    assert ":\\\\" not in dumped and "/home/" not in dumped and "/Users/" not in dumped


def test_latex_escaping_and_table(tmp_path):
    assert escape("a_b & 50%") == r"a\_b \& 50\%"
    df = pd.DataFrame({"model": ["HOG_only"], "acc": [0.98765], "ok": [True], "x": [None]})
    tex = to_latex(df, "Cap & title", "tab:x", digits=3, notes="n_1")
    assert r"\toprule" in tex and "0.988" in tex and r"HOG\_only" in tex and "--" in tex
    paths = write_table(df, tmp_path, "t", "c")
    assert {p.suffix for p in paths} == {".csv", ".json", ".tex"}


def test_provenance_manifest(tmp_path):
    (tmp_path / "tables").mkdir()
    (tmp_path / "tables" / "a.csv").write_text("x\n1\n")
    (tmp_path / "other.txt").write_text("skip")
    data = build_manifest(tmp_path, "synthetic_test", "cmd")
    assert [f["path"] for f in data["files"]] == ["tables/a.csv"]
    with pytest.raises(ValueError):
        build_manifest(tmp_path, "made_up", "cmd")
    assert write_manifest(tmp_path, "extension", "cmd").name == "artifact_manifest.json"


def test_overlay_and_hog_map(radiograph):
    heat = np.linspace(0, 1, 32 * 32).reshape(32, 32)
    out = overlay(radiograph, heat)
    assert out.shape == (*radiograph.shape, 3) and out.min() >= 0 and out.max() <= 1
    with pytest.raises(TypeError):
        overlay(radiograph.astype(float), heat)
    vis = hog_energy_map(radiograph, HOGConfig(), out_size=64)
    assert vis.shape == (64, 64) and vis.min() >= 0 and vis.max() <= 1


def test_error_analysis():
    preds = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c", "d"] * 2,
            "true_label": [0, 0, 1, 1] * 2,
            "prediction": [0, 1, 1, 0, 0, 0, 1, 1],
            "model_id": ["m1"] * 4 + ["m2"] * 4,
        }
    )
    picks = select_exemplars(preds, "m1")
    assert picks == {"TN": "a", "TP": "c", "FP": "b", "FN": "d"}
    assert set(error_table(preds).columns) >= {"TN", "TP"}
    disc = discordant_cases(preds, "m1", "m2")
    assert set(disc.sample_id) == {"b", "d"} and set(disc.correct_model) == {"m2"}


def test_model_dir_follows_extends_chain(tmp_path, repo_root):
    import yaml

    child = tmp_path / "child.yaml"
    child.write_text(yaml.safe_dump({"extends": str(repo_root / "configs" / "smoke.yaml")}))
    cfg = load_config(child)
    assert load_model_config(cfg, "convnextv2")["id"] == "convnextv2"


def test_markdown_table_keeps_counts_integer_and_marks_missing():
    from tb_screening.reporting.report import _md_table

    df = pd.DataFrame(
        {"partition": ["train", "calib"], "reported": [2640.0, np.nan], "acc": [0.9476, 0.5]}
    )
    text = _md_table(df, 4)
    assert "| train | 2640 | 0.9476 |" in text
    assert "| calib | — | 0.5000 |" in text
