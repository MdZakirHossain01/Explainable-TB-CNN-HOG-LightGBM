"""End-to-end CLI runs on SYNTHETIC images (CPU, no network, random-init backbones)."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from tb_screening.cli import main
from tb_screening.reproducibility import atomic_write_json, read_json


def _write_cfg(tmp_path: Path, repo_root: Path, **override) -> Path:
    cfg = {
        "extends": str(repo_root / "configs" / "smoke.yaml"),
        "run": {"name": "itest", "output_root": str(tmp_path / "out")},
        "data": {"synthetic": {"n_per_class": 24, "size": 64, "seed": 5}},
        "preprocess": {"image_size": 64, "denoise": {"method": "none"}},
        "cnn": {"input_size": 64},
        "models": ["fusion", "hog"],
        "stats": {"bootstrap_resamples": 20},
    }
    cfg.update(override)
    path = tmp_path / "itest.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_audit_paper_cli(tmp_path):
    out = tmp_path / "audit"
    assert main(["audit-paper", "--out", str(out)]) == 0
    for name in (
        "audit_report.md",
        "paper_audit.json",
        "main.tex",
        "artifact_manifest.json",
        "tables/audit_attainability.tex",
        "figures/audit_table2_minus_counts.png",
        "figures/published_confusion_fusion.svg",
    ):
        assert (out / name).exists(), name
    assert (
        read_json(out / "artifact_manifest.json")["source_type"] == "derived_from_published_counts"
    )
    assert "15 of 18" in (out / "audit_report.md").read_text(encoding="utf-8")


@pytest.mark.slow
def test_full_pipeline_and_guards(tmp_path, repo_root):
    cfg_path = _write_cfg(tmp_path, repo_root)
    run_dir = tmp_path / "run"
    assert main(["prepare-data", "--config", str(cfg_path), "--run-dir", str(run_dir)]) == 0
    # evaluate before training must refuse
    assert main(["evaluate", "--run-dir", str(run_dir)]) == 2
    assert main(["train", "--config", str(cfg_path), "--run-dir", str(run_dir)]) == 0
    # training again is resume-safe (no refit)
    frozen = read_json(run_dir / "models" / "fusion" / "frozen.json")
    assert main(["train", "--config", str(cfg_path), "--run-dir", str(run_dir)]) == 0
    assert read_json(run_dir / "models" / "fusion" / "frozen.json") == frozen
    assert main(["evaluate", "--run-dir", str(run_dir)]) == 0
    assert main(["figures", "--run-dir", str(run_dir)]) == 0
    assert main(["report", "--run-dir", str(run_dir)]) == 0

    preds = pd.read_csv(run_dir / "predictions" / "test_predictions.csv")
    manifest = pd.read_csv(run_dir / "manifests" / "manifest.csv")
    test_ids = set(manifest[manifest.split == "test"].sample_id)
    for _, df in preds.groupby("model_id"):
        assert set(df.sample_id) == test_ids
    assert not manifest[manifest.split != "train"].is_augmented.any()
    metrics = read_json(run_dir / "reports" / "metrics.json")
    assert metrics["source_type"] == "synthetic_test"
    assert metrics["paired"][0]["mcnemar"]["p_holm"] is not None
    for f in (
        "figures/roc_all_models.png",
        "figures/gradcam_montage.png",
        "figures/boosting_curves_hog.png",
        "figures/cnn_curves_convnextv2.png",
        "tables/table2_three_way.tex",
        "reports/run_report.md",
        "main.tex",
        "artifact_manifest.json",
        "checkpoints/convnextv2/model.safetensors",
    ):
        assert (run_dir / f).exists(), f
    report = (run_dir / "reports" / "run_report.md").read_text(encoding="utf-8")
    assert "SYNTHETIC TEST DATA" in report

    # tampering with a frozen file must block evaluation
    thr = run_dir / "models" / "hog" / "threshold.json"
    atomic_write_json(thr, {**read_json(thr), "threshold": 0.01})
    assert main(["evaluate", "--run-dir", str(run_dir)]) == 2


def test_paper_reconstruction_without_manifest_is_unrecoverable(tmp_path, repo_root):
    path = _write_cfg(
        tmp_path,
        repo_root,
        split={
            "mode": "paper_reconstruction",
            "test": {"mode": "counts", "counts": {"Normal": 5, "Tuberculosis": 5}},
        },
    )
    run_dir = tmp_path / "paper"
    assert main(["prepare-data", "--config", str(path), "--run-dir", str(run_dir)]) == 2
    status = read_json(run_dir / "manifests" / "data_status.json")
    assert status["paper_split"].startswith("UNRECOVERABLE")
    assert status["paper_split_feasibility"]["feasible"] is False


def test_cli_rejects_bad_inputs(tmp_path, repo_root):
    assert main(["prepare-data", "--config", str(tmp_path / "missing.yaml")]) == 2
    assert main(["evaluate", "--run-dir", str(tmp_path)]) == 2
    cfg = _write_cfg(tmp_path, repo_root)
    assert (
        main(
            ["train", "--config", str(cfg), "--models", "resnet", "--run-dir", str(tmp_path / "r")]
        )
        == 2
    )
    with pytest.raises(SystemExit):
        main(["--help"])
