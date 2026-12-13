"""Data integrity: manifest, duplicates, splitting, leakage assertions, augmentation lineage."""

import numpy as np
import pandas as pd
import pytest

from tb_screening.data.download import DownloadError, ensure_dataset, safe_extract
from tb_screening.data.duplicates import DuplicateAuditError, assign_duplicate_groups
from tb_screening.data.io import ImageReadError, read_grayscale, write_png
from tb_screening.data.manifest import ManifestError, scan_dataset, validate_manifest
from tb_screening.data.split import (
    LeakageError,
    SplitInfeasibleError,
    assert_no_leakage,
    assign_folds,
    audit_supplied_split,
    make_leakage_safe_split,
    paper_split_feasibility,
    plan_augmentation,
    split_counts,
)
from tests.conftest import make_manifest

SPLIT_CFG = {
    "test": {"mode": "fraction", "fraction": 0.25},
    "val_fraction": 0.2,
    "calib_fraction": 0.2,
    "n_folds": 3,
}
CLASS_DIRS = {"Normal": 0, "Tuberculosis": 1}


def test_scan_finds_images_hashes_and_excludes_corrupt(synthetic_dir, tmp_path):
    manifest, excluded, thumbs = scan_dataset(synthetic_dir, CLASS_DIRS, [".png"])
    assert len(manifest) == 50  # 24 + 24 + one exact + one near duplicate
    assert set(manifest.label) == {0, 1}
    assert manifest.sha256.str.len().eq(64).all()
    assert set(thumbs) == set(manifest.sample_id)
    assert excluded.empty
    bad = tmp_path / "d" / "Normal"
    bad.mkdir(parents=True)
    (bad / "broken.png").write_bytes(b"not an image")
    write_png(bad / "ok.png", np.full((16, 16), 9, np.uint8))
    m2, ex2, _ = scan_dataset(tmp_path / "d", CLASS_DIRS, [".png"])
    assert len(m2) == 1 and len(ex2) == 1


def test_scan_requires_class_folders(tmp_path):
    with pytest.raises(ManifestError):
        scan_dataset(tmp_path, CLASS_DIRS, [".png"])


def test_duplicates_grouped_and_reported(synthetic_dir):
    manifest, _, thumbs = scan_dataset(synthetic_dir, CLASS_DIRS, [".png"])
    grouped, pairs = assign_duplicate_groups(manifest, 20, thumbs, 0.98, 50)
    g = grouped.set_index("sample_id").duplicate_group
    assert g["orig:Normal/Normal-1.png"] == g["orig:Normal/Normal-dup.png"]
    assert g["orig:Tuberculosis/Tuberculosis-1.png"] == g["orig:Tuberculosis/Tuberculosis-near.png"]
    assert {"exact", "near"} <= set(pairs.kind)
    assert not grouped.label_conflict.any()
    unconfirmed, pairs2 = assign_duplicate_groups(manifest, 20)
    assert "near" not in set(pairs2.kind)


def test_duplicate_group_size_guard(synthetic_dir):
    manifest, _, thumbs = scan_dataset(synthetic_dir, CLASS_DIRS, [".png"])
    with pytest.raises(DuplicateAuditError):
        assign_duplicate_groups(manifest, 256, thumbs, -1.0, 5)


def test_label_conflict_flagged():
    df = make_manifest(2)
    df["dhash"] = "0" * 64
    df.loc[[0, 2], "sha256"] = "same"
    out, _ = assign_duplicate_groups(df, 0)
    assert out.label_conflict.sum() == 2


def test_leakage_safe_split_is_group_disjoint_and_stratified(toy_manifest):
    df = make_manifest(30, group_size=3)
    split = make_leakage_safe_split(df, SPLIT_CFG, seed=1)
    assert set(split.split) == {"train", "val", "calib", "test"}
    per_group = split.groupby("duplicate_group").split.nunique()
    assert (per_group == 1).all()
    test = split[split.split == "test"]
    assert test.label.value_counts().min() > 0
    assert_no_leakage(split)
    again = make_leakage_safe_split(df, SPLIT_CFG, seed=1)
    assert again.split.tolist() == split.split.tolist()


def test_counts_mode_infeasible_raises(toy_manifest):
    cfg = {**SPLIT_CFG, "test": {"mode": "counts", "counts": {"Normal": 700, "Tuberculosis": 700}}}
    with pytest.raises(SplitInfeasibleError):
        make_leakage_safe_split(toy_manifest, cfg, seed=0)


def test_counts_mode_feasible(toy_manifest):
    cfg = {**SPLIT_CFG, "test": {"mode": "counts", "counts": {"Normal": 5, "Tuberculosis": 4}}}
    split = make_leakage_safe_split(toy_manifest, cfg, seed=0)
    assert split[split.split == "test"].label.value_counts().to_dict() == {0: 5, 1: 4}


def test_augmentation_only_in_train_and_balances(toy_manifest):
    df = toy_manifest[~((toy_manifest.label == 1) & (toy_manifest.index % 2 == 0))]
    split = assign_folds(make_leakage_safe_split(df, SPLIT_CFG, seed=2), 3, seed=2)
    full = plan_augmentation(split, None, seed=2)
    train = full[full.split == "train"]
    assert train.label.value_counts().nunique() == 1
    aug = full[full.is_augmented]
    assert (aug.split == "train").all()
    parents = full.set_index("sample_id")
    assert (aug.parent_id.map(parents.split) == "train").all()
    assert (aug.parent_id.map(parents.duplicate_group).values == aug.duplicate_group.values).all()
    assert aug.transform_seed.notna().all()
    assert_no_leakage(full)
    counts = split_counts(full)
    assert "augmented" in set(counts.kind)


@pytest.mark.parametrize("mutation", ["aug_in_test", "shared_group", "shared_sha", "child_split"])
def test_leakage_assertions(toy_manifest, mutation):
    split = make_leakage_safe_split(toy_manifest, SPLIT_CFG, seed=3)
    full = plan_augmentation(split, 30, seed=3)
    test_idx = full.index[(full.split == "test") & ~full.is_augmented][0]
    train_idx = full.index[(full.split == "train") & ~full.is_augmented][0]
    if mutation == "aug_in_test":
        full.loc[full.index[full.is_augmented][0], "split"] = "test"
    elif mutation == "shared_group":
        full.loc[test_idx, "duplicate_group"] = full.loc[train_idx, "duplicate_group"]
    elif mutation == "shared_sha":
        full.loc[test_idx, "sha256"] = full.loc[train_idx, "sha256"]
    else:
        child = full.index[full.is_augmented][0]
        parent = full.index[full.sample_id == full.loc[child, "parent_id"]][0]
        full.loc[parent, "split"] = "val"
        full.loc[full.parent_id == full.loc[parent, "sample_id"], "split"] = "train"
    with pytest.raises(LeakageError):
        assert_no_leakage(full)


def test_folds_are_group_safe():
    df = make_manifest(15, group_size=2)
    split = assign_folds(make_leakage_safe_split(df, SPLIT_CFG, seed=4), 3, seed=4)
    train = split[split.split == "train"]
    assert (train.fold >= 0).all()
    assert (train.groupby("duplicate_group").fold.nunique() == 1).all()


def test_paper_feasibility_and_supplied_split(toy_manifest):
    feas = paper_split_feasibility({"Normal": 3500, "Tuberculosis": 700})
    assert feas["originals_required_by_paper"] == {"Normal": 3010, "TB": 1190}
    assert feas["feasible"] is False
    assert feas["original_only_validation_feasible"] is False
    split = make_leakage_safe_split(toy_manifest, SPLIT_CFG, seed=0)
    assert audit_supplied_split(split)["contaminated"] is False
    bad = split.copy()
    bad.loc[bad.index[0], "duplicate_group"] = bad.loc[
        bad.index[bad.split != bad.split.iloc[0]][0], "duplicate_group"
    ]
    assert audit_supplied_split(bad)["contaminated"] is True


def test_validate_manifest_errors(toy_manifest):
    validate_manifest(toy_manifest)
    with pytest.raises(ManifestError):
        validate_manifest(toy_manifest.drop(columns="sha256"))
    dup = pd.concat([toy_manifest, toy_manifest.iloc[:1]])
    with pytest.raises(ManifestError):
        validate_manifest(dup)


def test_io_roundtrip_and_errors(tmp_path):
    img = (np.arange(64 * 64) % 256).astype(np.uint8).reshape(64, 64)
    write_png(tmp_path / "ü" / "x.png", img)
    assert np.array_equal(read_grayscale(tmp_path / "ü" / "x.png"), img)
    with pytest.raises(TypeError):
        write_png(tmp_path / "y.png", img.astype(np.float32))
    (tmp_path / "empty.png").write_bytes(b"")
    with pytest.raises(ImageReadError):
        read_grayscale(tmp_path / "empty.png")


def test_safe_extract_blocks_traversal(tmp_path):
    import zipfile

    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("TB/Normal/a.png", b"x")
        zf.writestr("TB/run.exe", b"x")
    out = safe_extract(archive, tmp_path / "out")
    assert [p.name for p in out] == ["a.png"]
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.png", b"x")
    with pytest.raises(DownloadError):
        safe_extract(evil, tmp_path / "out2")


def test_ensure_dataset_without_data_or_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    with pytest.raises(DownloadError):
        ensure_dataset(tmp_path / "none", download=False)
    with pytest.raises(DownloadError, match="credentials"):
        ensure_dataset(tmp_path / "none", download=True)
