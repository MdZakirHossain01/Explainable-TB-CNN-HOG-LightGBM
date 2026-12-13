"""Leakage-safe, group-aware splitting and the paper-reconstruction split audit.

``leakage_safe`` protocol (default):
  1. Reserve an original-only test set first, by whole duplicate/patient groups.
  2. Split the remaining originals into train / val / calib by groups (stratified by label).
  3. Augment the training split only; children inherit their parent's group and split.
  4. Assert: no shared sample ids, exact duplicates, groups, patients or augmentation parents
     across partitions; validation, calibration and test contain originals only.

``paper_reconstruction`` replays a supplied manifest and refuses contaminated splits by default.
Without one, the published split is reported as unrecoverable; no original ids are invented.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SPLITS = ("train", "val", "calib", "test")

PAPER_TARGETS = {
    "test": {"Normal": 700, "TB": 700},
    "dev_originals": {"Normal": 2310, "TB": 490},
    "dev_synthetic": {"Normal": 990, "TB": 2810},
    "dev_balanced": {"Normal": 3300, "TB": 3300},
    "train": {"Normal": 2640, "TB": 2640},
    "val": {"Normal": 660, "TB": 660},
    "total_after_aug": {"Normal": 4000, "TB": 4000},
}


class SplitInfeasibleError(ValueError):
    """Raised when requested split counts exceed the available originals."""


class LeakageError(AssertionError):
    """Raised when any identity, duplicate or lineage crosses partitions."""


def _group_key(df: pd.DataFrame) -> pd.Series:
    patient = df["patient_id_if_available"]
    return patient.where(patient.notna(), df["duplicate_group"]).astype(str)


def _take_groups(
    df: pd.DataFrame, target: int, rng: np.random.Generator
) -> set[str]:
    """Pick whole groups (shuffled) until ``target`` images are reached, never exceeding it
    by more than one group."""
    sizes = df.groupby("_group").size()
    order = rng.permutation(np.array(sizes.index, copy=True))
    chosen, total = set(), 0
    for group in order:
        if total >= target:
            break
        chosen.add(group)
        total += int(sizes[group])
    return chosen


def _class_targets(
    pool: pd.DataFrame, spec: dict[str, Any], label_names: dict[int, str]
) -> dict[int, int]:
    targets: dict[int, int] = {}
    for label, n_avail in pool.groupby("label").size().items():
        if spec["mode"] == "fraction":
            targets[int(label)] = int(round(spec["fraction"] * n_avail))
            continue
        name = label_names[int(label)]
        requested = int(spec["counts"].get(name, spec["counts"].get(str(label), 0)))
        if requested > n_avail:
            raise SplitInfeasibleError(
                f"Requested {requested} {name} test images but only {n_avail} originals are "
                "available after exclusions. Use split.test.mode=fraction or an owner-approved "
                "revised count; the published 700/700 test set cannot be rebuilt from this data."
            )
        targets[int(label)] = requested
    return targets


def make_leakage_safe_split(
    manifest: pd.DataFrame, split_cfg: dict[str, Any], seed: int
) -> pd.DataFrame:
    """Assign ``split`` for original images. Label-conflict groups are excluded."""
    df = manifest[~manifest["is_augmented"].astype(bool)].copy()
    if "label_conflict" in df:
        df = df[~df["label_conflict"].astype(bool)].copy()
    df["_group"] = _group_key(df)
    label_names = dict(df.groupby("label")["label_name"].first())
    rng = np.random.default_rng(seed)
    df["split"] = None

    test_targets = _class_targets(df, split_cfg["test"], label_names)
    for label, target in test_targets.items():
        pool = df[(df["label"] == label) & df["split"].isna()]
        groups = _take_groups(pool, target, rng)
        df.loc[pool.index[pool["_group"].isin(groups)], "split"] = "test"

    for name, frac in (("val", split_cfg["val_fraction"]), ("calib", split_cfg["calib_fraction"])):
        if frac <= 0:
            continue
        for label in sorted(df["label"].unique()):
            remaining = df[(df["label"] == label) & df["split"].isna()]
            dev_size = int(((df["label"] == label) & (df["split"] != "test")).sum())
            groups = _take_groups(remaining, int(round(frac * dev_size)), rng)
            df.loc[remaining.index[remaining["_group"].isin(groups)], "split"] = name
    df.loc[df["split"].isna(), "split"] = "train"
    return df.drop(columns="_group")


def assign_folds(df: pd.DataFrame, n_folds: int, seed: int) -> pd.DataFrame:
    """Stratified group folds over the training originals (children inherit later)."""
    out = df.copy()
    out["fold"] = -1
    train = out[(out["split"] == "train") & ~out["is_augmented"].astype(bool)]
    n_groups = _group_key(train).nunique()
    k = min(n_folds, n_groups, int(train["label"].value_counts().min()))
    if k < 2:
        return out
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for fold, (_, test_idx) in enumerate(
        splitter.split(train, train["label"], groups=_group_key(train))
    ):
        out.loc[train.index[test_idx], "fold"] = fold
    return out


def plan_augmentation(
    df: pd.DataFrame, target_per_class: int | None, seed: int
) -> pd.DataFrame:
    """Create manifest rows for offline augmented children of *training* originals only.

    ``target_per_class`` = None balances to the majority class. Parents are cycled round-robin so
    every original contributes a near-equal number of children.
    """
    train = df[(df["split"] == "train") & ~df["is_augmented"].astype(bool)]
    counts = train["label"].value_counts()
    goal = int(target_per_class) if target_per_class else int(counts.max())
    rng = np.random.default_rng(seed)
    rows = []
    for label, n_have in counts.items():
        need = goal - int(n_have)
        if need <= 0:
            continue
        parents = train[train["label"] == label].sort_values("sample_id")
        order = np.array(parents.index, copy=True)[rng.permutation(len(parents))]
        for k in range(need):
            parent = parents.loc[order[k % len(order)]]
            child_index = k // len(order)
            rows.append(
                {
                    **parent.to_dict(),
                    "sample_id": f"aug:{parent['sample_id']}:{child_index}",
                    "sha256": None,
                    "dhash": None,
                    "is_augmented": True,
                    "parent_id": parent["sample_id"],
                    "transform_seed": int(rng.integers(0, 2**31 - 1)),
                }
            )
    if not rows:
        return df.copy()
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def assert_no_leakage(df: pd.DataFrame) -> None:
    """Raise LeakageError if any identity or lineage crosses partitions."""
    if df["split"].isna().any():
        raise LeakageError("Some rows have no split assignment.")
    if df["sample_id"].duplicated().any():
        raise LeakageError("sample_id appears more than once.")
    aug = df["is_augmented"].astype(bool)
    if (aug & (df["split"] != "train")).any():
        raise LeakageError("Augmented images found outside the training split.")
    originals = df[~aug]
    for column in ("sha256", "duplicate_group", "patient_id_if_available"):
        values = originals.dropna(subset=[column])
        crossing = values.groupby(column)["split"].nunique()
        if (crossing > 1).any():
            raise LeakageError(f"{column} shared across splits: {list(crossing[crossing > 1].index)[:5]}")
    if aug.any():
        parent_split = df.set_index("sample_id")["split"]
        children = df[aug]
        mismatch = children["parent_id"].map(parent_split) != children["split"]
        if mismatch.any():
            raise LeakageError("Augmented child placed in a different split than its parent.")


def split_counts(df: pd.DataFrame) -> pd.DataFrame:
    table = (
        df.assign(kind=np.where(df["is_augmented"].astype(bool), "augmented", "original"))
        .groupby(["split", "kind", "label_name"])
        .size()
        .unstack("label_name", fill_value=0)
        .reset_index()
    )
    return table


def paper_split_feasibility(inventory: dict[str, int]) -> dict[str, Any]:
    """Compare the published split against an actual inventory of originals."""
    available = {"Normal": inventory.get("Normal", 0), "TB": inventory.get("Tuberculosis", 0)}
    required = {
        c: PAPER_TARGETS["test"][c] + PAPER_TARGETS["dev_originals"][c] for c in ("Normal", "TB")
    }
    return {
        "available_originals": available,
        "originals_required_by_paper": required,
        "feasible": all(available[c] >= required[c] for c in required),
        "val_tb_target": PAPER_TARGETS["val"]["TB"],
        "dev_tb_originals": PAPER_TARGETS["dev_originals"]["TB"],
        "original_only_validation_feasible": PAPER_TARGETS["val"]["TB"]
        <= PAPER_TARGETS["dev_originals"]["TB"],
        "note": (
            "Section 2.1 balances an augmented pool and then splits it 80/20, while Section 2.4 "
            "says validation was original-only. 660 original TB validation images cannot come from "
            "490 TB development originals, so the published validation split necessarily contained "
            "augmented TB images, whose originals may also sit in training."
        ),
    }


def audit_supplied_split(df: pd.DataFrame) -> dict[str, Any]:
    """Replay a supplied (paper) manifest: count against targets and report leakage."""
    status: dict[str, Any] = {"counts": split_counts(df).to_dict(orient="records")}
    try:
        assert_no_leakage(df)
        status["leakage"] = None
    except LeakageError as exc:
        status["leakage"] = str(exc)
    status["contaminated"] = status["leakage"] is not None
    return status
