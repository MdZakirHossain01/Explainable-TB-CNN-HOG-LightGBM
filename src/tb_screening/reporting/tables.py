"""Table builders. Missing measurements are written as NOT RUN, never filled with paper values."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from tb_screening.data.split import PAPER_TARGETS
from tb_screening.reporting.latex import write_table
from tb_screening.reproducibility import read_json
from tb_screening.visualization.style import label, ordered

NOT_RUN = "NOT RUN"


def _pct(v: float | None) -> float | None:
    return None if v is None else round(100 * v, 2)


def write_audit_tables(audit: dict[str, Any], out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    derived = audit["count_derived"].copy()
    derived.insert(1, "model", derived.model_id.map(label))
    cols = [
        "model",
        "tn",
        "fp",
        "fn",
        "tp",
        "accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1_positive",
        "npv",
        "balanced_accuracy",
        "lr_positive",
        "lr_negative",
        "mcc",
    ]
    paths += write_table(
        derived[cols].round(4),
        out_dir,
        "audit_count_derived_metrics",
        "Metrics derived from the published confusion counts (percent except "
        "LR and MCC). Source type: derived_from_published_counts.",
    )
    t2 = audit["published"]["table2"].merge(
        derived[["model_id", "accuracy", "precision", "sensitivity", "specificity", "f1_positive"]],
        on="model_id",
        suffixes=("_table2", "_counts"),
    )
    t2.insert(1, "model", t2.model_id.map(label))
    side = t2[
        [
            "model",
            "accuracy_table2",
            "accuracy_counts",
            "precision_table2",
            "precision_counts",
            "sensitivity_table2",
            "sensitivity_counts",
            "specificity_table2",
            "specificity_counts",
            "f1",
            "f1_positive",
        ]
    ].rename(columns={"f1": "f1_table2", "f1_positive": "f1_counts"})
    paths += write_table(
        side.round(2),
        out_dir,
        "audit_table2_vs_counts",
        "Published Table 2 versus values implied by the published confusion matrices (percent).",
    )
    paths += write_table(
        audit["attainability"],
        out_dir,
        "audit_attainability",
        "Can each Table 2 percentage equal k/n for an integer k?",
        digits=4,
    )
    paths += write_table(
        audit["internal_consistency"],
        out_dir,
        "audit_internal_consistency",
        "Identities that must hold on a 700/700 test set.",
        digits=4,
    )
    paths += write_table(
        audit["wilson_check"],
        out_dir,
        "audit_wilson_check",
        "Wilson 95% intervals recomputed from Table 2 point estimates.",
    )
    paths += write_table(
        audit["prose_vs_counts"],
        out_dir,
        "audit_prose_vs_counts",
        "Values stated in the text versus count-derived values.",
        digits=4,
    )
    paths += write_table(
        pd.DataFrame(audit["table1_checks"]),
        out_dir,
        "audit_table1_checks",
        "Table 1 arithmetic and feasibility checks.",
    )
    return paths


def table1_actual_vs_reported(run_dir: Path) -> pd.DataFrame:
    counts = pd.read_csv(run_dir / "manifests" / "split_counts.csv")
    rows = []
    for split, rep in (
        ("train", PAPER_TARGETS["train"]),
        ("val", PAPER_TARGETS["val"]),
        ("test", PAPER_TARGETS["test"]),
    ):
        sub = counts[counts.split == split]
        actual = {c: int(sub[c].sum()) if c in sub else 0 for c in ("Normal", "Tuberculosis")}
        orig = sub[sub.kind == "original"]
        rows.append(
            {
                "partition": split,
                "reported_normal": rep["Normal"],
                "reported_tb": rep["TB"],
                "actual_normal": actual["Normal"],
                "actual_tb": actual["Tuberculosis"],
                "actual_original_normal": int(orig["Normal"].sum()) if "Normal" in orig else 0,
                "actual_original_tb": int(orig["Tuberculosis"].sum())
                if "Tuberculosis" in orig
                else 0,
            }
        )
    calib = counts[counts.split == "calib"]
    if not calib.empty:
        rows.append(
            {
                "partition": "calib (not in paper)",
                "reported_normal": None,
                "reported_tb": None,
                "actual_normal": int(calib.get("Normal", pd.Series([0])).sum()),
                "actual_tb": int(calib.get("Tuberculosis", pd.Series([0])).sum()),
                "actual_original_normal": int(calib.get("Normal", pd.Series([0])).sum()),
                "actual_original_tb": int(calib.get("Tuberculosis", pd.Series([0])).sum()),
            }
        )
    return pd.DataFrame(rows)


def table2_three_way(metrics: dict[str, Any], audit: dict[str, Any] | None) -> pd.DataFrame:
    rows = []
    t2 = audit["published"]["table2"].set_index("model_id") if audit else None
    der = audit["count_derived"].set_index("model_id") if audit else None
    for m in ordered(set(metrics) | (set(t2.index) if t2 is not None else set())):
        run = metrics.get(m, {}).get("confusion")
        for metric, dkey in (
            ("accuracy", "accuracy"),
            ("sensitivity", "sensitivity"),
            ("specificity", "specificity"),
            ("precision", "precision"),
            ("f1", "f1_positive"),
        ):
            rows.append(
                {
                    "model": label(m),
                    "metric": metric,
                    "published_table2": None
                    if t2 is None or m not in t2.index
                    else float(t2.at[m, metric]),
                    "derived_from_published_counts": None
                    if der is None or m not in der.index
                    else round(float(der.at[m, dkey]), 2),
                    "this_run": _pct(run[dkey]) if run else NOT_RUN,
                }
            )
    return pd.DataFrame(rows)


def extended_metrics(metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for m in ordered(metrics):
        c, raw, cal = metrics[m]["confusion"], metrics[m]["raw"], metrics[m]["calibrated"]

        def ci(key, c=c):
            v = c.get(key)
            return None if v is None else f"[{100 * v[0]:.2f}, {100 * v[1]:.2f}]"

        rows.append(
            {
                "model": label(m),
                "TN": c["tn"],
                "FP": c["fp"],
                "FN": c["fn"],
                "TP": c["tp"],
                "accuracy": _pct(c["accuracy"]),
                "accuracy_95ci": ci("accuracy_ci"),
                "sensitivity": _pct(c["sensitivity"]),
                "sensitivity_95ci": ci("sensitivity_ci"),
                "specificity": _pct(c["specificity"]),
                "specificity_95ci": ci("specificity_ci"),
                "precision": _pct(c["precision"]),
                "npv": _pct(c["npv"]),
                "f1": _pct(c["f1_positive"]),
                "f1_macro": _pct(c["f1_macro"]),
                "balanced_accuracy": _pct(c["balanced_accuracy"]),
                "lr_positive": c["lr_positive"],
                "lr_negative": c["lr_negative"],
                "mcc": c["mcc"],
                "auroc": raw["auroc"],
                "average_precision": raw["average_precision"],
                "brier_raw": raw["brier"],
                "brier_calibrated": cal["brier"],
                "ece_raw": raw["ece"],
                "ece_calibrated": cal["ece"],
            }
        )
    return pd.DataFrame(rows)


def paired_table(paired: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in paired:
        b = r["bootstrap"].get("accuracy", {})
        auc = r["bootstrap"].get("auroc", {})
        rows.append(
            {
                "comparison": f"{label(r['reference'])} vs {label(r['comparator'])}",
                "mcnemar_b": r["mcnemar"]["a_only_correct"],
                "mcnemar_c": r["mcnemar"]["b_only_correct"],
                "mcnemar_p": r["mcnemar"]["p_value"],
                "mcnemar_p_holm": r["mcnemar"].get("p_holm"),
                "delong_auc_diff": None if r["delong"] is None else r["delong"]["difference"],
                "delong_p": None if r["delong"] is None else r["delong"]["p_value"],
                "delong_p_holm": None if r["delong"] is None else r["delong"].get("p_holm"),
                "acc_diff_pp": None if not b else 100 * b["difference"],
                "acc_diff_95ci_pp": None
                if not b
                else f"[{100 * b['ci_low']:.2f}, {100 * b['ci_high']:.2f}]",
                "auroc_diff_95ci": None
                if not auc
                else f"[{auc['ci_low']:.4f}, {auc['ci_high']:.4f}]",
            }
        )
    return pd.DataFrame(rows)


def hyperparameter_table(run_dir: Path, models: list[str]) -> pd.DataFrame:
    rows = []
    for m in ordered(models):
        frozen = run_dir / "models" / m / "frozen.json"
        if not frozen.exists():
            rows.append({"model": label(m), "status": NOT_RUN})
            continue
        f = read_json(frozen)
        p = f["params"]
        thr = read_json(run_dir / "models" / m / "threshold.json")
        rows.append(
            {
                "model": label(m),
                "n_features": f["n_features"],
                "sampling": p["data_sample_strategy"],
                "learning_rate": round(p["learning_rate"], 4),
                "max_depth": p["max_depth"],
                "num_leaves": p["num_leaves"],
                "min_data_in_leaf": p["min_data_in_leaf"],
                "feature_fraction": round(p["feature_fraction"], 3),
                "lambda_l2": round(p["lambda_l2"], 3),
                "max_rounds": f["num_boost_round"],
                "best_iteration": f["best_iteration"],
                "scale_pos_weight": round(p["scale_pos_weight"], 3),
                "threshold": round(thr["threshold"], 4),
                "threshold_target_met": thr["target_met"],
            }
        )
    return pd.DataFrame(rows)


def cnn_table(run_dir: Path) -> pd.DataFrame:
    rows = []
    for meta_path in sorted((run_dir / "checkpoints").glob("*/meta.json")):
        meta = read_json(meta_path)
        t = meta["training"]
        rows.append(
            {
                "backbone": label(meta["model_id"]),
                "timm_name": meta["timm_name"],
                "pretrained": meta["pretrained"],
                "input_px": meta["input_size"],
                "embedding_dim": meta["embedding_dim"],
                "trainable_params": t["trainable_params"],
                "total_params": t["total_params"],
                "epochs_run": t["epochs_run"],
                "best_epoch": t["best_epoch"],
                "train_seconds": t["seconds"],
                "gradcam_layer": meta["gradcam_layer"],
            }
        )
    return pd.DataFrame(rows)


def source_tables(metrics: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-source test metrics for every model, and the source-only shortcut baseline."""
    sa = metrics.get("source_analysis", {})
    if not sa.get("available"):
        empty = pd.DataFrame([{"status": "no source metadata"}])
        return empty, empty
    rows = []
    for model_id in ordered(sa["per_source"]):
        for src, m in sorted(sa["per_source"][model_id].items()):
            rows.append(
                {
                    "model": label(model_id),
                    "source": src,
                    "n": m["n"],
                    "n_tb": m["n_tb"],
                    "accuracy": _pct(m["accuracy"]),
                    "sensitivity": _pct(m["sensitivity"]),
                    "specificity": _pct(m["specificity"]),
                    "auroc": m["auroc"],
                }
            )
    base = metrics.get("source_shortcut_baseline")
    if base:
        c = base["confusion"]
        shortcut = pd.DataFrame(
            [
                {
                    "rule": base["rule"],
                    "accuracy": _pct(c["accuracy"]),
                    "sensitivity": _pct(c["sensitivity"]),
                    "specificity": _pct(c["specificity"]),
                    "tn": c["tn"],
                    "fp": c["fp"],
                    "fn": c["fn"],
                    "tp": c["tp"],
                }
            ]
        )
    else:
        shortcut = pd.DataFrame([{"status": "not computed"}])
    return pd.DataFrame(rows), shortcut
