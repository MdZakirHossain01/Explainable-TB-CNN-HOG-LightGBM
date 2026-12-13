"""Numerical audit of the published article, run before any training.

Every check reads the transcribed published numbers in ``references/published`` and either
recomputes them from the published confusion counts or tests whether they can coexist. Published,
count-derived and recomputed values are kept in separate columns; nothing is adjusted to agree.

Checks
  A  count-derived metrics for each model (Figs. 4-9 / Sections 3.2-3.6)
  B  Table 2 versus count-derived values
  C  prose (abstract, Sections 3.1-3.6) versus count-derived values
  D  attainability: can a Table 2 percentage be k/n for an integer k at the stated n?
  E  balanced-test identity: with 700/700, accuracy must equal (sensitivity+specificity)/2
  F  F1 must be the harmonic mean of the stated precision and sensitivity
  G  with 700/700, precision is fixed by sensitivity and specificity
  H  Wilson 95% intervals recomputed from the stated point estimates
  I  identical rows across different models in Table 2
  J  Table 1 count arithmetic and split feasibility
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from tb_screening.evaluation.metrics import Confusion, confusion_metrics
from tb_screening.evaluation.wilson import wilson_interval
from tb_screening.reproducibility import read_json

N_TOTAL, N_POS, N_NEG = 1400, 700, 700
ROUND_TOL = 0.005 + 1e-9  # half a unit in the 2nd decimal of a percentage
METRIC_KEYS = ("accuracy", "precision", "sensitivity", "specificity", "f1")
COUNT_KEY = {"f1": "f1_positive"}
# Half a unit in the last printed decimal: percentages and LR+ at 2 dp, LR- and MCC at 4 dp.
REPORTING_TOL = {"lr_positive": 0.0051, "lr_negative": 0.000051, "mcc": 0.000051}


def default_reference_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "references" / "published"


def load_published(ref_dir: Path | None = None) -> dict[str, Any]:
    ref_dir = ref_dir or default_reference_dir()
    return {
        "table2": pd.read_csv(ref_dir / "table2_reported.csv"),
        "counts": pd.read_csv(ref_dir / "confusion_counts_reported.csv"),
        "prose": pd.read_csv(ref_dir / "prose_reported.csv"),
        "reference": read_json(ref_dir / "reference_metrics.json"),
    }


def count_derived(counts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in counts.itertuples():
        m = confusion_metrics(Confusion(int(r.tn), int(r.fp), int(r.fn), int(r.tp)))
        row = {"model_id": r.model_id, "tn": r.tn, "fp": r.fp, "fn": r.fn, "tp": r.tp}
        for key in (
            "accuracy",
            "precision",
            "sensitivity",
            "specificity",
            "f1_positive",
            "npv",
            "fpr",
            "fnr",
            "balanced_accuracy",
            "f1_macro",
        ):
            row[key] = 100 * m[key]
        row.update(lr_positive=m["lr_positive"], lr_negative=m["lr_negative"], mcc=m["mcc"])
        for name in ("accuracy", "sensitivity", "specificity"):
            low, high = m[f"{name}_ci"]
            row[f"{name}_ci_low"], row[f"{name}_ci_high"] = 100 * low, 100 * high
        rows.append(row)
    return pd.DataFrame(rows)


def compare(
    published: pd.DataFrame, derived: pd.DataFrame, source: str, keys: tuple[str, ...] = METRIC_KEYS
) -> pd.DataFrame:
    rows = []
    d = derived.set_index("model_id")
    for r in published.itertuples():
        for key in keys:
            value = getattr(r, key, None)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue
            derived_value = float(d.at[r.model_id, COUNT_KEY.get(key, key)])
            diff = float(value) - derived_value
            tol = REPORTING_TOL.get(key, 0.0051)
            rows.append(
                {
                    "source": source,
                    "model_id": r.model_id,
                    "metric": key,
                    "published": float(value),
                    "count_derived": round(derived_value, 4),
                    "difference": round(diff, 4),
                    "consistent": abs(diff) <= tol,
                }
            )
    return pd.DataFrame(rows)


def attainable(value_pct: float, n: int) -> tuple[bool, int, float]:
    """Is value_pct (2 dp) = round(100k/n, 2) for some integer k? Returns (ok, nearest k, pct)."""
    k = int(round(value_pct * n / 100))
    best = min(
        (kk for kk in (k - 1, k, k + 1) if 0 <= kk <= n),
        key=lambda kk: abs(100 * kk / n - value_pct),
    )
    pct = 100 * best / n
    return abs(pct - value_pct) <= ROUND_TOL, best, pct


def attainability(table2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in table2.itertuples():
        for key, n in (("accuracy", N_TOTAL), ("sensitivity", N_POS), ("specificity", N_NEG)):
            ok, k, pct = attainable(float(getattr(r, key)), n)
            rows.append(
                {
                    "model_id": r.model_id,
                    "metric": key,
                    "published": getattr(r, key),
                    "denominator": n,
                    "nearest_count": k,
                    "nearest_attainable_pct": round(pct, 4),
                    "attainable": ok,
                }
            )
    return pd.DataFrame(rows)


def internal_consistency(table2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in table2.itertuples():
        sens, spec, prec = r.sensitivity / 100, r.specificity / 100, r.precision / 100
        implied_acc = 100 * (sens + spec) / 2
        rows.append(
            {
                "model_id": r.model_id,
                "check": "E accuracy == (sens+spec)/2 (700/700)",
                "published": r.accuracy,
                "implied": round(implied_acc, 4),
                "difference": round(r.accuracy - implied_acc, 4),
                "consistent": abs(r.accuracy - implied_acc) <= 0.0101,
            }
        )
        implied_f1 = 100 * 2 * prec * sens / (prec + sens)
        rows.append(
            {
                "model_id": r.model_id,
                "check": "F F1 == harmonic(precision, sens)",
                "published": r.f1,
                "implied": round(implied_f1, 4),
                "difference": round(r.f1 - implied_f1, 4),
                "consistent": abs(r.f1 - implied_f1) <= 0.02,
            }
        )
        implied_prec = 100 * sens / (sens + (1 - spec))
        rows.append(
            {
                "model_id": r.model_id,
                "check": "G precision == sens/(sens+1-spec) (700/700)",
                "published": r.precision,
                "implied": round(implied_prec, 4),
                "difference": round(r.precision - implied_prec, 4),
                "consistent": abs(r.precision - implied_prec) <= 0.02,
            }
        )
    return pd.DataFrame(rows)


def wilson_check(table2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in table2.itertuples():
        for key, n in (("accuracy", N_TOTAL), ("sensitivity", N_POS), ("specificity", N_NEG)):
            k = int(round(getattr(r, key) * n / 100))
            low, high = wilson_interval(k, n)
            rep_low, rep_high = getattr(r, f"{key}_ci_low"), getattr(r, f"{key}_ci_high")
            rows.append(
                {
                    "model_id": r.model_id,
                    "metric": key,
                    "published_point": getattr(r, key),
                    "k_used": k,
                    "n": n,
                    "published_ci": f"[{rep_low:.2f}, {rep_high:.2f}]",
                    "recomputed_ci": f"[{100 * low:.2f}, {100 * high:.2f}]",
                    "low_diff": round(rep_low - 100 * low, 2),
                    "high_diff": round(rep_high - 100 * high, 2),
                    "consistent": abs(rep_low - 100 * low) <= 0.011
                    and abs(rep_high - 100 * high) <= 0.011,
                }
            )
    return pd.DataFrame(rows)


def duplicate_rows(table2: pd.DataFrame) -> list[dict[str, Any]]:
    cols = [
        "sensitivity",
        "sensitivity_ci_low",
        "sensitivity_ci_high",
        "f1",
        "specificity",
        "specificity_ci_low",
        "specificity_ci_high",
    ]
    found = []
    records = table2.to_dict(orient="records")
    for i, a in enumerate(records):
        for b in records[i + 1 :]:
            if all(a[c] == b[c] for c in cols):
                found.append({"model_a": a["model_id"], "model_b": b["model_id"], "columns": cols})
    return found


def table1_checks(ref: dict[str, Any]) -> list[dict[str, Any]]:
    t1 = ref["table1"]
    dev_o, dev_a = t1["dev_originals"], t1["dev_augmented_added"]
    checks = [
        ("Normal dev originals + added = 3300", dev_o["normal"] + dev_a["normal"] == 3300),
        ("TB dev originals + added = 3300", dev_o["tb"] + dev_a["tb"] == 3300),
        ("train + validation = 6600", t1["train"]["total"] + t1["validation"]["total"] == 6600),
        ("test + development = 8000", t1["test"] + 6600 == t1["total_after_augmentation"]),
        ("train = 80% of 6600", t1["train"]["total"] == round(0.8 * 6600)),
        (
            "validation TB (660) <= TB development originals (490)",
            t1["validation"]["tb"] <= dev_o["tb"],
        ),
        ("TB augmentation ratio (synthetic per original)", round(dev_a["tb"] / dev_o["tb"], 3)),
    ]
    return [{"check": name, "result": value} for name, value in checks]


def text_claims(derived: pd.DataFrame, table2: pd.DataFrame) -> list[dict[str, Any]]:
    f = derived.set_index("model_id").loc["fusion"]
    t = table2.set_index("model_id").loc["fusion"]
    lr_table = (t.sensitivity / 100) / (1 - t.specificity / 100)
    return [
        {
            "claim": "Fusion LR+ exceeds 100 (p.20)",
            "from_counts": round(f.lr_positive, 2),
            "from_table2": round(lr_table, 2),
            "holds_on_counts": bool(f.lr_positive > 100),
        },
        {
            "claim": "Fusion has highest sensitivity of all models (Sections 3.1, 5)",
            "from_counts": round(f.sensitivity, 2),
            "max_other_from_counts": round(
                derived[derived.model_id != "fusion"].sensitivity.max(), 2
            ),
            "holds_on_counts": bool(f.sensitivity >= derived.sensitivity.max()),
        },
        {
            "claim": "Fusion has highest specificity (Section 3.1: minimises false positives)",
            "from_counts": round(f.specificity, 2),
            "max_other_from_counts": round(
                derived[derived.model_id != "fusion"].specificity.max(), 2
            ),
            "holds_on_counts": bool(f.specificity >= derived.specificity.max()),
        },
        {
            "claim": "Abstract: metrics 'matching the tabulated results'",
            "from_counts": (
                f"acc {f.accuracy:.2f} / sens {f.sensitivity:.2f} / spec {f.specificity:.2f}"
            ),
            "from_table2": (
                f"acc {t.accuracy:.2f} / sens {t.sensitivity:.2f} / spec {t.specificity:.2f}"
            ),
            "holds_on_counts": False,
        },
    ]


UNVERIFIABLE = [
    "ECE 0.038 -> 0.011 and Brier 0.031 -> 0.018 (p.14): need per-image probabilities.",
    "AUROC = 1.00 for the fusion model (Fig. 11): need per-image scores; consistent with, but not "
    "implied by, 8 errors at one threshold.",
    "Learning curves (Figs. 4-9): need training logs. Fig. 5 plots 60 'epochs' for the HOG-only "
    "pipeline, which has no neural network; LightGBM has boosting rounds, not epochs.",
    "Exact split membership, augmentation lineage, CNN checkpoints and hyperparameters were not "
    "published, so no reported number can be reproduced exactly.",
]

METHOD_ISSUES = [
    "Eq. 6 (split gain) adds G^2/(H_L+lambda) instead of subtracting the parent term "
    "G^2/(H+lambda).",
    "Eq. 8 defines Z as 'the number of channels'; in Grad-CAM Z is the number of spatial "
    "positions.",
    "Eq. 10 prints 'expexp(S^c)'; the derivative of exp(S^c) is exp(S^c) dS^c/dA.",
    "Eqs. 11-13: the printed L2, L1 and L1-sqrt norms are malformed (e.g. sqrt(||v||_1 + e) "
    "is given for L1; standard L1 is v/(||v||_1 + e)).",
    "Figure 2 labels the denoiser 'denoise (median)'; Section 2.3 specifies BM3D.",
    "Figure 2's caption cites [30], a coal-gangue spectroscopy paper.",
    "Section 2.4 refers to 'Sects. 3.3.2-3.3.1', which do not exist.",
    "Section 2.1 says the augmented pool was split 80/20 into train/validation; Section 2.4 says "
    "validation remained strictly original. With 490 TB development originals, 660 original TB "
    "validation images are impossible.",
    "The CNN backbone inside the proposed fusion is never named.",
]


def run_audit(ref_dir: Path | None = None) -> dict[str, Any]:
    pub = load_published(ref_dir)
    derived = count_derived(pub["counts"])
    t2 = pub["table2"]
    table_vs = compare(t2, derived, "Table 2")
    prose_keys = METRIC_KEYS + (
        "fpr",
        "fnr",
        "npv",
        "balanced_accuracy",
        "lr_positive",
        "lr_negative",
        "mcc",
    )
    prose_vs = compare(pub["prose"], derived, "prose", prose_keys)
    attain = attainability(t2)
    consistency = internal_consistency(t2)
    wilson = wilson_check(t2)
    dups = duplicate_rows(t2)
    summary = {
        "table2_cells_vs_counts": int(len(table_vs)),
        "table2_cells_inconsistent_with_counts": int((~table_vs.consistent).sum()),
        "prose_values_vs_counts": int(len(prose_vs)),
        "prose_values_inconsistent_with_counts": int((~prose_vs.consistent).sum()),
        "table2_percentages_checked_for_attainability": int(len(attain)),
        "table2_percentages_not_attainable": int((~attain.attainable).sum()),
        "table2_rows_violating_balanced_identity": int(
            (~consistency[consistency.check.str.startswith("E")].consistent).sum()
        ),
        "table2_rows_violating_f1_identity": int(
            (~consistency[consistency.check.str.startswith("F")].consistent).sum()
        ),
        "table2_rows_violating_precision_identity": int(
            (~consistency[consistency.check.str.startswith("G")].consistent).sum()
        ),
        "table2_wilson_intervals_not_reproducible": int((~wilson.consistent).sum()),
        "table2_wilson_intervals_checked": int(len(wilson)),
        "duplicated_model_rows": dups,
    }
    return {
        "source_type": "derived_from_published_counts",
        "summary": summary,
        "count_derived": derived,
        "table2_vs_counts": table_vs,
        "prose_vs_counts": prose_vs,
        "attainability": attain,
        "internal_consistency": consistency,
        "wilson_check": wilson,
        "table1_checks": table1_checks(pub["reference"]),
        "text_claims": text_claims(derived, t2),
        "unverifiable": UNVERIFIABLE,
        "method_issues": METHOD_ISSUES,
        "published": pub,
    }
