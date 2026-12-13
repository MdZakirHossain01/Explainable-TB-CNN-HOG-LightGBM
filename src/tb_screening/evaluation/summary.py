"""Compute every reported test metric and paired comparison from persisted predictions.

Planned family: fusion versus each of the five single-source baselines (5 comparisons), Holm
correction applied separately to the McNemar and DeLong p-values. Image-level tests assume
independent images; without patient identifiers, within-patient dependence cannot be ruled out.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from tb_screening.evaluation.bootstrap import paired_bootstrap
from tb_screening.evaluation.calibration import reliability_bins
from tb_screening.evaluation.curves import operating_curve, pr_points, roc_points
from tb_screening.evaluation.metrics import Confusion, confusion_metrics, score_metrics
from tb_screening.evaluation.paired_tests import (
    check_aligned,
    delong_test,
    holm_adjust,
    mcnemar_exact,
)

BOOTSTRAP_METRICS = [
    "accuracy",
    "sensitivity",
    "specificity",
    "auroc",
    "average_precision",
    "brier",
]


def per_model_metrics(preds: pd.DataFrame, n_bins: int = 10) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for model_id, df in preds.groupby("model_id", sort=False):
        df = df.sort_values("sample_id")
        y = df.true_label.to_numpy()
        conf = Confusion.from_predictions(y, df.prediction.to_numpy())
        results[model_id] = {
            "threshold": float(df.threshold.iloc[0]),
            "confusion": confusion_metrics(conf),
            "raw": score_metrics(y, df.raw_prob.to_numpy(), n_bins),
            "calibrated": score_metrics(y, df.calibrated_prob.to_numpy(), n_bins),
            "reliability_raw": reliability_bins(y, df.raw_prob.to_numpy(), n_bins),
            "reliability_calibrated": reliability_bins(y, df.calibrated_prob.to_numpy(), n_bins),
            "roc": roc_points(y, df.raw_prob.to_numpy()) if len(np.unique(y)) == 2 else None,
            "pr": pr_points(y, df.raw_prob.to_numpy()) if len(np.unique(y)) == 2 else None,
            "operating_curve": operating_curve(y, df.calibrated_prob.to_numpy()),
        }
    return results


def paired_comparisons(
    preds: pd.DataFrame,
    reference: str,
    n_resamples: int,
    seed: int,
    clusters: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Reference model versus every other model on identical, aligned test images."""
    if reference not in set(preds.model_id):
        return []
    ref = preds[preds.model_id == reference].sort_values("sample_id")
    y = ref.true_label.to_numpy()
    cluster_arr = None
    if clusters:
        cluster_arr = np.asarray([clusters.get(s, s) for s in ref.sample_id])
    rows = []
    for other in [m for m in preds.model_id.unique() if m != reference]:
        oth = preds[preds.model_id == other].sort_values("sample_id")
        check_aligned(list(ref.sample_id), list(oth.sample_id))
        mc = mcnemar_exact(y, ref.prediction.to_numpy(), oth.prediction.to_numpy())
        both = len(np.unique(y)) == 2
        dl = delong_test(y, ref.raw_prob.to_numpy(), oth.raw_prob.to_numpy()) if both else None
        metrics = BOOTSTRAP_METRICS if both else ["accuracy"]
        boot = paired_bootstrap(
            y,
            {"prob": ref.calibrated_prob.to_numpy(), "pred": ref.prediction.to_numpy()},
            {"prob": oth.calibrated_prob.to_numpy(), "pred": oth.prediction.to_numpy()},
            metrics,
            n_resamples,
            seed,
            clusters=cluster_arr,
        )
        rows.append(
            {
                "reference": reference,
                "comparator": other,
                "mcnemar": mc,
                "delong": dl,
                "bootstrap": boot,
            }
        )
    for key in ("mcnemar", "delong"):
        ps = [r[key]["p_value"] for r in rows if r[key] is not None]
        adjusted = iter(holm_adjust(ps)) if ps else iter(())
        for r in rows:
            if r[key] is not None:
                r[key]["p_holm"] = next(adjusted)
    return rows


SOURCE_NAMES = {
    "rsna-pneumonia-detection-challenge": "RSNA pneumonia challenge",
    "PMC4256233": "Shenzhen/Montgomery (Jaeger 2014)",
    "tuberculosis.by": "Belarus TB portal",
}


def source_name(url: str | None) -> str:
    if not isinstance(url, str) or not url:
        return "unknown"
    for key, name in SOURCE_NAMES.items():
        if key in url:
            return name
    return url


def source_analysis(preds: pd.DataFrame, sources: dict[str, str | None]) -> dict[str, Any]:
    """Per-source metrics and a source-only shortcut baseline.

    If one upstream collection supplies only one class, a model can score well by recognising the
    collection rather than disease. The shortcut baseline predicts TB for every image from a
    source whose *training* images are majority TB; it never looks at pixels."""
    if not sources or all(v is None for v in sources.values()):
        return {"available": False}
    df = preds.copy()
    df["source"] = df.sample_id.map(lambda s: source_name(sources.get(s)))
    out: dict[str, Any] = {"available": True, "per_source": {}, "composition": {}}
    first = df[df.model_id == df.model_id.iloc[0]]
    out["composition"] = (
        first.groupby(["source", "true_label"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={0: "normal", 1: "tb"})
        .to_dict(orient="index")
    )
    for (model_id, src), g in df.groupby(["model_id", "source"]):
        y = g.true_label.to_numpy()
        conf = confusion_metrics(Confusion.from_predictions(y, g.prediction.to_numpy()))
        sm = score_metrics(y, g.raw_prob.to_numpy())
        out["per_source"].setdefault(model_id, {})[src] = {
            "n": int(len(g)),
            "n_tb": int(y.sum()),
            "accuracy": conf["accuracy"],
            "sensitivity": conf["sensitivity"],
            "specificity": conf["specificity"],
            "auroc": sm["auroc"],
        }
    return out


def shortcut_baseline(test_sources: pd.DataFrame, train_sources: pd.DataFrame) -> dict[str, Any]:
    """Accuracy of predicting the label from the upstream source alone (no pixels)."""
    rate = train_sources.groupby("source").label.mean()
    pred = test_sources.source.map(lambda s: int(rate.get(s, 0.5) >= 0.5))
    conf = confusion_metrics(
        Confusion.from_predictions(test_sources.label.to_numpy(), pred.to_numpy())
    )
    return {
        "rule": "TB iff the source's training images are majority TB",
        "train_tb_rate_by_source": rate.round(4).to_dict(),
        "confusion": conf,
    }


def evaluate(
    preds: pd.DataFrame,
    cfg: dict[str, Any],
    clusters: dict[str, str] | None = None,
    sources: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    stats = cfg["stats"]
    return {
        "source_analysis": source_analysis(preds, sources or {}),
        "source_type": cfg.get("_source_type", "reproduction_run"),
        "n_test": int(preds.groupby("model_id").size().iloc[0]),
        "per_model": per_model_metrics(preds, int(stats.get("ece_bins", 10))),
        "paired": paired_comparisons(
            preds,
            stats.get("reference_model", "fusion"),
            int(stats["bootstrap_resamples"]),
            int(cfg["run"]["seed"]),
            clusters,
        ),
        "notes": [
            "Wilson intervals are per-proportion uncertainty, not tests of superiority.",
            "Paired tests use identical aligned test images; p-values are Holm-adjusted over "
            "the planned fusion-vs-baseline family.",
            "Image-level tests assume independent images; patient-level dependence unknown.",
        ],
    }
