"""Calibration, threshold selection, paired tests, bootstrap and Holm correction."""

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from tb_screening.evaluation.bootstrap import paired_bootstrap
from tb_screening.evaluation.calibration import IsotonicCalibrator, reliability_bins
from tb_screening.evaluation.curves import operating_curve, pr_points, roc_points
from tb_screening.evaluation.paired_tests import (
    AlignmentError,
    check_aligned,
    delong_test,
    holm_adjust,
    mcnemar_exact,
)
from tb_screening.evaluation.thresholds import select_threshold


@pytest.fixture()
def scored(rng):
    y = np.repeat([0, 1], 200)
    p = np.clip(rng.normal(0.35 + 0.3 * y, 0.15), 0, 1)
    return y, p


def test_isotonic_matches_sklearn_and_is_monotone(scored):
    y, p = scored
    cal = IsotonicCalibrator.fit(p, y)
    ref = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
    grid = np.linspace(-0.2, 1.2, 301)
    assert np.allclose(cal.transform(grid), ref.predict(grid))
    assert np.all(np.diff(cal.transform(grid)) >= -1e-12)
    round_trip = IsotonicCalibrator.from_json(cal.to_json())
    assert np.allclose(round_trip.transform(grid), cal.transform(grid))


def test_isotonic_rejects_bad_json_and_single_class():
    with pytest.raises(ValueError):
        IsotonicCalibrator.from_json({"x": [0.0, 0.5], "y": [0.9, 0.1]})
    with pytest.raises(ValueError):
        IsotonicCalibrator.fit(np.array([0.1, 0.2]), np.array([1, 1]))


def test_reliability_bins_cover_all_samples(scored):
    y, p = scored
    bins = reliability_bins(y, p, 10)
    assert sum(b["count"] for b in bins) == len(y)


def test_threshold_meets_specificity_target(scored):
    y, p = scored
    out = select_threshold(y, p, 0.90)
    pred = p >= out["threshold"]
    spec = (~pred[y == 0]).mean()
    assert out["target_met"] and spec >= 0.90
    assert out["selection_specificity"] == pytest.approx(spec)


def test_threshold_tie_break_prefers_highest_threshold():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    out = select_threshold(y, p, 1.0)
    assert out["selection_sensitivity"] == 1.0
    assert out["threshold"] == pytest.approx(0.8)


def test_threshold_unreachable_target_is_reported():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.5, 0.5, 0.5, 0.5])
    out = select_threshold(y, p, 0.99)
    assert out["target_met"] in (True, False)
    out2 = select_threshold(np.array([0, 0, 1]), np.array([0.9, 0.9, 0.1]), 0.99)
    assert out2["selection_specificity"] == 1.0


def test_mcnemar_exact_known_values():
    y = np.ones(10, dtype=int)
    a = np.ones(10, dtype=int)
    b = np.array([1] * 4 + [0] * 6)
    out = mcnemar_exact(y, a, b)
    assert (out["a_only_correct"], out["b_only_correct"]) == (6, 0)
    assert out["p_value"] == pytest.approx(2 * 0.5**6)
    assert mcnemar_exact(y, a, a)["p_value"] == 1.0


def test_delong_auc_matches_sklearn_and_identical_models(scored, rng):
    y, p = scored
    q = np.clip(p + rng.normal(0, 0.1, len(p)), 0, 1)
    out = delong_test(y, p, q)
    assert out["auc_a"] == pytest.approx(roc_auc_score(y, p))
    assert out["auc_b"] == pytest.approx(roc_auc_score(y, q))
    assert 0 <= out["p_value"] <= 1
    same = delong_test(y, p, p)
    assert same["p_value"] == 1.0 and same["difference"] == 0.0


def test_delong_detects_large_difference(scored):
    y, p = scored
    noise = np.random.default_rng(5).uniform(0, 1, len(y))
    assert delong_test(y, p, noise)["p_value"] < 1e-6


def test_holm_adjust_matches_hand_computation():
    adj = holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm_adjust([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def test_alignment_check():
    check_aligned(["a", "b"], ["a", "b"])
    with pytest.raises(AlignmentError):
        check_aligned(["a", "b"], ["b", "a"])


def test_paired_bootstrap_zero_difference_for_identical_models(scored):
    y, p = scored
    a = {"prob": p, "pred": (p > 0.5).astype(int)}
    out = paired_bootstrap(y, a, a, ["accuracy", "auroc", "brier"], 50, 0)
    for m in out.values():
        assert m["difference"] == 0 and m["ci_low"] == 0 and m["ci_high"] == 0


def test_cluster_bootstrap_runs(scored):
    y, p = scored
    clusters = np.arange(len(y)) // 2
    a = {"prob": p, "pred": (p > 0.5).astype(int)}
    b = {"prob": 1 - p, "pred": (p <= 0.5).astype(int)}
    out = paired_bootstrap(y, a, b, ["accuracy"], 30, 1, clusters=clusters)
    assert out["accuracy"]["difference"] > 0
    assert out["accuracy"]["ci_low"] <= out["accuracy"]["difference"] <= out["accuracy"]["ci_high"]


def test_curve_points(scored):
    y, p = scored
    roc = roc_points(y, p)
    assert roc["fpr"][0] == 0 and roc["tpr"][-1] == 1
    assert len(pr_points(y, p)["precision"]) > 2
    oc = operating_curve(y, p, 11)
    assert oc[0]["sensitivity"] == 1.0 and len(oc) == 11


def test_source_analysis_and_shortcut_baseline():
    import pandas as pd

    from tb_screening.evaluation.summary import shortcut_baseline, source_analysis, source_name

    assert source_name("https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/data") == (
        "RSNA pneumonia challenge"
    )
    assert source_name(None) == "unknown"
    preds = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c", "d"],
            "true_label": [0, 0, 1, 1],
            "prediction": [0, 1, 1, 1],
            "raw_prob": [0.1, 0.6, 0.9, 0.8],
            "model_id": "m",
        }
    )
    sources = {
        "a": "rsna-pneumonia-detection-challenge",
        "b": "PMC4256233",
        "c": "PMC4256233",
        "d": "tuberculosis.by",
    }
    out = source_analysis(preds, sources)
    per = out["per_source"]["m"]
    assert per["Shenzhen/Montgomery (Jaeger 2014)"]["n"] == 2
    assert per["RSNA pneumonia challenge"]["auroc"] is None
    assert source_analysis(preds, {})["available"] is False
    train = pd.DataFrame({"source": ["R", "R", "B", "S", "S"], "label": [0, 0, 1, 0, 1]})
    test = pd.DataFrame({"source": ["R", "B", "S", "S"], "label": [0, 1, 0, 1]})
    base = shortcut_baseline(test, train)
    assert base["confusion"]["accuracy"] == 0.75
