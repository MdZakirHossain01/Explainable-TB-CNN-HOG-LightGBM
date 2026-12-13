"""Metric formulas against exact counts and Wilson intervals against SciPy's implementation."""

import numpy as np
import pytest
from scipy.stats import binomtest

from tb_screening.evaluation.metrics import (
    Confusion,
    brier_score,
    confusion_metrics,
    expected_calibration_error,
    score_metrics,
)
from tb_screening.evaluation.wilson import wilson_interval


@pytest.mark.parametrize("k,n", [(0, 10), (10, 10), (1392, 1400), (698, 700), (3, 7), (350, 700)])
def test_wilson_matches_scipy(k, n):
    ref = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    low, high = wilson_interval(k, n)
    assert low == pytest.approx(ref.low, abs=1e-12)
    assert high == pytest.approx(ref.high, abs=1e-12)


def test_wilson_rejects_bad_input():
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_published_fusion_counts_exact():
    m = confusion_metrics(Confusion(tn=694, fp=6, fn=2, tp=698))
    assert m["accuracy"] == pytest.approx(1392 / 1400)
    assert m["sensitivity"] == pytest.approx(698 / 700)
    assert m["specificity"] == pytest.approx(694 / 700)
    assert m["precision"] == pytest.approx(698 / 704)
    assert m["f1_positive"] == pytest.approx(1396 / 1404)
    assert m["npv"] == pytest.approx(694 / 696)
    assert m["balanced_accuracy"] == pytest.approx((698 / 700 + 694 / 700) / 2)
    assert m["lr_positive"] == pytest.approx((698 / 700) / (6 / 700))
    mcc = (698 * 694 - 6 * 2) / np.sqrt(704 * 700 * 700 * 696)
    assert m["mcc"] == pytest.approx(mcc)
    assert m["undefined"] == {}


def test_zero_denominators_are_null_not_zero():
    m = confusion_metrics(Confusion(tn=5, fp=0, fn=0, tp=0))
    assert m["sensitivity"] is None and m["precision"] is None
    assert m["specificity"] == 1.0
    assert m["lr_positive"] is None
    assert "sensitivity" in m["undefined"]
    assert m["sensitivity_ci"] is None


def test_lr_positive_undefined_at_perfect_specificity():
    m = confusion_metrics(Confusion(tn=10, fp=0, fn=1, tp=9))
    assert m["lr_positive"] is None
    assert m["undefined"]["lr_positive"] == "zero denominator"


def test_confusion_from_predictions():
    c = Confusion.from_predictions(np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 0, 1]))
    assert (c.tn, c.fp, c.fn, c.tp) == (1, 1, 1, 2)
    with pytest.raises(ValueError):
        Confusion.from_predictions(np.array([0, 1]), np.array([0]))


def test_ece_and_brier():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, p) == 0.0
    assert brier_score(y, p) == 0.0
    p2 = np.array([0.2, 0.2, 0.8, 0.8])
    assert expected_calibration_error(y, p2) == pytest.approx(0.2)
    assert brier_score(y, p2) == pytest.approx(0.04)


def test_score_metrics_single_class_returns_none():
    out = score_metrics(np.array([1, 1]), np.array([0.2, 0.9]))
    assert out["auroc"] is None and out["average_precision"] is None
    full = score_metrics(np.array([0, 1]), np.array([0.2, 0.9]))
    assert full["auroc"] == 1.0
