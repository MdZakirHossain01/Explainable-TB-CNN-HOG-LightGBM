"""The audit must reproduce known arithmetic facts about the published numbers."""

import pandas as pd
import pytest

from tb_screening.evaluation.paper_audit import attainable, run_audit


@pytest.fixture(scope="module")
def audit():
    return run_audit()


def test_transcription_matches_pdf_values(audit):
    t2 = audit["published"]["table2"].set_index("model_id")
    assert t2.loc[
        "fusion", ["accuracy", "precision", "sensitivity", "f1", "specificity"]
    ].tolist() == [99.45, 99.45, 99.10, 99.35, 99.84]
    counts = audit["published"]["counts"].set_index("model_id")
    assert counts.loc["fusion", ["tn", "fp", "fn", "tp"]].tolist() == [694, 6, 2, 698]
    assert (counts[["tn", "fp", "fn", "tp"]].sum(axis=1) == 1400).all()
    assert ((counts.tn + counts.fp) == 700).all()


def test_count_derived_fusion(audit):
    d = audit["count_derived"].set_index("model_id")
    assert d.at["fusion", "accuracy"] == pytest.approx(99.428571, abs=1e-5)
    assert d.at["fusion", "sensitivity"] == pytest.approx(99.714286, abs=1e-5)
    assert d.at["fusion", "specificity"] == pytest.approx(99.142857, abs=1e-5)


def test_attainability_function():
    assert attainable(99.43, 1400)[0]
    assert not attainable(99.45, 1400)[0]
    assert attainable(99.14, 700)[0]
    assert not attainable(99.10, 700)[0]


def test_summary_findings(audit):
    s = audit["summary"]
    assert s["table2_percentages_not_attainable"] == 15
    assert s["table2_rows_violating_balanced_identity"] == 6
    assert s["table2_wilson_intervals_not_reproducible"] == 0
    assert s["prose_values_inconsistent_with_counts"] == 5
    assert s["duplicated_model_rows"][0]["model_a"] == "edgenext_small"
    assert s["duplicated_model_rows"][0]["model_b"] == "inceptionv3"


def test_prose_for_baselines_matches_counts(audit):
    prose = audit["prose_vs_counts"]
    baseline = prose[prose.model_id != "fusion"]
    assert baseline.consistent.all()


def test_table1_validation_infeasibility_flagged(audit):
    checks = {c["check"]: c["result"] for c in audit["table1_checks"]}
    assert checks["validation TB (660) <= TB development originals (490)"] is False
    assert checks["test + development = 8000"] is True


def test_text_claims(audit):
    claims = pd.DataFrame(audit["text_claims"])
    lr = claims[claims.claim.str.startswith("Fusion LR+")].iloc[0]
    assert lr.from_counts == pytest.approx(116.33, abs=0.01)
