import numpy as np
import pandas as pd
import pytest

from tb_screening.evaluation.post_hoc import feature_group_share, fixed_cutoff_metrics


def test_group_share_splits_contiguous_blocks():
    gain = np.array([3.0, 1.0, 0.0, 0.0, 0.0])
    split = np.array([2, 1, 0, 1, 0])
    out = feature_group_share(gain, split, [("cnn", 2), ("hog", 3)])
    assert out["cnn"]["gain_share"] == pytest.approx(1.0)
    assert out["hog"]["gain_share"] == pytest.approx(0.0)
    assert out["cnn"]["split_count"] == 3 and out["hog"]["split_count"] == 1
    assert out["hog"]["n_features_used"] == 1
    assert out["cnn"]["split_share"] + out["hog"]["split_share"] == pytest.approx(1.0)


def test_group_share_rejects_size_mismatch():
    with pytest.raises(ValueError, match="group sizes"):
        feature_group_share(np.ones(4), np.ones(4), [("a", 2), ("b", 1)])


def test_fixed_cutoff_uses_calibrated_probability_on_test_only():
    preds = pd.DataFrame(
        {
            "model_id": ["m"] * 5,
            "split": ["test", "test", "test", "test", "development"],
            "true_label": [1, 1, 0, 0, 1],
            "calibrated_prob": [0.9, 0.4, 0.6, 0.1, 0.0],
        }
    )
    m = fixed_cutoff_metrics(preds)["m"]
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["n"] == 4
