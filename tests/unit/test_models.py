"""LightGBM head validation, frozen bundles, backbone shapes and Grad-CAM."""

import numpy as np
import pytest
import torch

from tb_screening.config import load_model_config
from tb_screening.evaluation.calibration import IsotonicCalibrator
from tb_screening.models import DEFAULT_SPECS
from tb_screening.models.backbone_factory import (
    BackboneResolutionError,
    BackboneSpec,
    apply_partial_finetuning,
    create_backbone,
    get_module,
    gradcam_layer_name,
    last_spatial_module,
    resolve_timm_name,
)
from tb_screening.models.lightgbm_head import (
    LightGBMConfigError,
    build_params,
    fit_booster,
    load_booster,
    predict_raw,
    sample_trial,
    save_booster,
    scale_pos_weight,
    sigmoid,
    validate_params,
)
from tb_screening.models.proposed import FrozenModelError, FrozenScreeningModel, cnn_for
from tb_screening.reproducibility import atomic_write_json, sha256_file

SMALL_SPACE = {
    "num_boost_round": [30, 40],
    "learning_rate": [0.1, 0.1],
    "max_depth": [3, 3],
    "num_leaves": [4, 8],
    "min_data_in_leaf": [5, 5],
    "feature_fraction": [0.9, 0.9],
    "min_gain_to_split": [0.0, 0.0],
    "lambda_l2": [0.0, 0.0],
}


@pytest.fixture()
def xy(rng):
    y = np.repeat([0, 1], 60)
    x = rng.normal(size=(120, 6)) + y[:, None] * 1.5
    return x.astype(np.float32), y


def test_goss_bagging_conflict_and_leaf_cap():
    with pytest.raises(LightGBMConfigError):
        validate_params(
            {"data_sample_strategy": "goss", "bagging_fraction": 0.8, "bagging_freq": 1}
        )
    with pytest.raises(LightGBMConfigError):
        validate_params(
            {"data_sample_strategy": "bagging", "bagging_fraction": 0.8, "bagging_freq": 0}
        )
    with pytest.raises(LightGBMConfigError):
        validate_params({"max_depth": 3, "num_leaves": 63})
    with pytest.raises(LightGBMConfigError):
        validate_params({"num_leaves": 1})
    validate_params(
        {
            "data_sample_strategy": "goss",
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "max_depth": 8,
            "num_leaves": 63,
        }
    )


def test_build_params_casts_and_caps(rng):
    trial = sample_trial(rng, {**SMALL_SPACE, "max_depth": [3.0, 3.0], "num_leaves": [20, 20]})
    params, rounds = build_params({**trial, "max_depth": 3.0}, "goss", 1, 1.0)
    assert isinstance(params["max_depth"], int) and params["num_leaves"] == 8
    assert params["bagging_freq"] == 0 and isinstance(rounds, int)
    p2, _ = build_params({**trial, "bagging_fraction": 0.8}, "bagging", 1, 2.0)
    assert p2["bagging_freq"] == 1 and p2["bagging_fraction"] == 0.8
    assert p2["scale_pos_weight"] == 2.0


def test_scale_pos_weight():
    assert scale_pos_weight(np.array([0, 0, 0, 1])) == 3.0
    with pytest.raises(ValueError):
        scale_pos_weight(np.array([1, 1]))


def test_fit_save_load_roundtrip(xy, tmp_path):
    x, y = xy
    params, rounds = build_params(
        sample_trial(np.random.default_rng(0), SMALL_SPACE), "goss", 0, 1.0
    )
    booster, hist = fit_booster(x, y, x, y, params, rounds, 5)
    assert "valid" in hist and "binary_logloss" in hist["valid"]
    path = save_booster(booster, tmp_path / "b" / "booster.txt")
    again = load_booster(path)
    assert np.allclose(predict_raw(again, x), predict_raw(booster, x))
    p = sigmoid(predict_raw(booster, x))
    assert ((p > 0.5) == y).mean() > 0.8


def _bundle(tmp_path, xy):
    x, y = xy
    params, rounds = build_params(
        sample_trial(np.random.default_rng(0), SMALL_SPACE), "goss", 0, 1.0
    )
    booster, _ = fit_booster(x, y, x, y, params, rounds, 5)
    d = tmp_path / "fusion"
    save_booster(booster, d / "booster.txt")
    cal = IsotonicCalibrator.fit(sigmoid(predict_raw(booster, x)), y)
    atomic_write_json(d / "calibrator.json", cal.to_json())
    atomic_write_json(d / "threshold.json", {"threshold": 0.5})
    return d


def test_frozen_bundle_requires_freeze_and_detects_tampering(tmp_path, xy):
    d = _bundle(tmp_path, xy)
    with pytest.raises(FrozenModelError, match="not frozen"):
        FrozenScreeningModel.load(d)
    names = ("booster.txt", "calibrator.json", "threshold.json")
    atomic_write_json(
        d / "frozen.json",
        {"model_id": "fusion", "file_sha256": {n: sha256_file(d / n) for n in names}},
    )
    model = FrozenScreeningModel.load(d)
    out = model.predict(xy[0])
    assert set(out) == {"raw_score", "raw_prob", "calibrated_prob", "prediction"}
    assert np.all((out["calibrated_prob"] >= 0) & (out["calibrated_prob"] <= 1))
    atomic_write_json(d / "threshold.json", {"threshold": 0.1})
    with pytest.raises(FrozenModelError, match="changed"):
        FrozenScreeningModel.load(d)


def test_cnn_for():
    assert cnn_for("fusion", "nfnet_f0") == "nfnet_f0"
    assert cnn_for("hog", "convnextv2") is None
    assert cnn_for("inceptionv3", "convnextv2") == "inceptionv3"


def test_yaml_specs_agree_with_module_defaults(smoke_cfg):
    for cnn_id, spec in DEFAULT_SPECS.items():
        yaml_spec = BackboneSpec.from_cfg(load_model_config(smoke_cfg, cnn_id))
        assert yaml_spec.timm_candidates == spec.timm_candidates
        assert yaml_spec.gradcam_layer == spec.gradcam_layer


def test_resolution_error():
    spec = BackboneSpec("x", "x", ("definitely_not_a_model",), "")
    with pytest.raises(BackboneResolutionError):
        resolve_timm_name(spec, pretrained=False)


@pytest.mark.slow
@pytest.mark.parametrize(
    "cnn_id,size",
    [("convnextv2", 64), ("nfnet_f0", 64), ("edgenext_small", 64), ("inceptionv3", 80)],
)
def test_backbone_shapes_embeddings_and_gradcam(smoke_cfg, cnn_id, size):
    from tb_screening.explainability.gradcam import GradCAM
    from tb_screening.features.cnn import embed, embedding_dim

    spec = BackboneSpec.from_cfg(load_model_config(smoke_cfg, cnn_id))
    model, name, data_cfg = create_backbone(spec, pretrained=False)
    assert name.split(".")[0] in spec.timm_candidates[0]
    x = torch.randn(2, 3, size, size)
    model.eval()
    with torch.no_grad():
        assert model(x).shape == (2, 2)
        emb = embed(model, x)
    assert emb.shape == (2, embedding_dim(model, size)) and torch.isfinite(emb).all()
    layer = gradcam_layer_name(model, spec, size)
    assert layer == spec.gradcam_layer
    get_module(model, layer)
    cam = GradCAM(model, layer)
    res = cam(x[:1], target_class=1)
    cam.remove()
    assert res["cam"].shape == (size, size)
    assert res["cam"].min() >= 0 and res["cam"].max() <= 1
    counts = apply_partial_finetuning(model, 0.3)
    assert 0 < counts["trainable_params"] < counts["total_params"]
    assert all(p.requires_grad for p in model.get_classifier().parameters())


@pytest.mark.slow
def test_gradcam_fallback_and_errors(smoke_cfg):
    from tb_screening.explainability.gradcam import GradCAM

    spec = BackboneSpec.from_cfg(load_model_config(smoke_cfg, "convnextv2"))
    model, _, _ = create_backbone(spec, pretrained=False)
    bad = BackboneSpec("convnextv2", "c", spec.timm_candidates, "no.such.layer")
    assert gradcam_layer_name(model, bad, 64) == last_spatial_module(model, 64)
    cam = GradCAM(model, spec.gradcam_layer)
    with pytest.raises(ValueError):
        cam(torch.zeros(2, 3, 64, 64))
    res = cam(torch.zeros(1, 3, 64, 64))
    assert np.isfinite(res["cam"]).all()
    cam.remove()
    with pytest.raises(ValueError):
        apply_partial_finetuning(model, 1.5)
