"""Preprocessing order and ranges, augmentation determinism, HOG geometry, fusion alignment."""

import numpy as np
import pytest

from tb_screening.data import preprocess as P
from tb_screening.data.augment import AugmentConfig, augment, sample_params
from tb_screening.features.fusion import (
    FeatureAlignmentError,
    TrainOnlyStandardizer,
    align,
    concat_features,
)
from tb_screening.features.hog import HOGConfig, expected_dim, hog_descriptor, hog_matrix


def test_resize_pad_preserves_aspect():
    img = np.full((50, 100), 200, np.uint8)
    out = P.resize_pad(img, 64)
    assert out.shape == (64, 64)
    assert out[0, 32] == 0 and out[32, 32] == 200  # padded top, content centre


def test_conversions_clip_and_type():
    assert P.to_uint8(np.array([-0.5, 0.5, 2.0])).tolist() == [0, 128, 255]
    with pytest.raises(TypeError):
        P.to_float01(np.zeros(3, np.float32))
    with pytest.raises(TypeError):
        P.apply_clahe(np.zeros((8, 8), np.float32), 2.0, 8)


def test_bm3d_reduces_noise_and_validates_range(rng):
    clean = np.tile(np.linspace(0.2, 0.8, 48, dtype=np.float32), (48, 1))
    noisy = np.clip(clean + rng.normal(0, 0.08, clean.shape), 0, 1).astype(np.float32)
    den = P.bm3d_denoise(noisy, 0.08)
    assert den.dtype == np.float32 and den.min() >= 0 and den.max() <= 1
    assert np.abs(den - clean).mean() < np.abs(noisy - clean).mean()
    with pytest.raises(ValueError):
        P.bm3d_denoise(noisy * 300, 0.08)
    assert np.array_equal(P.bm3d_denoise(noisy, 0.0), noisy)
    fast = P.bm3d_denoise(noisy, 0.08, step=5, search_window=21)
    assert np.abs(fast - clean).mean() < np.abs(noisy - clean).mean()


def test_pipeline_order_resize_bm3d_clahe(monkeypatch, radiograph):
    calls = []
    monkeypatch.setattr(
        P, "resize_pad", lambda img, s: calls.append("resize") or np.zeros((s, s), np.uint8)
    )
    monkeypatch.setattr(P, "bm3d_denoise", lambda img, *a: calls.append("bm3d") or img)
    monkeypatch.setattr(P, "apply_clahe", lambda img, c, g: calls.append("clahe") or img)
    out = P.preprocess_image(radiograph, P.PreprocessConfig(image_size=32))
    assert calls == ["resize", "bm3d", "clahe"]
    assert out.dtype == np.uint8 and out.shape == (32, 32)


def test_preprocess_none_denoise_and_cache_key(radiograph):
    cfg = P.PreprocessConfig(image_size=48, denoise_method="none")
    out = P.preprocess_image(radiograph, cfg)
    assert out.shape == (48, 48) and out.dtype == np.uint8
    norm = P.normalize(out)
    assert norm.min() >= 0 and norm.max() <= 1
    assert P.cache_key("abc", cfg) != P.cache_key("abc", P.PreprocessConfig(image_size=64))
    with pytest.raises(ValueError):
        P.preprocess_image(radiograph, P.PreprocessConfig(denoise_method="median"))


def test_estimate_sigma(rng):
    img = np.clip(128 + rng.normal(0, 12, (64, 64)), 0, 255).astype(np.uint8)
    sigma = P.estimate_noise_sigma([img, img])
    assert 0.02 < sigma < 0.08
    with pytest.raises(ValueError):
        P.estimate_noise_sigma([])


def test_preprocess_to_cache(tmp_path, radiograph):
    from tb_screening.data.io import write_png

    write_png(tmp_path / "raw" / "a.png", radiograph)
    cfg = P.PreprocessConfig(image_size=32, denoise_method="none")
    mapping = P.preprocess_to_cache([("sha", "a.png")], tmp_path / "raw", tmp_path / "c", cfg, 1)
    assert (tmp_path / "c").exists() and mapping["sha"].endswith(".png")


def test_augmentation_deterministic_in_range_and_no_flip(radiograph):
    cfg = AugmentConfig()
    a, pa = augment(radiograph, 123, cfg)
    b, _ = augment(radiograph, 123, cfg)
    c, _ = augment(radiograph, 124, cfg)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a.shape == radiograph.shape and a.dtype == np.uint8
    assert abs(pa["angle"]) <= cfg.rotation_deg and cfg.scale[0] <= pa["scale"] <= cfg.scale[1]
    assert "flip" not in pa
    for seed in range(20):
        p = sample_params(np.random.default_rng(seed), cfg)
        assert abs(p["tx"]) <= cfg.translate_frac and p["crop"] >= cfg.crop_min_frac
    with pytest.raises(TypeError):
        augment(radiograph.astype(np.float32), 1, cfg)
    assert AugmentConfig.from_cfg({"scale": [0.9, 1.1], "unknown": 1}).scale == (0.9, 1.1)


def test_hog_dimension_and_finiteness(radiograph):
    cfg = HOGConfig()
    assert expected_dim(cfg) == 3780
    vec = hog_descriptor(radiograph, cfg)
    assert vec.shape == (3780,) and np.isfinite(vec).all()
    # L2-Hys (Eqs. 14-16): normalise, clip at 0.2, renormalise -> each block has unit L2 norm
    block_norms = np.linalg.norm(vec.reshape(-1, 36), axis=1)
    assert np.allclose(block_norms[block_norms > 0], 1.0, atol=1e-3)


def test_hog_constant_and_oriented_inputs():
    cfg = HOGConfig()
    flat = hog_descriptor(np.full((128, 64), 77, np.uint8), cfg)
    assert np.allclose(flat, 0)
    stripes = np.tile((np.arange(64) // 4 % 2 * 255).astype(np.uint8), (128, 1))
    vec, vis = hog_descriptor(stripes, cfg, visualize=True)
    bins = vec.reshape(-1, 9).sum(axis=0)
    assert bins.argmax() == 0  # vertical stripes -> horizontal gradients -> orientation bin 0
    assert vis.shape == (128, 64)
    glob = hog_descriptor(stripes, HOGConfig(global_l2=True))
    assert np.linalg.norm(glob) == pytest.approx(1.0, rel=1e-4)
    assert hog_matrix([stripes, stripes], cfg).shape == (2, 3780)
    with pytest.raises(TypeError):
        hog_descriptor(stripes.astype(float), cfg)


def test_fusion_alignment_and_standardizer():
    ids_a, xa = ["b", "a"], np.array([[2.0], [1.0]])
    ids_b, xb = ["a", "b"], np.array([[10.0, 11.0], [20.0, 21.0]])
    fused = concat_features(["a", "b"], [(ids_a, xa), (ids_b, xb)])
    assert fused.tolist() == [[1.0, 10.0, 11.0], [2.0, 20.0, 21.0]]
    with pytest.raises(FeatureAlignmentError):
        align(["a"], np.ones((1, 1)), ["a", "c"])
    with pytest.raises(FeatureAlignmentError):
        align(["a", "a"], np.ones((2, 1)), ["a"])
    with pytest.raises(FeatureAlignmentError):
        concat_features(["a"], [])
    s = TrainOnlyStandardizer().fit(np.array([[1.0, 5.0], [3.0, 5.0]]))
    assert s.transform(np.array([[2.0, 5.0]])).tolist() == [[0.0, 0.0]]
    s2 = TrainOnlyStandardizer.from_json(s.to_json())
    assert np.allclose(s2.scale, s.scale)
    with pytest.raises(RuntimeError):
        TrainOnlyStandardizer().transform(np.ones((1, 1)))
