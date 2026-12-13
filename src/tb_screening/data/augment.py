"""Anatomy-preserving augmentation (paper Section 2.4).

Small rotation (about +/-5-7 deg), isotropic scale 0.95-1.05, translation up to 5% of the field of
view, shear up to 5 deg, constrained crops that keep apices and costophrenic angles, brightness and
contrast jitter (+/-10-15%) and mild gamma. No flips (laterality), no elastic warps, no test-time
augmentation. Operates on the uint8 CLAHE output, before final normalisation. Deterministic given a
seed, so every offline child records ``transform_seed`` and can be regenerated exactly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class AugmentConfig:
    rotation_deg: float = 6.0
    scale: tuple[float, float] = (0.95, 1.05)
    translate_frac: float = 0.05
    shear_deg: float = 5.0
    crop_min_frac: float = 0.92
    brightness: float = 0.12
    contrast: float = 0.12
    gamma: tuple[float, float] = (0.9, 1.1)

    @classmethod
    def from_cfg(cls, aug: dict[str, Any]) -> AugmentConfig:
        known = {k: v for k, v in aug.items() if k in cls.__dataclass_fields__}
        for key in ("scale", "gamma"):
            if key in known:
                known[key] = tuple(float(x) for x in known[key])
        return cls(**known)


def sample_params(rng: np.random.Generator, cfg: AugmentConfig) -> dict[str, float]:
    return {
        "angle": float(rng.uniform(-cfg.rotation_deg, cfg.rotation_deg)),
        "scale": float(rng.uniform(*cfg.scale)),
        "tx": float(rng.uniform(-cfg.translate_frac, cfg.translate_frac)),
        "ty": float(rng.uniform(-cfg.translate_frac, cfg.translate_frac)),
        "shear": float(rng.uniform(-cfg.shear_deg, cfg.shear_deg)),
        "crop": float(rng.uniform(cfg.crop_min_frac, 1.0)),
        "crop_jx": float(rng.uniform(-0.5, 0.5)),
        "crop_jy": float(rng.uniform(-0.5, 0.5)),
        "brightness": float(rng.uniform(-cfg.brightness, cfg.brightness)),
        "contrast": float(rng.uniform(1 - cfg.contrast, 1 + cfg.contrast)),
        "gamma": float(rng.uniform(*cfg.gamma)),
    }


def _affine(image: np.ndarray, p: dict[str, float]) -> np.ndarray:
    h, w = image.shape
    center = (w / 2.0, h / 2.0)
    rot = cv2.getRotationMatrix2D(center, p["angle"], p["scale"])
    rot = np.vstack([rot, [0.0, 0.0, 1.0]])
    shear = np.array(
        [[1.0, np.tan(np.deg2rad(p["shear"])), -np.tan(np.deg2rad(p["shear"])) * center[1]],
         [0.0, 1.0, 0.0],
         [0.0, 0.0, 1.0]]
    )
    shift = np.array([[1.0, 0.0, p["tx"] * w], [0.0, 1.0, p["ty"] * h], [0.0, 0.0, 1.0]])
    matrix = (shift @ shear @ rot)[:2]
    return cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )


def _constrained_crop(image: np.ndarray, p: dict[str, float]) -> np.ndarray:
    """Crop ``crop`` of each side with at most half the slack as jitter, then resize back.

    With crop >= 0.92 at most 8% of each dimension is removed, split around the centre, so lung
    apices and costophrenic angles of a centred radiograph stay inside the field of view.
    """
    h, w = image.shape
    ch, cw = max(8, int(round(h * p["crop"]))), max(8, int(round(w * p["crop"])))
    slack_y, slack_x = h - ch, w - cw
    y0 = int(round(slack_y / 2 + p["crop_jy"] * slack_y / 2))
    x0 = int(round(slack_x / 2 + p["crop_jx"] * slack_x / 2))
    y0, x0 = min(max(y0, 0), slack_y), min(max(x0, 0), slack_x)
    crop = image[y0 : y0 + ch, x0 : x0 + cw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def _photometric(image: np.ndarray, p: dict[str, float]) -> np.ndarray:
    x = image.astype(np.float32) / 255.0
    x = (x - 0.5) * p["contrast"] + 0.5 + p["brightness"]
    x = np.clip(x, 0.0, 1.0) ** p["gamma"]
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def apply_augmentation(image: np.ndarray, params: dict[str, float]) -> np.ndarray:
    if image.dtype != np.uint8 or image.ndim != 2:
        raise TypeError("augmentation expects a 2-D uint8 image")
    out = _affine(image, params)
    out = _constrained_crop(out, params)
    return _photometric(out, params)


def augment(image: np.ndarray, seed: int, cfg: AugmentConfig) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministically augment ``image`` from ``seed``; return (image, parameters)."""
    params = sample_params(np.random.default_rng(int(seed)), cfg)
    return apply_augmentation(image, params), {**params, "config": asdict(cfg)}
