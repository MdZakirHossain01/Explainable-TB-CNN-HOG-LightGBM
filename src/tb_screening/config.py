"""YAML configuration loading, inheritance and validation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from tb_screening.reproducibility import sha256_json

MODEL_IDS = ("fusion", "hog", "convnextv2", "nfnet_f0", "edgenext_small", "inceptionv3")
CNN_IDS = ("convnextv2", "nfnet_f0", "edgenext_small", "inceptionv3")
REQUIRED_SECTIONS = (
    "run",
    "data",
    "split",
    "preprocess",
    "augment",
    "hog",
    "cnn",
    "lightgbm",
    "calibration",
    "threshold",
    "stats",
    "models",
)
SPLIT_MODES = ("leakage_safe", "paper_reconstruction")
DENOISE_METHODS = ("bm3d", "none")
SAMPLE_STRATEGIES = ("goss", "bagging")


class ConfigError(ValueError):
    """Raised when a configuration is missing a section or holds an invalid value."""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict where ``override`` recursively replaces values in ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config root must be a mapping: {path}")
    return data


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a config, resolving ``extends:`` chains relative to the file, then validate."""
    path = Path(path).resolve()
    raw = _read_yaml(path)
    parent = raw.pop("extends", None)
    cfg = load_config_unvalidated(path.parent / parent) if parent else {}
    cfg = deep_merge(cfg, raw)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg.setdefault("model_config_dir", str(_default_model_dir(path)))
    cfg["_source"] = str(path.name)
    validate_config(cfg)
    return cfg


def _default_model_dir(path: Path) -> Path:
    """First ``models/`` folder next to the config or any config it extends."""
    current: Path | None = path
    while current is not None:
        candidate = current.parent / "models"
        if candidate.is_dir():
            return candidate
        parent = _read_yaml(current).get("extends")
        current = (current.parent / parent).resolve() if parent else None
    return path.parent / "models"


def load_config_unvalidated(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    raw = _read_yaml(path)
    parent = raw.pop("extends", None)
    base = load_config_unvalidated(path.parent / parent) if parent else {}
    return deep_merge(base, raw)


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


def _fraction(value: Any, name: str, allow_zero: bool = False) -> None:
    low_ok = value >= 0 if allow_zero else value > 0
    _require(
        isinstance(value, (int, float)) and low_ok and value < 1,
        f"{name} must be a fraction in {'[0' if allow_zero else '(0'}, 1); got {value!r}",
    )


def validate_config(cfg: dict[str, Any]) -> None:
    """Fail fast with an actionable message on any invalid setting."""
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    _require(not missing, f"Config is missing required sections: {missing}")

    models = cfg["models"]
    _require(isinstance(models, list) and models, "`models` must be a non-empty list")
    unknown = [m for m in models if m not in MODEL_IDS]
    _require(not unknown, f"Unknown model ids {unknown}; valid ids are {list(MODEL_IDS)}")
    _require(
        cfg.get("fusion_cnn", "convnextv2") in CNN_IDS,
        f"fusion_cnn must be one of {list(CNN_IDS)}",
    )

    split = cfg["split"]
    _require(split.get("mode") in SPLIT_MODES, f"split.mode must be one of {list(SPLIT_MODES)}")
    test = split.get("test", {})
    _require(test.get("mode") in ("fraction", "counts"), "split.test.mode: fraction|counts")
    if test["mode"] == "fraction":
        _fraction(test.get("fraction"), "split.test.fraction")
    else:
        counts = test.get("counts", {})
        _require(
            isinstance(counts, dict) and counts and all(int(v) > 0 for v in counts.values()),
            "split.test.counts must map class names to positive integers",
        )
    _fraction(split.get("val_fraction"), "split.val_fraction")
    _fraction(split.get("calib_fraction"), "split.calib_fraction", allow_zero=True)
    _require(int(split.get("n_folds", 5)) >= 2, "split.n_folds must be >= 2")

    pre = cfg["preprocess"]
    _require(int(pre.get("image_size", 0)) >= 32, "preprocess.image_size must be >= 32")
    _require(
        pre.get("denoise", {}).get("method") in DENOISE_METHODS,
        f"preprocess.denoise.method must be one of {list(DENOISE_METHODS)}",
    )
    clahe = pre.get("clahe", {})
    _require(float(clahe.get("clip_limit", 0)) > 0, "preprocess.clahe.clip_limit must be > 0")
    _require(int(clahe.get("tile_grid", 0)) >= 1, "preprocess.clahe.tile_grid must be >= 1")

    hog = cfg["hog"]
    h, w = hog.get("resize_hw", [0, 0])
    ppc, cpb = int(hog.get("pixels_per_cell", 0)), int(hog.get("cells_per_block", 0))
    _require(ppc > 0 and cpb > 0, "hog.pixels_per_cell and hog.cells_per_block must be > 0")
    _require(h // ppc >= cpb and w // ppc >= cpb, "hog.resize_hw too small for one HOG block")

    lgb_cfg = cfg["lightgbm"]
    strategy = lgb_cfg.get("data_sample_strategy")
    _require(
        strategy in SAMPLE_STRATEGIES,
        f"lightgbm.data_sample_strategy must be one of {list(SAMPLE_STRATEGIES)}",
    )
    _require(
        lgb_cfg.get("selection") in ("holdout_val", "cv"),
        "lightgbm.selection must be holdout_val or cv",
    )
    _require(int(lgb_cfg.get("search", {}).get("n_trials", 0)) >= 1, "lightgbm.search.n_trials>=1")

    target = cfg["threshold"].get("target_specificity")
    _require(
        isinstance(target, (int, float)) and 0 < target <= 1,
        "threshold.target_specificity must be in (0, 1]",
    )
    _require(
        cfg["calibration"].get("method") in ("isotonic", "none"),
        "calibration.method must be isotonic or none",
    )
    _require(int(cfg["stats"].get("bootstrap_resamples", 0)) >= 1, "stats.bootstrap_resamples>=1")
    _require(int(cfg["run"].get("seed", -1)) >= 0, "run.seed must be a non-negative integer")


def public_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Config without private bookkeeping keys or machine-specific absolute paths."""
    out = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "model_config_dir"}
    data = dict(out.get("data", {}))
    if data.get("raw_dir"):
        data["raw_dir"] = "<local>"
    out["data"] = data
    return out


EXECUTION_ONLY = (("preprocess", "n_jobs"), ("cnn", "num_workers"), ("run", "device"))


def config_hash(cfg: dict[str, Any], length: int = 12) -> str:
    """Hash of the method-defining config; execution resources (worker counts, device) excluded."""
    view = copy.deepcopy(public_config(cfg))
    for section, key in EXECUTION_ONLY:
        view.get(section, {}).pop(key, None)
    return sha256_json(view)[:length]


def load_model_config(cfg: dict[str, Any], model_id: str) -> dict[str, Any]:
    """Read ``configs/models/<model_id>.yaml`` merged with any inline override."""
    if model_id not in MODEL_IDS:
        raise ConfigError(f"Unknown model id {model_id!r}")
    path = Path(cfg["model_config_dir"]) / f"{model_id}.yaml"
    base = _read_yaml(path)
    inline = cfg.get("model_overrides", {}).get(model_id, {})
    merged = deep_merge(base, inline)
    _require(merged.get("id") == model_id, f"{path} declares id {merged.get('id')!r}")
    return merged


def models_needing_cnn(cfg: dict[str, Any]) -> list[str]:
    """CNN backbones that must be fine-tuned for the requested model variants."""
    needed: list[str] = []
    for model_id in cfg["models"]:
        cnn = cfg.get("fusion_cnn", "convnextv2") if model_id == "fusion" else model_id
        if cnn in CNN_IDS and cnn not in needed:
            needed.append(cnn)
    return needed
