"""End-to-end orchestration: run directories, data preparation, features, fitting and freezing.

Run layout (``outputs/<run_id>/``)::

    config/       resolved config, environment, run record
    manifests/    manifest.csv, exclusions.csv, duplicates.csv, split_counts.csv, data_status.json
    cache/        preprocessed images (content+config keyed)
    checkpoints/  fine-tuned CNN weights (safetensors), history.csv, meta.json
    features/     hog.npz, cnn_<id>.npz (+ JSON sidecars with hashes)
    models/       per-variant frozen bundles (booster, calibrator, threshold, frozen.json)
    predictions/  validation/calibration/test predictions keyed by sample_id
    figures/ tables/ reports/ logs/

Every step is resume-safe: completed artifacts are detected by their recorded hashes/keys.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from tb_screening.config import config_hash, load_model_config, models_needing_cnn, public_config
from tb_screening.data.augment import AugmentConfig
from tb_screening.data.dataset import RadiographDataset, load_cached_image
from tb_screening.data.download import ensure_dataset
from tb_screening.data.duplicates import assign_duplicate_groups
from tb_screening.data.io import read_grayscale
from tb_screening.data.manifest import inventory_counts, scan_dataset, validate_manifest
from tb_screening.data.preprocess import (
    PreprocessConfig,
    estimate_noise_sigma,
    preprocess_to_cache,
    resize_pad,
)
from tb_screening.data.split import (
    LeakageError,
    assert_no_leakage,
    assign_folds,
    audit_supplied_split,
    make_leakage_safe_split,
    paper_split_feasibility,
    plan_augmentation,
    split_counts,
)
from tb_screening.data.synthetic import make_synthetic_dataset
from tb_screening.evaluation.calibration import IsotonicCalibrator
from tb_screening.evaluation.thresholds import select_threshold
from tb_screening.features.fusion import concat_features
from tb_screening.features.hog import HOGConfig, hog_matrix
from tb_screening.models.lightgbm_head import (
    PAPER_SPACE,
    build_params,
    fit_booster,
    predict_raw,
    save_booster,
    scale_pos_weight,
    sigmoid,
)
from tb_screening.models.proposed import BUNDLE_FILES, FEATURE_SOURCES, cnn_for
from tb_screening.reproducibility import (
    atomic_write_json,
    atomic_write_text,
    environment_record,
    read_json,
    seed_everything,
    sha256_file,
    sha256_json,
)
from tb_screening.training.feature_cache import load_features, save_features
from tb_screening.training.model_selection import search_lightgbm

log = logging.getLogger("tb_screening")
SUBDIRS = (
    "config",
    "manifests",
    "cache",
    "checkpoints",
    "features",
    "models",
    "predictions",
    "figures",
    "tables",
    "reports",
    "logs",
)


class SplitUnrecoverableError(RuntimeError):
    """The published split cannot be rebuilt without the authors' manifests."""


def run_dir_for(cfg: dict[str, Any]) -> Path:
    return Path(cfg["run"]["output_root"]) / f"{cfg['run']['name']}-{config_hash(cfg)}"


def _setup_logging(run_dir: Path) -> None:
    logger = logging.getLogger("tb_screening")
    logger.setLevel(logging.INFO)
    target = str((run_dir / "logs" / "run.log").resolve())
    if not any(getattr(h, "baseFilename", None) == target for h in logger.handlers):
        handler = logging.FileHandler(target, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)


def init_run(cfg: dict[str, Any], run_dir: Path | None = None) -> Path:
    run_dir = Path(run_dir or run_dir_for(cfg))
    for sub in SUBDIRS:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    _setup_logging(run_dir)
    atomic_write_text(
        run_dir / "config" / "config.yaml", yaml.safe_dump(public_config(cfg), sort_keys=False)
    )
    atomic_write_json(run_dir / "config" / "environment.json", environment_record())
    run_file = run_dir / "config" / "run.json"
    record = (
        read_json(run_file)
        if run_file.exists()
        else {
            "run_id": run_dir.name,
            "config_hash": config_hash(cfg),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config_source": cfg.get("_source"),
            "data_source": cfg["data"]["source"],
        }
    )
    atomic_write_json(run_file, record)
    return run_dir


def _device(cfg: dict[str, Any]) -> str:
    import torch

    wanted = cfg["run"].get("device", "auto")
    if wanted == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return wanted


# --------------------------------------------------------------------------- data preparation
def prepare_data(
    cfg: dict[str, Any], run_dir: Path, data_dir: str | Path | None = None, download: bool = False
) -> pd.DataFrame:
    seed = int(cfg["run"]["seed"])
    data_cfg = cfg["data"]
    if data_cfg["source"] == "synthetic":
        syn = data_cfg["synthetic"]
        raw = make_synthetic_dataset(
            run_dir / "synthetic_data", int(syn["n_per_class"]), int(syn["size"]), int(syn["seed"])
        )
    else:
        raw = ensure_dataset(Path(data_dir or data_cfg.get("raw_dir") or "data/raw"), download)
    raw = Path(raw).resolve()
    manifest, excluded, thumbs = scan_dataset(
        raw, data_cfg["class_dirs"], data_cfg["allowed_extensions"]
    )
    dup = data_cfg["duplicates"]
    manifest, pairs = assign_duplicate_groups(
        manifest,
        int(dup["phash_hamming_threshold"]),
        thumbs,
        float(dup.get("min_correlation", 0.98)),
        int(dup.get("max_group_size", 50)),
    )
    conflicts = manifest[manifest["label_conflict"]]
    if not conflicts.empty:
        excluded = pd.concat(
            [
                excluded,
                pd.DataFrame(
                    {
                        "relative_path": conflicts["relative_path"],
                        "reason": "label conflict inside duplicate group",
                    }
                ),
            ],
            ignore_index=True,
        )
    inventory = inventory_counts(manifest)
    status: dict[str, Any] = {
        "data_source": data_cfg["source"],
        "dataset_fingerprint": sha256_json(sorted(zip(manifest.relative_path, manifest.sha256))),
        "inventory_originals": inventory,
        "excluded_files": int(len(excluded)),
        "exact_duplicate_pairs": int((pairs["kind"] == "exact").sum()),
        "near_duplicate_pairs": int((pairs["kind"] == "near").sum()),
        "label_conflict_images": int(len(conflicts)),
        "patient_ids_available": bool(manifest["patient_id_if_available"].notna().any()),
        "source_metadata_available": bool(manifest["source_if_available"].notna().any()),
        "paper_split_feasibility": paper_split_feasibility(inventory),
        "split_mode": cfg["split"]["mode"],
    }
    if not status["patient_ids_available"]:
        status["patient_disjointness"] = (
            "NOT ESTABLISHED: the dataset exposes no patient identifiers; splits are disjoint by "
            "image hash and perceptual duplicate group only."
        )
    mdir = run_dir / "manifests"
    excluded.to_csv(mdir / "exclusions.csv", index=False)
    pairs.to_csv(mdir / "duplicates.csv", index=False)
    atomic_write_json(mdir / "data_location.json", {"raw_dir": str(raw)})

    if cfg["split"]["mode"] == "paper_reconstruction":
        supplied = cfg["split"].get("paper_manifest")
        if not supplied:
            status["paper_split"] = (
                "UNRECOVERABLE: the authors' split and augmentation lineage "
                "were not published; no original ids are invented."
            )
            atomic_write_json(mdir / "data_status.json", status)
            raise SplitUnrecoverableError(
                status["paper_split"] + " Use configs/leakage_safe.yaml for new evaluation."
            )
        paper = pd.read_csv(supplied)
        audit = audit_supplied_split(paper)
        status["paper_split_audit"] = audit
        atomic_write_json(mdir / "data_status.json", status)
        if audit["contaminated"] and not cfg["split"].get("allow_contaminated", False):
            raise LeakageError(f"Supplied paper split is contaminated: {audit['leakage']}")
        full = paper
    else:
        split = make_leakage_safe_split(manifest, cfg["split"], seed)
        split = assign_folds(split, int(cfg["split"]["n_folds"]), seed)
        target = cfg["split"].get("train_class_target")
        full = (
            plan_augmentation(split, target, seed)
            if cfg["split"].get("augment_train_to_balance", True)
            else split
        )
        assert_no_leakage(full)
    validate_manifest(full)
    full.to_csv(mdir / "manifest.csv", index=False)
    split_counts(full).to_csv(mdir / "split_counts.csv", index=False)
    status["manifest_sha256"] = sha256_file(mdir / "manifest.csv")
    atomic_write_json(mdir / "data_status.json", status)
    log.info("prepared %d rows (%s)", len(full), inventory)
    return full


def load_manifest(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "manifests" / "manifest.csv"
    if not path.is_file():
        raise FileNotFoundError("manifest.csv missing: run prepare-data first")
    df = pd.read_csv(path, dtype={"patient_id_if_available": object, "parent_id": object})
    df["is_augmented"] = df["is_augmented"].astype(bool)
    validate_manifest(df)
    return df


# --------------------------------------------------------------------------- preprocessing
def preprocess_run(cfg: dict[str, Any], run_dir: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    raw = Path(read_json(run_dir / "manifests" / "data_location.json")["raw_dir"])
    pre = cfg["preprocess"]
    pre_file = run_dir / "manifests" / "preprocess.json"
    sigma = pre["denoise"].get("sigma")
    if pre["denoise"]["method"] == "bm3d" and sigma in (None, "auto"):
        if pre_file.exists():
            sigma = read_json(pre_file)["sigma"]
        else:
            train = manifest[(manifest.split == "train") & ~manifest.is_augmented]
            sample = train.sample(
                n=min(len(train), int(pre["denoise"].get("sigma_sample", 64))),
                random_state=int(cfg["run"]["seed"]),
            )
            images = [
                resize_pad(read_grayscale(raw / r), int(pre["image_size"]))
                for r in sample.relative_path
            ]
            sigma = estimate_noise_sigma(images)
    pcfg = PreprocessConfig.from_cfg(pre, sigma=None if sigma in (None, "auto") else float(sigma))
    originals = manifest[~manifest.is_augmented]
    log.info("preprocessing %d originals (sigma %.4f)", len(originals), pcfg.sigma)
    mapping = preprocess_to_cache(
        list(zip(originals.sha256, originals.relative_path)),
        raw,
        run_dir / "cache" / "preprocessed",
        pcfg,
        pre.get("n_jobs"),
    )
    by_id = dict(zip(originals.sample_id, originals.sha256.map(mapping)))
    out = manifest.copy()
    out["cache_path"] = [
        by_id[p if a else s] for s, p, a in zip(out.sample_id, out.parent_id, out.is_augmented)
    ]
    atomic_write_json(
        pre_file,
        {
            "sigma": pcfg.sigma,
            "sigma_source": "estimated on training originals"
            if pre["denoise"].get("sigma") in (None, "auto")
            else "config",
            "config": pcfg.__dict__,
            "digest": pcfg.digest(),
            "pipeline_order": [
                "decode_grayscale",
                "resize_pad",
                pcfg.denoise_method,
                "clahe",
                "normalize_unit",
            ],
        },
    )
    return out


# --------------------------------------------------------------------------- features
def build_hog_features(cfg: dict[str, Any], run_dir: Path, rows: pd.DataFrame) -> Path:
    path = run_dir / "features" / "hog.npz"
    hcfg = HOGConfig.from_cfg(cfg["hog"])
    key = sha256_json(
        {
            "hog": hcfg.__dict__,
            "ids": list(rows.sample_id),
            "pre": read_json(run_dir / "manifests" / "preprocess.json")["digest"],
            "aug": cfg["augment"],
        }
    )
    if path.exists() and read_json(path.with_suffix(".json")).get("key") == key:
        return path
    log.info("computing HOG for %d rows", len(rows))
    aug = AugmentConfig.from_cfg(cfg["augment"])
    images = [load_cached_image(r, aug) for _, r in rows.iterrows()]
    save_features(
        path,
        list(rows.sample_id),
        hog_matrix(images, hcfg),
        {"key": key, "kind": "hog", "config": hcfg.__dict__},
    )
    return path


def train_cnn_features(cfg: dict[str, Any], run_dir: Path, rows: pd.DataFrame, cnn_id: str) -> Path:
    import torch
    from safetensors.torch import save_file
    from torch.utils.data import DataLoader

    from tb_screening.features.cnn import embedding_dim, extract_embeddings
    from tb_screening.models.backbone_factory import (
        BackboneSpec,
        create_backbone,
        gradcam_layer_name,
    )
    from tb_screening.training.cnn_train import finetune

    feat_path = run_dir / "features" / f"cnn_{cnn_id}.npz"
    ckpt_dir = run_dir / "checkpoints" / cnn_id
    cnn_cfg = cfg["cnn"]
    key = sha256_json(
        {
            "cnn": cnn_cfg,
            "model": load_model_config(cfg, cnn_id),
            "ids": list(rows.sample_id),
            "aug": cfg["augment"],
            "pre": read_json(run_dir / "manifests" / "preprocess.json")["digest"],
        }
    )
    if feat_path.exists() and read_json(feat_path.with_suffix(".json")).get("key") == key:
        return feat_path
    seed = int(cfg["run"]["seed"])
    seed_everything(seed)
    spec = BackboneSpec.from_cfg(load_model_config(cfg, cnn_id))
    model, timm_name, data_cfg = create_backbone(spec, bool(cnn_cfg["pretrained"]))
    size = int(cnn_cfg.get("input_size") or spec.input_size or data_cfg["input_size"][-1])
    mean, std = tuple(data_cfg["mean"]), tuple(data_cfg["std"])
    aug = AugmentConfig.from_cfg(cfg["augment"])
    train_rows, val_rows = rows[rows.split == "train"], rows[rows.split == "val"]
    train_ds = RadiographDataset(
        train_rows,
        size,
        aug,
        train_augment=bool(cnn_cfg.get("online_augmentation", True)),
        seed=seed,
        mean=mean,
        std=std,
    )
    val_ds = RadiographDataset(val_rows, size, aug, mean=mean, std=std)
    device = _device(cfg)
    log.info("fine-tuning %s (%s) at %dpx on %s", cnn_id, timm_name, size, device)
    model, history, summary = finetune(model, train_ds, val_ds, cnn_cfg, device, seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(ckpt_dir / "model.safetensors"))
    pd.DataFrame(history).to_csv(ckpt_dir / "history.csv", index=False)
    model.cpu()
    meta = {
        "model_id": cnn_id,
        "timm_name": timm_name,
        "pretrained": bool(cnn_cfg["pretrained"]),
        "pretrained_cfg": {
            k: v
            for k, v in (getattr(model, "pretrained_cfg", {}) or {}).items()
            if k in ("tag", "hf_hub_id", "url", "license", "architecture")
        },
        "input_size": size,
        "mean": mean,
        "std": std,
        "gradcam_layer": gradcam_layer_name(model, spec, size),
        "embedding_dim": embedding_dim(model, size),
        "training": summary,
        "checkpoint_sha256": sha256_file(ckpt_dir / "model.safetensors"),
        "torch": torch.__version__,
    }
    atomic_write_json(ckpt_dir / "meta.json", meta)
    loader = DataLoader(
        RadiographDataset(rows, size, aug, mean=mean, std=std),
        batch_size=int(cnn_cfg["batch_size"]),
        shuffle=False,
    )
    ids, matrix = extract_embeddings(model, loader, device)
    save_features(
        feat_path,
        ids,
        matrix,
        {
            "key": key,
            "kind": "cnn",
            "model_id": cnn_id,
            "checkpoint_sha256": meta["checkpoint_sha256"],
        },
    )
    return feat_path


# --------------------------------------------------------------------------- LightGBM variants
def _feature_tables(run_dir: Path, model_id: str, fusion_cnn: str) -> list[tuple[str, Path]]:
    paths = []
    for source in FEATURE_SOURCES[model_id]:
        name = "hog.npz" if source == "hog" else f"cnn_{cnn_for(model_id, fusion_cnn)}.npz"
        paths.append((source, run_dir / "features" / name))
    return paths


def design_matrix(run_dir: Path, model_id: str, fusion_cnn: str, ids: list[str]) -> np.ndarray:
    tables = []
    for _, path in _feature_tables(run_dir, model_id, fusion_cnn):
        fids, matrix, _ = load_features(path)
        tables.append((fids, matrix))
    return concat_features(ids, tables)


def _prediction_frame(
    rows: pd.DataFrame, raw: np.ndarray, cal: np.ndarray, thr: float, model_id: str, run_id: str
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample_id": rows.sample_id.to_numpy(),
            "true_label": rows.label.to_numpy(),
            "raw_score": raw,
            "raw_prob": sigmoid(raw),
            "calibrated_prob": cal,
            "prediction": (cal >= thr).astype(int),
            "threshold": thr,
            "model_id": model_id,
            "run_id": run_id,
            "split": rows.split.to_numpy(),
        }
    )


def fit_variant(cfg: dict[str, Any], run_dir: Path, rows: pd.DataFrame, model_id: str) -> Path:
    """Select, fit, calibrate, threshold and freeze one LightGBM variant."""
    bundle = run_dir / "models" / model_id
    fusion_cnn = cfg.get("fusion_cnn", "convnextv2")
    tables = _feature_tables(run_dir, model_id, fusion_cnn)
    feature_hashes = {p.name: read_json(p.with_suffix(".json"))["sha256"] for _, p in tables}
    manifest_sha = sha256_file(run_dir / "manifests" / "manifest.csv")
    key = sha256_json(
        {
            "lgb": cfg["lightgbm"],
            "cal": cfg["calibration"],
            "thr": cfg["threshold"],
            "features": feature_hashes,
        }
    )
    frozen = bundle / "frozen.json"
    if frozen.exists() and read_json(frozen).get("key") == key:
        return bundle
    seed = int(cfg["run"]["seed"])
    lgb_cfg = cfg["lightgbm"]
    train = rows[rows.split == "train"]
    val = rows[rows.split == "val"]
    calib = rows[rows.split == "calib"]
    calib_split = "calib"
    if calib.empty:
        calib, calib_split = val, "val"
    x_tr = design_matrix(run_dir, model_id, fusion_cnn, list(train.sample_id))
    x_va = design_matrix(run_dir, model_id, fusion_cnn, list(val.sample_id))
    x_ca = design_matrix(run_dir, model_id, fusion_cnn, list(calib.sample_id))
    y_tr, y_va, y_ca = train.label.to_numpy(), val.label.to_numpy(), calib.label.to_numpy()
    best, trials = search_lightgbm(x_tr, y_tr, x_va, y_va, train.fold.to_numpy(), lgb_cfg, seed)
    trial = {k: best[k] for k in lgb_cfg["search"]["space"]}
    params, rounds = build_params(
        trial, lgb_cfg["data_sample_strategy"], seed, scale_pos_weight(y_tr)
    )
    booster, history = fit_booster(
        x_tr, y_tr, x_va, y_va, params, rounds, int(lgb_cfg["early_stopping_rounds"])
    )
    bundle.mkdir(parents=True, exist_ok=True)
    save_booster(booster, bundle / "booster.txt")
    trials.to_csv(bundle / "search_trials.csv", index=False)
    atomic_write_json(bundle / "boosting_history.json", history)
    raw_ca = predict_raw(booster, x_ca)
    if cfg["calibration"]["method"] == "isotonic":
        calibrator = IsotonicCalibrator.fit(sigmoid(raw_ca), y_ca)
        atomic_write_json(
            bundle / "calibrator.json", {**calibrator.to_json(), "fitted_on": calib_split}
        )
        cal_ca = calibrator.transform(sigmoid(raw_ca))
    else:
        atomic_write_json(bundle / "calibrator.json", {"method": "none"})
        cal_ca = sigmoid(raw_ca)
    thr = select_threshold(y_ca, cal_ca, float(cfg["threshold"]["target_specificity"]))
    atomic_write_json(bundle / "threshold.json", {**thr, "selected_on": calib_split})
    run_id = run_dir.name
    raw_va = predict_raw(booster, x_va)
    cal_va = (
        IsotonicCalibrator.from_json(read_json(bundle / "calibrator.json")).transform(
            sigmoid(raw_va)
        )
        if cfg["calibration"]["method"] == "isotonic"
        else sigmoid(raw_va)
    )
    dev_preds = pd.concat(
        [
            _prediction_frame(val, raw_va, cal_va, thr["threshold"], model_id, run_id),
            _prediction_frame(calib, raw_ca, cal_ca, thr["threshold"], model_id, run_id)
            if calib_split == "calib"
            else pd.DataFrame(),
        ],
        ignore_index=True,
    )
    dev_preds.to_csv(run_dir / "predictions" / f"{model_id}_development.csv", index=False)
    atomic_write_json(
        frozen,
        {
            "model_id": model_id,
            "key": key,
            "run_id": run_id,
            "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "file_sha256": {n: sha256_file(bundle / n) for n in BUNDLE_FILES},
            "feature_tables": feature_hashes,
            "manifest_sha256": manifest_sha,
            "n_features": int(x_tr.shape[1]),
            "params": params,
            "num_boost_round": rounds,
            "best_iteration": int(booster.best_iteration),
            "selection": lgb_cfg["selection"],
            "best_selection_logloss": float(best["score_logloss"]),
            "fusion_cnn": fusion_cnn if model_id == "fusion" else None,
            "paper_search_space": PAPER_SPACE,
        },
    )
    log.info(
        "froze %s: %d features, best_iteration %d, threshold %.4f",
        model_id,
        x_tr.shape[1],
        booster.best_iteration,
        thr["threshold"],
    )
    return bundle


def run_training(cfg: dict[str, Any], run_dir: Path, models: list[str] | None = None) -> list[Path]:
    seed_everything(int(cfg["run"]["seed"]))
    manifest = load_manifest(run_dir)
    rows = preprocess_run(cfg, run_dir, manifest)
    rows = rows.sort_values("sample_id").reset_index(drop=True)
    wanted = models or list(cfg["models"])
    sub_cfg = {**cfg, "models": wanted}
    if any("hog" in FEATURE_SOURCES[m] for m in wanted):
        build_hog_features(cfg, run_dir, rows)
    for cnn_id in models_needing_cnn(sub_cfg):
        train_cnn_features(cfg, run_dir, rows, cnn_id)
    return [fit_variant(cfg, run_dir, rows, m) for m in wanted]
