"""Generate every figure from persisted artifacts (audit, diagrams, run results, Grad-CAM)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from tb_screening.config import load_model_config
from tb_screening.data.augment import AugmentConfig
from tb_screening.data.dataset import load_cached_image, to_model_tensor
from tb_screening.explainability.error_analysis import select_exemplars
from tb_screening.explainability.gradcam import GradCAM
from tb_screening.explainability.hog_visualization import hog_energy_map
from tb_screening.explainability.overlay import overlay
from tb_screening.features.hog import HOGConfig, expected_dim
from tb_screening.models.proposed import cnn_for
from tb_screening.reproducibility import read_json
from tb_screening.visualization import (
    architecture,
    comparison,
    confusion,
    learning_curves,
    reliability,
    roc_pr,
)
from tb_screening.visualization.style import label, ordered, plt, save


def audit_figures(audit: dict[str, Any], out_dir: Path) -> list[Path]:
    paths = confusion.plot_published_confusions(audit["published"]["counts"], out_dir)
    paths += comparison.plot_published_vs_derived(audit["table2_vs_counts"], out_dir)
    return paths


def diagrams(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Architecture figures with shapes measured from randomly initialised stock models."""
    from tb_screening.models.backbone_factory import BackboneSpec, create_backbone

    hcfg = HOGConfig.from_cfg(cfg["hog"])
    hog_dim = expected_dim(hcfg)
    paths = architecture.plot_leafwise_vs_levelwise(out_dir)
    paths += architecture.plot_hog_pipeline(hcfg, out_dir)
    paths += architecture.plot_pipeline(
        out_dir, cfg["preprocess"], hog_dim, cfg.get("fusion_cnn", "convnextv2")
    )
    summary: dict[str, Any] = {"hog_dim": hog_dim, "backbones": {}}
    for cnn_id in ("convnextv2", "nfnet_f0", "edgenext_small", "inceptionv3"):
        spec = BackboneSpec.from_cfg(load_model_config(cfg, cnn_id))
        model, name, data_cfg = create_backbone(spec, pretrained=False)
        size = int(cfg["cnn"].get("input_size") or spec.input_size or data_cfg["input_size"][-1])
        layers = architecture.measure_backbone(model, size)
        from tb_screening.features.cnn import embedding_dim

        emb = embedding_dim(model, size)
        total = int(sum(p.numel() for p in model.parameters()))
        summary["backbones"][cnn_id] = {
            "timm_name": name,
            "input_size": size,
            "embedding_dim": emb,
            "params": total,
            "layers": layers,
        }
        paths += architecture.plot_backbone(
            layers,
            f"{spec.display_name} ({name}), {total / 1e6:.2f} M params, "
            f"pre-logits {emb}-d (stock architecture)",
            size,
            out_dir,
            f"diagram_backbone_{cnn_id}",
        )
    fc = cfg.get("fusion_cnn", "convnextv2")
    b = summary["backbones"][fc]
    paths += architecture.plot_proposed(
        out_dir,
        b["timm_name"],
        b["input_size"],
        b["embedding_dim"],
        hog_dim,
        int(cfg["preprocess"]["image_size"]),
    )
    summary["paths"] = [str(p) for p in paths]
    return summary


def gradcam_montage(
    run_dir: Path, cfg: dict[str, Any], preds: pd.DataFrame, out_dir: Path
) -> list[Path]:
    """Same Normal (TN) and TB (TP) exemplar for every model, chosen from fusion predictions."""
    import torch
    from safetensors.torch import load_file

    from tb_screening.models.backbone_factory import BackboneSpec, create_backbone

    reference = "fusion" if "fusion" in set(preds.model_id) else preds.model_id.iloc[0]
    picks = select_exemplars(preds, reference)
    manifest = pd.read_csv(run_dir / "manifests" / "manifest.csv").set_index("sample_id")
    aug = AugmentConfig.from_cfg(cfg["augment"])
    rows = [("Normal", picks["TN"]), ("TB", picks["TP"])]
    rows = [(n, s) for n, s in rows if s]
    if not rows:
        return []
    models = ordered(set(preds.model_id))
    fig, axes = plt.subplots(
        len(rows),
        len(models) + 1,
        figsize=(2.0 * (len(models) + 1), 2.2 * len(rows)),
        squeeze=False,
    )
    hcfg = HOGConfig.from_cfg(cfg["hog"])
    from tb_screening.models.proposed import FEATURE_SOURCES  # local: avoid cycle on import
    from tb_screening.training.fit import preprocess_run

    rows_df = preprocess_run(cfg, run_dir, manifest.reset_index())
    rows_df = rows_df.set_index("sample_id")
    cams: dict[str, Any] = {}
    for r, (cls_name, sid) in enumerate(rows):
        image = load_cached_image(rows_df.loc[sid].to_dict() | {"sample_id": sid}, aug)
        axes[r, 0].imshow(image, cmap="gray")
        axes[r, 0].set_title(f"{cls_name} (preprocessed)", fontsize=7)
        for c, m in enumerate(models, start=1):
            ax = axes[r, c]
            pred = preds[(preds.model_id == m) & (preds.sample_id == sid)].iloc[0]
            if FEATURE_SOURCES[m] == ("hog",):
                heat = hog_energy_map(image, hcfg, out_size=image.shape[0])
                kind = "HOG orientation energy (not Grad-CAM)"
            else:
                cnn_id = cnn_for(m, cfg.get("fusion_cnn", "convnextv2"))
                if cnn_id not in cams:
                    meta = read_json(run_dir / "checkpoints" / cnn_id / "meta.json")
                    spec = BackboneSpec.from_cfg(load_model_config(cfg, cnn_id))
                    model, _, _ = create_backbone(spec, pretrained=False)
                    model.load_state_dict(
                        load_file(str(run_dir / "checkpoints" / cnn_id / "model.safetensors"))
                    )
                    cams[cnn_id] = (GradCAM(model, meta["gradcam_layer"]), meta)
                cam, meta = cams[cnn_id]
                x = to_model_tensor(
                    image, meta["input_size"], tuple(meta["mean"]), tuple(meta["std"])
                ).unsqueeze(0)
                with torch.enable_grad():
                    res = cam(x, target_class=1 if cls_name == "TB" else 0)
                heat = res["cam"]
                kind = f"Grad-CAM {meta['gradcam_layer']}"
                if res["degenerate"] or float(heat.std()) < 1e-3:
                    kind += " (uniform/degenerate map)"
            ax.imshow(overlay(image, heat))
            ax.set_title(
                f"{label(m)}\npred {'TB' if pred.prediction else 'Normal'}"
                f" p={pred.calibrated_prob:.2f}\n{kind}",
                fontsize=5.5,
            )
        for ax in axes[r]:
            ax.axis("off")
    for cam, _ in cams.values():
        cam.remove()
    fig.suptitle(
        "CNN-branch Grad-CAM (fusion uses its CNN branch; maps do not explain the "
        "LightGBM decision)",
        fontsize=8,
    )
    return save(fig, out_dir, "gradcam_montage")


def run_figures(run_dir: Path, cfg: dict[str, Any], gradcam: bool = True) -> list[Path]:
    out = run_dir / "figures"
    metrics = read_json(run_dir / "reports" / "metrics.json")
    per_model = metrics["per_model"]
    paths: list[Path] = []
    paths += confusion.plot_run_confusions(per_model, out)
    paths += roc_pr.plot_roc(per_model, out)
    if "fusion" in per_model:
        paths += roc_pr.plot_roc(per_model, out, ["fusion"], stem="roc_fusion")
        paths += roc_pr.plot_threshold_tradeoff(per_model, "fusion", out)
    paths += roc_pr.plot_pr(per_model, out)
    for m in per_model:
        paths += reliability.plot_reliability(per_model, m, out)
        frozen = read_json(run_dir / "models" / m / "frozen.json")
        hist = read_json(run_dir / "models" / m / "boosting_history.json")
        paths += learning_curves.plot_boosting_history(hist, m, frozen["best_iteration"], out)
    for hist_path in sorted((run_dir / "checkpoints").glob("*/history.csv")):
        paths += learning_curves.plot_cnn_history(
            pd.read_csv(hist_path), hist_path.parent.name, out
        )
    paths += comparison.plot_metric_bars(per_model, out)
    for metric in ("accuracy", "auroc"):
        paths += comparison.plot_forest(metrics["paired"], out, metric)
    if gradcam:
        preds = pd.read_csv(run_dir / "predictions" / "test_predictions.csv")
        paths += gradcam_montage(run_dir, cfg, preds, out)
    return paths


def error_examples(run_dir: Path, preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in ordered(set(preds.model_id)):
        picks = select_exemplars(preds, m)
        rows.append({"model": label(m), **{k: v or "-" for k, v in picks.items()}})
    return pd.DataFrame(rows)


__all__ = ["audit_figures", "diagrams", "run_figures", "gradcam_montage", "error_examples"]
