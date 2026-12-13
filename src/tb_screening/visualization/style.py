"""Shared figure style: colour-blind-safe Okabe-Ito palette, one fixed colour per model."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODEL_ORDER = ["fusion", "hog", "convnextv2", "nfnet_f0", "edgenext_small", "inceptionv3"]
MODEL_LABELS = {
    "fusion": "CNN+HOG fusion (proposed)",
    "hog": "HOG",
    "convnextv2": "ConvNeXt V2",
    "nfnet_f0": "NFNet-F0",
    "edgenext_small": "EdgeNeXt-Small",
    "inceptionv3": "Inception V3",
}
MODEL_COLORS = {
    "fusion": "#000000",
    "hog": "#E69F00",
    "convnextv2": "#0072B2",
    "nfnet_f0": "#009E73",
    "edgenext_small": "#CC79A7",
    "inceptionv3": "#D55E00",
}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "svg.hashsalt": "tb-screening",
        "pdf.fonttype": 42,
    }
)


def save(fig, out_dir: Path, stem: str) -> list[Path]:
    """Save PNG (300 dpi) and SVG; return paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kwargs in (("png", {"dpi": 300}), ("svg", {"metadata": {"Date": None}})):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, **kwargs)
        paths.append(path)
    plt.close(fig)
    return paths


def label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


def ordered(models) -> list[str]:
    models = list(models)
    return [m for m in MODEL_ORDER if m in models] + [m for m in models if m not in MODEL_ORDER]
