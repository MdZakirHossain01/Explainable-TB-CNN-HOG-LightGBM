"""Confusion matrices (rows actual Normal/TB, columns predicted Normal/TB)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tb_screening.visualization.style import label, plt, save


def plot_confusion(
    tn: int, fp: int, fn: int, tp: int, title: str, out_dir: Path, stem: str, subtitle: str = ""
) -> list[Path]:
    matrix = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(matrix.max(), 1))
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(
            j,
            i,
            str(v),
            ha="center",
            va="center",
            fontsize=12,
            color="white" if v > matrix.max() / 2 else "black",
        )
    ax.set_xticks([0, 1], ["Normal", "TB"])
    ax.set_yticks([0, 1], ["Normal", "TB"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title + (f"\n{subtitle}" if subtitle else ""))
    return save(fig, out_dir, stem)


def plot_run_confusions(per_model: dict, out_dir: Path) -> list[Path]:
    paths = []
    for model_id, m in per_model.items():
        c = m["confusion"]
        paths += plot_confusion(
            c["tn"],
            c["fp"],
            c["fn"],
            c["tp"],
            label(model_id),
            out_dir,
            f"confusion_{model_id}",
            f"threshold {m['threshold']:.3f} (frozen on development data)",
        )
    return paths


def plot_published_confusions(counts, out_dir: Path) -> list[Path]:
    """Published counts (Figs. 4-9) re-plotted for the audit, clearly labelled as published."""
    paths = []
    for r in counts.itertuples():
        paths += plot_confusion(
            int(r.tn),
            int(r.fp),
            int(r.fn),
            int(r.tp),
            label(r.model_id),
            out_dir,
            f"published_confusion_{r.model_id}",
            f"PUBLISHED counts ({r.source})",
        )
    return paths
