"""Learning curves from persisted logs: CNN epochs and LightGBM boosting rounds (kept distinct)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tb_screening.visualization.style import label, plt, save


def plot_cnn_history(history: pd.DataFrame, model_id: str, out_dir: Path) -> list[Path]:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    a1.plot(history.epoch, history.train_accuracy, marker="o", ms=3, label="Training")
    a1.plot(history.epoch, history.val_accuracy, marker="s", ms=3, label="Validation")
    a1.set(xlabel="CNN epoch", ylabel="Accuracy (neural head)", ylim=(0, 1.02))
    a2.plot(history.epoch, history.train_loss, marker="o", ms=3, label="Training")
    a2.plot(history.epoch, history.val_loss, marker="s", ms=3, label="Validation")
    a2.set(xlabel="CNN epoch", ylabel="Cross-entropy loss")
    a1.legend()
    fig.suptitle(f"{label(model_id)}: CNN fine-tuning (neural head, not the LightGBM decision)")
    return save(fig, out_dir, f"cnn_curves_{model_id}")


def plot_boosting_history(
    history: dict, model_id: str, best_iteration: int, out_dir: Path
) -> list[Path]:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for split, style in (("train", "-"), ("valid", "--")):
        if split in history:
            a1.plot(history[split]["binary_logloss"], style, label=split)
            if "auc" in history[split]:
                a2.plot(history[split]["auc"], style, label=split)
    for ax in (a1, a2):
        if best_iteration:
            ax.axvline(best_iteration - 1, color="grey", lw=0.8, ls=":")
        ax.set_xlabel("LightGBM boosting round")
    a1.set_ylabel("Binary log loss")
    a2.set_ylabel("AUROC")
    a1.legend()
    fig.suptitle(f"{label(model_id)}: LightGBM boosting curves (dotted = selected iteration)")
    return save(fig, out_dir, f"boosting_curves_{model_id}")
