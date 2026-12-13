"""ROC and precision-recall overlays from persisted test probabilities."""

from __future__ import annotations

from pathlib import Path

from tb_screening.visualization.style import MODEL_COLORS, label, ordered, plt, save


def plot_roc(
    per_model: dict, out_dir: Path, models: list[str] | None = None, stem: str = "roc_all_models"
) -> list[Path]:
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    for m in ordered(models or per_model):
        roc = per_model[m]["roc"]
        if roc is None:
            continue
        auc = per_model[m]["raw"]["auroc"]
        ax.plot(
            roc["fpr"],
            roc["tpr"],
            color=MODEL_COLORS.get(m),
            lw=1.4,
            label=f"{label(m)} (AUROC {auc:.4f})",
        )
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8, label="Chance")
    ax.set(
        xlabel="False-positive rate (1 - specificity)",
        ylabel="True-positive rate (sensitivity)",
        xlim=(0, 1),
        ylim=(0, 1.01),
        title="ROC, held-out test set",
    )
    ax.legend(loc="lower right")
    return save(fig, out_dir, stem)


def plot_pr(per_model: dict, out_dir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    for m in ordered(per_model):
        pr = per_model[m]["pr"]
        if pr is None:
            continue
        ap = per_model[m]["raw"]["average_precision"]
        ax.plot(
            pr["recall"],
            pr["precision"],
            color=MODEL_COLORS.get(m),
            lw=1.4,
            label=f"{label(m)} (AP {ap:.4f})",
        )
    ax.set(
        xlabel="Recall (sensitivity)",
        ylabel="Precision (PPV)",
        xlim=(0, 1),
        ylim=(0, 1.01),
        title="Precision-recall, held-out test set",
    )
    ax.legend(loc="lower left")
    return save(fig, out_dir, "pr_all_models")


def plot_threshold_tradeoff(per_model: dict, model_id: str, out_dir: Path) -> list[Path]:
    rows = per_model[model_id]["operating_curve"]
    thr = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(thr, [r["sensitivity"] for r in rows], label="Sensitivity")
    ax.plot(thr, [r["specificity"] for r in rows], label="Specificity")
    ax.plot(thr, [r["referral_rate"] for r in rows], ls=":", label="Referral rate")
    ax.axvline(
        per_model[model_id]["threshold"], color="grey", ls="--", lw=0.8, label="Frozen threshold"
    )
    ax.set(
        xlabel="Calibrated probability threshold",
        ylabel="Rate",
        ylim=(0, 1.02),
        title=f"{label(model_id)}: exploratory trade-off (threshold not re-selected)",
    )
    ax.legend(fontsize=7)
    return save(fig, out_dir, f"threshold_tradeoff_{model_id}")
