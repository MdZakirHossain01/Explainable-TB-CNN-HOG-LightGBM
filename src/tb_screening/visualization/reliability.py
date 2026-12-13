"""Reliability diagrams before and after isotonic calibration."""

from __future__ import annotations

from pathlib import Path

from tb_screening.visualization.style import label, plt, save


def plot_reliability(per_model: dict, model_id: str, out_dir: Path) -> list[Path]:
    m = per_model[model_id]
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8, label="Perfect calibration")
    for key, name, marker in (
        ("reliability_raw", "raw", "o"),
        ("reliability_calibrated", "calibrated", "s"),
    ):
        pts = [(b["mean_predicted"], b["observed_rate"]) for b in m[key] if b["count"]]
        score_key = "raw" if name == "raw" else "calibrated"
        ece, brier = m[score_key]["ece"], m[score_key]["brier"]
        ax.plot(*zip(*pts), marker=marker, ms=4, label=f"{name} (ECE {ece:.3f}, Brier {brier:.3f})")
    ax.set(
        xlabel="Mean predicted probability (TB)",
        ylabel="Observed TB fraction",
        xlim=(0, 1),
        ylim=(0, 1),
        title=f"{label(model_id)}: reliability, test set",
    )
    ax.legend(loc="upper left", fontsize=7)
    return save(fig, out_dir, f"reliability_{model_id}")
