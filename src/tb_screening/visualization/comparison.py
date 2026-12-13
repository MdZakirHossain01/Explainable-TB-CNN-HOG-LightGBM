"""Metric bars with Wilson CIs, paired-difference forest plot, and published-vs-derived audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tb_screening.visualization.style import MODEL_COLORS, label, ordered, plt, save


def plot_metric_bars(per_model: dict, out_dir: Path) -> list[Path]:
    metrics = ["accuracy", "sensitivity", "specificity"]
    models = ordered(per_model)
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), sharey=False)
    for ax, metric in zip(axes, metrics):
        vals, lows, highs = [], [], []
        for m in models:
            c = per_model[m]["confusion"]
            v = c[metric] or 0.0
            lo, hi = c[f"{metric}_ci"] or (v, v)
            vals.append(100 * v)
            lows.append(max(0.0, 100 * (v - lo)))
            highs.append(max(0.0, 100 * (hi - v)))
        x = np.arange(len(models))
        ax.bar(x, vals, color=[MODEL_COLORS.get(m) for m in models])
        ax.errorbar(x, vals, yerr=[lows, highs], fmt="none", ecolor="grey", capsize=3)
        ax.set_xticks(x, [label(m) for m in models], rotation=45, ha="right")
        ax.set_ylabel(f"{metric.capitalize()} (%)")
        ax.set_ylim(max(0.0, min(vals) - 10), 100.5)
        ax.set_title(f"{metric.capitalize()}, 95% Wilson CI")
    return save(fig, out_dir, "metric_bars_wilson")


def plot_forest(paired: list[dict], out_dir: Path, metric: str = "accuracy") -> list[Path]:
    rows = [
        (r["comparator"], r["bootstrap"].get(metric)) for r in paired if metric in r["bootstrap"]
    ]
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(5.0, 0.5 + 0.45 * len(rows)))
    for i, (comp, b) in enumerate(rows):
        ax.errorbar(
            100 * b["difference"],
            i,
            xerr=[
                [max(0.0, 100 * (b["difference"] - b["ci_low"]))],
                [max(0.0, 100 * (b["ci_high"] - b["difference"]))],
            ],
            fmt="o",
            color=MODEL_COLORS.get(comp),
            capsize=3,
        )
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)), [f"fusion - {label(c)}" for c, _ in rows])
    ax.set_xlabel(f"Difference in {metric} (percentage points), paired bootstrap 95% CI")
    ax.set_title("Paired effect sizes on identical test images")
    return save(fig, out_dir, f"forest_{metric}")


def plot_published_vs_derived(table_vs: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Audit figure: Table 2 value minus count-derived value, per model and metric."""
    pivot = table_vs.pivot(index="model_id", columns="metric", values="difference")
    pivot = pivot.loc[ordered(pivot.index)]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    vmax = float(np.nanmax(np.abs(pivot.to_numpy()))) or 1.0
    im = ax.imshow(pivot.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(pivot.to_numpy()):
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(pivot.shape[1]), list(pivot.columns))
    ax.set_yticks(range(pivot.shape[0]), [label(m) for m in pivot.index])
    fig.colorbar(im, ax=ax, label="Table 2 minus count-derived (pp)")
    ax.set_title("Published Table 2 vs. metrics derived from published confusion counts")
    return save(fig, out_dir, "audit_table2_minus_counts")
