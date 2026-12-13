"""Architecture diagrams drawn in code from measured shapes (no copied artwork).

* leaf-wise vs level-wise tree growth (schematic, cf. paper Fig. 1)
* end-to-end pipeline (cf. paper Fig. 2, with BM3D as specified in Section 2.3)
* proposed architecture with measured tensor shapes (cf. paper Fig. 3)
* one topology diagram per stock backbone, from the instantiated timm module
* HOG block pipeline
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from torch import nn

from tb_screening.features.hog import HOGConfig, expected_dim
from tb_screening.visualization.style import plt, save

EXPAND = {"stages", "blocks", "layers", "features"}


def _box(ax, x, y, w, h, text, color="#E8F1FA", edge="#0072B2", fontsize=7.5):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02",
            facecolor=color,
            edgecolor=edge,
            lw=1.0,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, wrap=True)


def _arrow(ax, p0, p1):
    ax.add_patch(
        FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#333333")
    )


def _canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def plot_leafwise_vs_levelwise(out_dir: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    trees = {
        "Level-wise (depth by depth)": [
            ((0.5, 0.9), (0.25, 0.6)),
            ((0.5, 0.9), (0.75, 0.6)),
            ((0.25, 0.6), (0.12, 0.3)),
            ((0.25, 0.6), (0.38, 0.3)),
            ((0.75, 0.6), (0.62, 0.3)),
            ((0.75, 0.6), (0.88, 0.3)),
        ],
        "Leaf-wise (expand max-gain leaf, depth-capped)": [
            ((0.5, 0.9), (0.3, 0.65)),
            ((0.5, 0.9), (0.7, 0.65)),
            ((0.3, 0.65), (0.15, 0.4)),
            ((0.3, 0.65), (0.45, 0.4)),
            ((0.45, 0.4), (0.35, 0.15)),
            ((0.45, 0.4), (0.55, 0.15)),
        ],
    }
    for ax, (title, edges) in zip(axes, trees.items()):
        nodes = {p for e in edges for p in e}
        parents = {e[0] for e in edges}
        for a, b in edges:
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#333333", lw=1)
        for n in nodes:
            ax.scatter(
                *n,
                s=260,
                zorder=3,
                edgecolor="#333333",
                color="#F2C9C9" if n in parents else "#6A5ACD",
            )
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    fig.text(
        0.5, 0.01, "Schematic only: pink = split node, purple = leaf.", ha="center", fontsize=7
    )
    return save(fig, out_dir, "diagram_leafwise_vs_levelwise")


def plot_pipeline(out_dir: Path, pre: dict[str, Any], hog_dim: int, fusion_cnn: str) -> list[Path]:
    fig, ax = _canvas(12.2, 3.4)
    steps = [
        ("Chest radiograph\n(grayscale)", 0.95),
        (f"Resize + pad\n{pre['image_size']}x{pre['image_size']}", 2.5),
        (f"Denoise\n{pre['denoise']['method'].upper()}", 4.05),
        (f"CLAHE\nclip {pre['clahe']['clip_limit']}, grid {pre['clahe']['tile_grid']}", 5.6),
        ("Normalise\n[0, 1]", 7.15),
    ]
    w = 1.35
    for text, x in steps:
        _box(ax, x, 1.7, w, 0.85, text)
    for (_, x0), (_, x1) in zip(steps, steps[1:]):
        _arrow(ax, (x0 + w / 2, 1.7), (x1 - w / 2, 1.7))
    _box(ax, 9.05, 2.6, 1.9, 0.75, f"CNN branch\n{fusion_cnn} pre-logits", "#E6F4EA", "#009E73")
    _box(ax, 9.05, 0.8, 1.9, 0.75, f"HOG branch\n{hog_dim}-d", "#FFF4E0", "#E69F00")
    _arrow(ax, (7.15 + w / 2, 1.85), (8.1, 2.45))
    _arrow(ax, (7.15 + w / 2, 1.55), (8.1, 0.95))
    _box(ax, 11.35, 1.7, 1.45, 1.0, "Concatenate\n-> LightGBM\n(GOSS, EFB,\nleaf-wise)")
    _arrow(ax, (10.0, 2.5), (10.62, 1.95))
    _arrow(ax, (10.0, 0.9), (10.62, 1.45))
    ax.text(
        11.35,
        1.05,
        "isotonic calibration\n-> frozen threshold\n-> TB / Normal",
        ha="center",
        va="top",
        fontsize=7,
    )
    ax.text(
        9.05,
        3.2,
        "Grad-CAM from CNN branch (explanation only)",
        ha="center",
        fontsize=7,
        color="#009E73",
    )
    return save(fig, out_dir, "diagram_pipeline")


def measure_backbone(model: nn.Module, input_size: int) -> list[dict[str, Any]]:
    """Output shape and parameter count of each top-level (or stage-level) module."""
    targets: list[tuple[str, nn.Module]] = []
    for name, child in model.named_children():
        if name in EXPAND and len(list(child.children())) > 1:
            targets += [(f"{name}.{n}", c) for n, c in child.named_children()]
        else:
            targets.append((name, child))
    shapes: dict[str, tuple] = {}
    hooks = [
        m.register_forward_hook(
            lambda _m, _i, out, n=n: shapes.__setitem__(
                n, tuple(out.shape) if isinstance(out, torch.Tensor) else None
            )
        )
        for n, m in targets
    ]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, input_size, input_size))
    for h in hooks:
        h.remove()
    return [
        {
            "name": n,
            "type": type(m).__name__,
            "output_shape": shapes.get(n),
            "params": int(sum(p.numel() for p in m.parameters())),
        }
        for n, m in targets
    ]


def plot_backbone(
    layers: list[dict[str, Any]], title: str, input_size: int, out_dir: Path, stem: str
) -> list[Path]:
    rows = [
        {"name": "input", "type": "", "output_shape": (1, 3, input_size, input_size), "params": 0}
    ] + layers
    height = 0.42 * len(rows) + 0.8
    fig, ax = _canvas(6.0, height)
    for i, row in enumerate(rows):
        y = height - 0.6 - 0.42 * i
        shape = "x".join(str(s) for s in row["output_shape"][1:]) if row["output_shape"] else "-"
        params = f"{row['params'] / 1e6:.2f} M" if row["params"] else ""
        kind = f"  [{row['type']}]" if row["type"] else ""
        _box(
            ax,
            3.0,
            y,
            5.4,
            0.32,
            f"{row['name']}{kind}   ->  {shape}   {params}",
            fontsize=7,
        )
        if i:
            _arrow(ax, (3.0, y + 0.26), (3.0, y + 0.17))
    ax.set_title(title, fontsize=9)
    return save(fig, out_dir, stem)


def plot_hog_pipeline(cfg: HOGConfig, out_dir: Path) -> list[Path]:
    h, w = cfg.resize_hw
    cy, cx = h // cfg.pixels_per_cell, w // cfg.pixels_per_cell
    by, bx = cy - cfg.cells_per_block + 1, cx - cfg.cells_per_block + 1
    steps = [
        f"Preprocessed image\nresized to {w}x{h} (WxH)",
        "Gradients\n(centred differences)",
        f"{cfg.pixels_per_cell}x{cfg.pixels_per_cell}-px cells\n{cx}x{cy} grid, "
        f"{cfg.orientations} bins",
        f"{cfg.cells_per_block}x{cfg.cells_per_block}-cell blocks\n{bx}x{by} overlapping",
        f"{cfg.block_norm} per block\n(clip 0.2, renormalise)",
        f"Concatenate\n{expected_dim(cfg)}-d vector",
    ]
    fig, ax = _canvas(10, 1.6)
    for i, text in enumerate(steps):
        _box(ax, 0.85 + i * 1.66, 0.8, 1.45, 0.95, text, "#FFF4E0", "#E69F00", 7)
        if i:
            _arrow(ax, (0.85 + (i - 1) * 1.66 + 0.73, 0.8), (0.85 + i * 1.66 - 0.73, 0.8))
    return save(fig, out_dir, "diagram_hog_pipeline")


def plot_proposed(
    out_dir: Path, cnn_name: str, input_size: int, emb_dim: int, hog_dim: int, pre_size: int
) -> list[Path]:
    fig, ax = _canvas(10.5, 4.2)
    _box(ax, 1.1, 2.0, 1.8, 0.9, f"Preprocessed CXR\n{pre_size}x{pre_size}x1 uint8")
    _box(
        ax,
        3.9,
        3.0,
        2.8,
        0.95,
        f"{cnn_name}\ninput 3x{input_size}x{input_size}\n(gray replicated, ImageNet norm)",
        "#E6F4EA",
        "#009E73",
    )
    _box(ax, 3.9, 1.0, 2.8, 0.9, "HOG\ninput 128x64x1", "#FFF4E0", "#E69F00")
    _box(ax, 6.65, 3.0, 1.7, 0.75, f"pre-logits\n{emb_dim}-d", "#E6F4EA", "#009E73")
    _box(ax, 6.65, 1.0, 1.7, 0.75, f"descriptor\n{hog_dim}-d", "#FFF4E0", "#E69F00")
    _box(ax, 9.25, 2.0, 1.8, 1.25, f"concat\n{emb_dim + hog_dim}-d\n-> LightGBM\n-> p(TB)")
    _box(
        ax, 3.9, 3.85, 2.8, 0.38, "2-class neural head -> Grad-CAM only", "#FFFFFF", "#999999", 6.5
    )
    for a, b in [
        ((2.0, 2.2), (2.5, 2.85)),
        ((2.0, 1.8), (2.5, 1.15)),
        ((5.3, 3.0), (5.8, 3.0)),
        ((5.3, 1.0), (5.8, 1.0)),
        ((7.5, 3.0), (8.35, 2.35)),
        ((7.5, 1.0), (8.35, 1.65)),
    ]:
        _arrow(ax, a, b)
    ax.set_title("Proposed CNN+HOG -> LightGBM model (shapes measured from the instantiated model)")
    return save(fig, out_dir, "diagram_proposed_architecture")
