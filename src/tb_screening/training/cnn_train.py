"""Controlled partial fine-tuning of a stock backbone with a 2-class neural head.

The neural head exists for representation learning and Grad-CAM only; screening decisions come
from LightGBM on the penultimate embedding. Every backbone uses the same policy: AdamW, fixed
learning rate and weight decay, the same unfreezing fraction, on-the-fly training augmentation,
and early stopping on validation loss (best weights restored).
"""

from __future__ import annotations

import copy
import logging
import time
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from tb_screening.data.dataset import RadiographDataset
from tb_screening.models.backbone_factory import apply_partial_finetuning, freeze_frozen_norm_stats

log = logging.getLogger(__name__)


def _run_epoch(
    model: nn.Module, loader: DataLoader, device: str, optimizer: torch.optim.Optimizer | None
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    if training:
        freeze_frozen_norm_stats(model)
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += float(loss) * len(y)
            correct += int((logits.argmax(1) == y).sum())
            seen += len(y)
    return total_loss / max(seen, 1), correct / max(seen, 1)


def finetune(
    model: nn.Module,
    train_ds: RadiographDataset,
    val_ds: RadiographDataset,
    cnn_cfg: dict[str, Any],
    device: str,
    seed: int,
) -> tuple[nn.Module, list[dict[str, Any]], dict[str, Any]]:
    """Return (model with best weights, per-epoch history, training summary)."""
    counts = apply_partial_finetuning(model, float(cnn_cfg["trainable_fraction"]))
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=float(cnn_cfg["lr"]), weight_decay=float(cnn_cfg["weight_decay"])
    )
    generator = torch.Generator().manual_seed(seed)
    batch = int(cnn_cfg["batch_size"])
    workers = int(cnn_cfg.get("num_workers", 0))
    train_loader = DataLoader(
        train_ds, batch_size=batch, shuffle=True, generator=generator, num_workers=workers
    )
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=workers)
    history: list[dict[str, Any]] = []
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    patience = int(cnn_cfg["patience"])
    start = time.perf_counter()
    for epoch in range(1, int(cnn_cfg["epochs"]) + 1):
        train_ds.set_epoch(epoch)
        tr_loss, tr_acc = _run_epoch(model, train_loader, device, optimizer)
        va_loss, va_acc = _run_epoch(model, val_loader, device, None)
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_accuracy": tr_acc,
                "val_loss": va_loss,
                "val_accuracy": va_acc,
            }
        )
        log.info(
            "epoch %d train_loss %.4f val_loss %.4f val_acc %.4f", epoch, tr_loss, va_loss, va_acc
        )
        if va_loss < best_loss - 1e-6:
            best_loss, best_epoch, stale = va_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    summary = {
        **counts,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "epochs_run": len(history),
        "seconds": round(time.perf_counter() - start, 2),
    }
    return model, history, summary
