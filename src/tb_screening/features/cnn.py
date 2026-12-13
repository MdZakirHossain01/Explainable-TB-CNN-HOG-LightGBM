"""Penultimate (pre-logits) CNN embeddings via timm's verified feature API.

``forward_features`` followed by ``forward_head(..., pre_logits=True)`` returns the pooled
representation that feeds the classifier, i.e. the classifier layer is removed.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def embed(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    features = model.forward_features(x)
    out = model.forward_head(features, pre_logits=True)
    if out.ndim != 2:
        out = torch.flatten(out, 1)
    return out


def embedding_dim(model: nn.Module, input_size: int) -> int:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        dim = int(embed(model, torch.zeros(1, 3, input_size, input_size)).shape[1])
    model.train(was_training)
    return dim


@torch.no_grad()
def extract_embeddings(
    model: nn.Module, loader: DataLoader, device: str = "cpu"
) -> tuple[list[str], np.ndarray]:
    """Return (sample_ids, embeddings) in loader order; all values must be finite."""
    model.eval().to(device)
    ids: list[str] = []
    chunks: list[np.ndarray] = []
    for x, _, batch_ids in loader:
        chunks.append(embed(model, x.to(device)).float().cpu().numpy())
        ids.extend(batch_ids)
    matrix = np.concatenate(chunks).astype(np.float32)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("non-finite CNN embedding values")
    return ids, matrix
