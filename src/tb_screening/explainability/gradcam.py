"""Grad-CAM on the CNN branch (paper Section 2.6, Eqs. 8-9).

alpha_k^c = (1/Z) sum_ij dy^c/dA^k_ij with Z the number of spatial positions (the paper's text says
"number of channels"; the original Grad-CAM definition is used). L^c = ReLU(sum_k alpha_k^c A^k).

The target score y^c is the CNN's own neural class logit. LightGBM is not differentiable, so the map
explains CNN-branch evidence only, not the final boosted decision.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tb_screening.models.backbone_factory import get_module


class GradCAM:
    def __init__(self, model: nn.Module, layer_name: str) -> None:
        self.model = model
        self.layer_name = layer_name
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        layer = get_module(model, layer_name)
        self._handles = [
            layer.register_forward_hook(self._save_activation),
            layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inputs, output) -> None:
        self._acts = output

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self._grads = grad_out[0]

    def remove(self) -> None:
        for h in self._handles:
            h.remove()

    def __call__(self, x: torch.Tensor, target_class: int | None = None) -> dict[str, Any]:
        """x: (1, 3, H, W). Returns map in [0, 1] at input resolution plus diagnostics."""
        if x.ndim != 4 or x.shape[0] != 1:
            raise ValueError("GradCAM expects a single image batch (1, 3, H, W)")
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0]
        cls = int(probs.argmax()) if target_class is None else int(target_class)
        logits[0, cls].backward()
        acts, grads = self._acts, self._grads
        if acts is None or grads is None or acts.ndim != 4:
            raise RuntimeError(f"layer {self.layer_name} did not yield a 4-D activation/gradient")
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy().astype(np.float64)
        cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
        peak = cam.max()
        degenerate = not np.isfinite(peak) or peak <= 1e-12
        cam = np.zeros_like(cam) if degenerate else cam / peak
        return {
            "cam": cam.astype(np.float32),
            "target_class": cls,
            "probabilities": probs.detach().cpu().numpy().tolist(),
            "layer": self.layer_name,
            "degenerate": bool(degenerate),
        }
