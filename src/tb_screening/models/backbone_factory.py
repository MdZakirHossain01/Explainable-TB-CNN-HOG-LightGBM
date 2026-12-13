"""Resolve, build and partially unfreeze stock timm backbones.

Architectures are used unmodified; only the classifier is replaced by a 2-class head for
fine-tuning and Grad-CAM. Exact registry names and weight tags are resolved at runtime against
the installed timm and recorded in the run, because the paper does not name exact checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class BackboneSpec:
    model_id: str
    display_name: str
    timm_candidates: tuple[str, ...]
    gradcam_layer: str
    published_plot_epochs: int | None = None
    input_size: int | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any]) -> BackboneSpec:
        return cls(
            model_id=cfg["id"],
            display_name=cfg.get("display_name", cfg["id"]),
            timm_candidates=tuple(cfg["timm_candidates"]),
            gradcam_layer=cfg.get("gradcam_layer", ""),
            published_plot_epochs=cfg.get("published_plot_epochs"),
            input_size=cfg.get("input_size"),
            notes=cfg.get("reconstruction_note", ""),
        )


class BackboneResolutionError(LookupError):
    """Raised when none of a spec's candidate names exists in the installed timm."""


def resolve_timm_name(spec: BackboneSpec, pretrained: bool) -> str:
    import timm

    architectures = set(timm.list_models())
    tagged = set(timm.list_models(pretrained=True)) if pretrained else set()
    for candidate in spec.timm_candidates:
        base = candidate.split(".")[0]
        if base not in architectures:
            continue
        if not pretrained:
            return base
        if candidate in tagged:
            return candidate
        if "." not in candidate and any(t.startswith(base + ".") for t in tagged):
            return candidate
    raise BackboneResolutionError(
        f"None of {spec.timm_candidates} found in timm {timm.__version__} "
        f"(pretrained={pretrained}). Update configs/models/{spec.model_id}.yaml."
    )


def create_backbone(
    spec: BackboneSpec, pretrained: bool, num_classes: int = 2
) -> tuple[nn.Module, str, dict[str, Any]]:
    """Return (model with a fresh 2-class head, resolved timm name, data config)."""
    import timm

    name = resolve_timm_name(spec, pretrained)
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
    data_cfg = timm.data.resolve_data_config({}, model=model)
    return model, name, dict(data_cfg)


def get_module(model: nn.Module, dotted: str) -> nn.Module:
    module: nn.Module = model
    for part in dotted.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def last_spatial_module(model: nn.Module, input_size: int) -> str:
    """Name of the last module emitting a 4-D map with spatial extent > 1 (Grad-CAM fallback)."""
    names: list[str] = []
    hooks = []
    for name, module in model.named_modules():
        if not name:
            continue

        def hook(_m, _i, out, name=name):
            if isinstance(out, torch.Tensor) and out.ndim == 4 and out.shape[-1] > 1:
                names.append(name)

        hooks.append(module.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, input_size, input_size))
    model.train(was_training)
    for h in hooks:
        h.remove()
    if not names:
        raise LookupError("model has no 4-D spatial activations")
    return names[-1]


def gradcam_layer_name(model: nn.Module, spec: BackboneSpec, input_size: int) -> str:
    if spec.gradcam_layer:
        try:
            get_module(model, spec.gradcam_layer)
            return spec.gradcam_layer
        except (AttributeError, IndexError):
            pass
    return last_spatial_module(model, input_size)


def apply_partial_finetuning(model: nn.Module, trainable_fraction: float) -> dict[str, int]:
    """Freeze all parameters, then unfreeze the classifier and the last ``trainable_fraction`` of
    parameter tensors in registration (depth) order. Returns parameter counts."""
    if not 0 <= trainable_fraction <= 1:
        raise ValueError("trainable_fraction must be in [0, 1]")
    params = list(model.named_parameters())
    for _, p in params:
        p.requires_grad = False
    n_unfreeze = int(round(len(params) * trainable_fraction))
    for _, p in params[len(params) - n_unfreeze :]:
        p.requires_grad = True
    classifier = model.get_classifier()
    if isinstance(classifier, nn.Module):
        for p in classifier.parameters():
            p.requires_grad = True
    trainable = sum(p.numel() for _, p in params if p.requires_grad)
    total = sum(p.numel() for _, p in params)
    return {"trainable_params": int(trainable), "total_params": int(total)}


def freeze_frozen_norm_stats(model: nn.Module) -> None:
    """Keep running statistics of fully frozen BatchNorm layers fixed during training."""
    for module in model.modules():
        frozen = not any(p.requires_grad for p in module.parameters())
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and frozen:
            module.eval()
