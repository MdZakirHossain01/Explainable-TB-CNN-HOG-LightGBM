"""ConvNeXt V2 backbone specification (stock timm architecture, unmodified).

The paper does not state the ConvNeXt V2 size; the tiny variant is a documented default.
"""

from __future__ import annotations

from tb_screening.models.backbone_factory import BackboneSpec

MODEL_ID = "convnextv2"


def default_spec() -> BackboneSpec:
    """Defaults mirrored by configs/models/convnextv2.yaml (the YAML wins at runtime)."""
    return BackboneSpec(
        model_id=MODEL_ID,
        display_name="ConvNeXt V2",
        timm_candidates=("convnextv2_tiny.fcmae_ft_in22k_in1k", "convnextv2_tiny.fcmae_ft_in1k"),
        gradcam_layer="stages.3",
        published_plot_epochs=60,
    )
