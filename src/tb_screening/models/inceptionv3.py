"""Inception V3 backbone specification (stock timm architecture, unmodified).

timm builds Inception V3 without auxiliary logits by default; minimum input size is 75 px.
"""

from __future__ import annotations

from tb_screening.models.backbone_factory import BackboneSpec

MODEL_ID = "inceptionv3"


def default_spec() -> BackboneSpec:
    """Defaults mirrored by configs/models/inceptionv3.yaml (the YAML wins at runtime)."""
    return BackboneSpec(
        model_id=MODEL_ID,
        display_name="Inception V3",
        timm_candidates=("inception_v3.tv_in1k", "inception_v3"),
        gradcam_layer="Mixed_7c",
        published_plot_epochs=20,
    )
