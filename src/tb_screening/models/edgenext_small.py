"""EdgeNeXt-Small backbone specification (stock timm architecture, unmodified).

Lightweight hybrid CNN-transformer backbone; the last stage feeds Grad-CAM.
"""

from __future__ import annotations

from tb_screening.models.backbone_factory import BackboneSpec

MODEL_ID = "edgenext_small"


def default_spec() -> BackboneSpec:
    """Defaults mirrored by configs/models/edgenext_small.yaml (the YAML wins at runtime)."""
    return BackboneSpec(
        model_id=MODEL_ID,
        display_name="EdgeNeXt-Small",
        timm_candidates=("edgenext_small.usi_in1k", "edgenext_small"),
        gradcam_layer="stages.3",
        published_plot_epochs=60,
    )
