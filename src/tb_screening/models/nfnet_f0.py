"""NFNet-F0 backbone specification (stock timm architecture, unmodified).

timm's ImageNet-pretrained NFNet-F0 weights are published under the dm_nfnet_f0 name.
"""

from __future__ import annotations

from tb_screening.models.backbone_factory import BackboneSpec

MODEL_ID = "nfnet_f0"


def default_spec() -> BackboneSpec:
    """Defaults mirrored by configs/models/nfnet_f0.yaml (the YAML wins at runtime)."""
    return BackboneSpec(
        model_id=MODEL_ID,
        display_name="NFNet-F0",
        timm_candidates=("dm_nfnet_f0.dm_in1k", "nfnet_f0"),
        gradcam_layer="final_conv",
        published_plot_epochs=35,
    )
