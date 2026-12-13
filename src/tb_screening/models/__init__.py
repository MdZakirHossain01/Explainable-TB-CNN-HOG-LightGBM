"""Backbones, the LightGBM decision head and the frozen screening model."""

from tb_screening.models import convnextv2, edgenext_small, inceptionv3, nfnet_f0

DEFAULT_SPECS = {
    m.MODEL_ID: m.default_spec() for m in (convnextv2, nfnet_f0, edgenext_small, inceptionv3)
}
