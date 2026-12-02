"""Neural vocoder modules (HiFi-GAN V2 + MPD/MSD Discriminators)."""

from .discriminators import (
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    PeriodDiscriminator,
    ScaleDiscriminator,
    discriminator_loss,
    feature_matching_loss,
    generator_loss,
)
from .hifigan_v2 import HiFiGANV2Config, HiFiGANV2Generator, ResBlock1

__all__ = [
    "HiFiGANV2Config",
    "HiFiGANV2Generator",
    "MultiPeriodDiscriminator",
    "MultiScaleDiscriminator",
    "PeriodDiscriminator",
    "ResBlock1",
    "ScaleDiscriminator",
    "discriminator_loss",
    "feature_matching_loss",
    "generator_loss",
]
