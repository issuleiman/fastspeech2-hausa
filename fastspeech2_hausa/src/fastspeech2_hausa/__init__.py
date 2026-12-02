"""FastSpeech 2 customized for the Hausa language."""

from .config import AudioConfig, ExperimentConfig, ModelConfig, TrainConfig
from .model import FastSpeech2Hausa, FastSpeech2HausaLoss
from .pipeline import HausaTTS
from .text import HausaTextFrontend, PhonemeToken, encode_tokens, vocab_summary
from .trainer import Trainer
from .vocoder import HiFiGANV2Config, HiFiGANV2Generator

__all__ = [
    "AudioConfig",
    "ExperimentConfig",
    "FastSpeech2Hausa",
    "FastSpeech2HausaLoss",
    "HausaTTS",
    "HausaTextFrontend",
    "HiFiGANV2Config",
    "HiFiGANV2Generator",
    "ModelConfig",
    "PhonemeToken",
    "TrainConfig",
    "Trainer",
    "encode_tokens",
    "vocab_summary",
]
