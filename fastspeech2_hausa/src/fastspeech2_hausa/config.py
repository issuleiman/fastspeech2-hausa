"""Configuration dataclasses for FastSpeech 2 Hausa."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AudioConfig:
    """Audio and acoustic feature extraction parameters."""

    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mel_channels: int = 80
    mel_fmin: float = 0.0
    mel_fmax: float = 8000.0
    f0_min: float = 65.0
    f0_max: float = 600.0


@dataclass
class ModelConfig:
    """FastSpeech 2 Hausa model architecture hyperparameters."""

    phoneme_vocab_size: int = 54
    tone_vocab_size: int = 4
    lang_vocab_size: int = 3
    use_lang_emb: bool = True

    d_model: int = 256
    encoder_layers: int = 4
    encoder_heads: int = 2
    decoder_layers: int = 4
    decoder_heads: int = 2
    fft_conv1d_filter_size: int = 1024
    fft_conv1d_kernel: tuple[int, int] = (9, 1)
    dropout: float = 0.1
    max_seq_len: int = 2048

    variance_filter_size: int = 256
    variance_kernel_size: int = 3
    variance_dropout: float = 0.5
    n_bins: int = 256
    pitch_min: float = -3.0
    pitch_max: float = 3.0
    energy_min: float = -3.0
    energy_max: float = 3.0

    n_mel_channels: int = 80
    postnet_channels: int = 512
    postnet_kernel_size: int = 5
    postnet_layers: int = 5
    pad_id: int = 0


@dataclass
class TrainConfig:
    """Training and optimization hyperparameters (Noam warmup + AdamW)."""

    batch_size: int = 16
    epochs: int = 50
    learning_rate: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.98)
    eps: float = 1e-9
    weight_decay: float = 1e-6
    warmup_steps: int = 4000
    grad_clip_norm: float = 1.0
    save_every_epochs: int = 5
    seed: int = 42
    device: str = "cpu"


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        model_raw = dict(raw.get("model", {}))
        if "fft_conv1d_kernel" in model_raw:
            model_raw["fft_conv1d_kernel"] = tuple(model_raw["fft_conv1d_kernel"])
        train_raw = dict(raw.get("train", {}))
        if "betas" in train_raw:
            train_raw["betas"] = tuple(train_raw["betas"])
        return cls(
            audio=AudioConfig(**raw.get("audio", {})),
            model=ModelConfig(**model_raw),
            train=TrainConfig(**train_raw),
        )
