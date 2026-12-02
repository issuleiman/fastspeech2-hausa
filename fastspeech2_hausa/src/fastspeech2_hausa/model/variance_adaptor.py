"""FastSpeech 2 Variance Adaptor (Duration, Pitch, Energy)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..config import ModelConfig
from .layers import LengthRegulator, VariancePredictor, get_pad_mask


class VarianceAdaptor(nn.Module):
    """Predicts and injects Duration, Pitch, and Energy into encoder states."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.duration_predictor = VariancePredictor(
            cfg.d_model, cfg.variance_filter_size, cfg.variance_kernel_size, cfg.variance_dropout
        )
        self.length_regulator = LengthRegulator()
        self.pitch_predictor = VariancePredictor(
            cfg.d_model, cfg.variance_filter_size, cfg.variance_kernel_size, cfg.variance_dropout
        )
        self.energy_predictor = VariancePredictor(
            cfg.d_model, cfg.variance_filter_size, cfg.variance_kernel_size, cfg.variance_dropout
        )

        self.register_buffer(
            "pitch_bins", torch.linspace(cfg.pitch_min, cfg.pitch_max, cfg.n_bins - 1)
        )
        self.register_buffer(
            "energy_bins", torch.linspace(cfg.energy_min, cfg.energy_max, cfg.n_bins - 1)
        )
        self.pitch_embedding = nn.Embedding(cfg.n_bins, cfg.d_model)
        self.energy_embedding = nn.Embedding(cfg.n_bins, cfg.d_model)

    def forward(
        self,
        x: torch.Tensor,
        src_pad_mask: Optional[torch.Tensor] = None,
        mel_pad_mask: Optional[torch.Tensor] = None,
        duration_target: Optional[torch.Tensor] = None,
        pitch_target: Optional[torch.Tensor] = None,
        energy_target: Optional[torch.Tensor] = None,
        max_mel_len: Optional[int] = None,
        duration_control: float = 1.0,
        pitch_control: float = 1.0,
        energy_control: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        log_dur_pred = self.duration_predictor(x, src_pad_mask)

        if duration_target is not None:
            x, mel_lens = self.length_regulator(x, duration_target, max_len=max_mel_len)
        else:
            dur_rounded = torch.clamp(
                torch.round((torch.exp(log_dur_pred) - 1.0) * duration_control),
                min=0,
            )
            if src_pad_mask is not None:
                dur_rounded = dur_rounded.masked_fill(src_pad_mask, 0)
            x, mel_lens = self.length_regulator(x, dur_rounded, max_len=max_mel_len)

        if mel_pad_mask is None:
            mel_pad_mask = get_pad_mask(mel_lens, max_len=x.size(1))

        pitch_pred = self.pitch_predictor(x, mel_pad_mask)
        pitch_val = pitch_target if pitch_target is not None else pitch_pred * pitch_control
        pitch_emb = self.pitch_embedding(torch.bucketize(pitch_val, self.pitch_bins))

        energy_pred = self.energy_predictor(x, mel_pad_mask)
        energy_val = energy_target if energy_target is not None else energy_pred * energy_control
        energy_emb = self.energy_embedding(torch.bucketize(energy_val, self.energy_bins))

        x = x + pitch_emb + energy_emb
        x = x.masked_fill(mel_pad_mask.unsqueeze(-1), 0.0)

        return {
            "hidden": x,
            "mel_lens": mel_lens,
            "mel_pad_mask": mel_pad_mask,
            "log_duration_pred": log_dur_pred,
            "pitch_pred": pitch_pred,
            "energy_pred": energy_pred,
        }
