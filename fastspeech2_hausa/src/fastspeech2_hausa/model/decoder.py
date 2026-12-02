"""Parallel FFT-based Mel-Spectrogram Decoder + PostNet."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..config import ModelConfig
from .layers import FFTBlock, PostNet, SinusoidalPositionalEncoding


class MelDecoder(nn.Module):
    """Parallel Mel-Spectrogram Decoder with PostNet refinement."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_seq_len)
        self.dropout = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(
            [
                FFTBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.decoder_heads,
                    d_inner=cfg.fft_conv1d_filter_size,
                    kernel_size=cfg.fft_conv1d_kernel,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.decoder_layers)
            ]
        )
        self.mel_linear = nn.Linear(cfg.d_model, cfg.n_mel_channels)
        self.postnet = PostNet(cfg)

    def forward(
        self, x: torch.Tensor, mel_pad_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.dropout(self.pos_enc(x))
        if mel_pad_mask is not None:
            x = x.masked_fill(mel_pad_mask.unsqueeze(-1), 0.0)

        for layer in self.layers:
            x = layer(x, key_padding_mask=mel_pad_mask)

        mel_before = self.mel_linear(x)
        mel_after = self.postnet(mel_before)
        if mel_pad_mask is not None:
            mel_before = mel_before.masked_fill(mel_pad_mask.unsqueeze(-1), 0.0)
            mel_after = mel_after.masked_fill(mel_pad_mask.unsqueeze(-1), 0.0)
        return mel_before, mel_after
