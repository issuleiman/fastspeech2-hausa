"""Hausa-aware Phoneme + Tone + Language-ID Encoder."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..config import ModelConfig
from .layers import FFTBlock, SinusoidalPositionalEncoding


class HausaEncoder(nn.Module):
    """Phoneme + Tone (+ optional Language-ID) Encoder for Hausa FastSpeech 2."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.phoneme_emb = nn.Embedding(
            cfg.phoneme_vocab_size, cfg.d_model, padding_idx=cfg.pad_id
        )
        self.tone_emb = nn.Embedding(cfg.tone_vocab_size, cfg.d_model, padding_idx=0)
        self.lang_emb = (
            nn.Embedding(cfg.lang_vocab_size, cfg.d_model, padding_idx=0)
            if cfg.use_lang_emb
            else None
        )
        self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_seq_len)
        self.dropout = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(
            [
                FFTBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.encoder_heads,
                    d_inner=cfg.fft_conv1d_filter_size,
                    kernel_size=cfg.fft_conv1d_kernel,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.encoder_layers)
            ]
        )

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        tone_ids: torch.Tensor,
        src_pad_mask: Optional[torch.Tensor] = None,
        lang_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.phoneme_emb(phoneme_ids) + self.tone_emb(tone_ids)
        if self.lang_emb is not None and lang_ids is not None:
            x = x + self.lang_emb(lang_ids)

        x = self.dropout(self.pos_enc(x))
        if src_pad_mask is not None:
            x = x.masked_fill(src_pad_mask.unsqueeze(-1), 0.0)

        for layer in self.layers:
            x = layer(x, key_padding_mask=src_pad_mask)
        return x
