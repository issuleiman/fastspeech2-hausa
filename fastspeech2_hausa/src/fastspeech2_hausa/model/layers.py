"""Core FastSpeech 2 building blocks."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig


def get_pad_mask(lengths: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
    """Return boolean mask of shape (B, T) where True indicates PAD."""
    if max_len is None:
        max_len = int(lengths.max().item())
    ids = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return ids >= lengths.unsqueeze(1)


class SinusoidalPositionalEncoding(nn.Module):
    """Standard Transformer sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 2048) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class Conv1dFeedForward(nn.Module):
    """Two-layer 1D convolution FFN used inside FastSpeech 2 FFT blocks."""

    def __init__(
        self,
        d_model: int,
        d_inner: int,
        kernel_size: tuple[int, int] = (9, 1),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            d_model, d_inner, kernel_size=kernel_size[0], padding=(kernel_size[0] - 1) // 2
        )
        self.conv2 = nn.Conv1d(
            d_inner, d_model, kernel_size=kernel_size[1], padding=(kernel_size[1] - 1) // 2
        )
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = x.transpose(1, 2)
        out = F.relu(self.conv1(out))
        out = self.conv2(out)
        out = self.dropout(out.transpose(1, 2))
        return self.layer_norm(residual + out)


class FFTBlock(nn.Module):
    """Feed-Forward Transformer block: Multi-Head Self-Attention + Conv1D FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_inner: int,
        kernel_size: tuple[int, int] = (9, 1),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.slf_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.pos_ffn = Conv1dFeedForward(
            d_model=d_model, d_inner=d_inner, kernel_size=kernel_size, dropout=dropout
        )

    def forward(
        self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        residual = x
        attn_out, _ = self.slf_attn(
            x, x, x, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = self.attn_norm(residual + self.attn_dropout(attn_out))
        x = self.pos_ffn(x)
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return x


class VariancePredictor(nn.Module):
    """Shared 1D-Conv predictor architecture for Duration, Pitch, and Energy."""

    def __init__(
        self,
        d_model: int,
        filter_size: int = 256,
        kernel_size: int = 3,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(d_model, filter_size, kernel_size, padding=padding)
        self.norm1 = nn.LayerNorm(filter_size)
        self.conv2 = nn.Conv1d(filter_size, filter_size, kernel_size, padding=padding)
        self.norm2 = nn.LayerNorm(filter_size)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(filter_size, 1)

    def forward(
        self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        out = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        out = self.dropout(self.norm1(F.relu(out)))
        out = self.conv2(out.transpose(1, 2)).transpose(1, 2)
        out = self.dropout(self.norm2(F.relu(out)))
        out = self.linear(out).squeeze(-1)
        if pad_mask is not None:
            out = out.masked_fill(pad_mask, 0.0)
        return out


class LengthRegulator(nn.Module):
    """Expands phoneme-level hidden states to frame-level using durations."""

    def forward(
        self,
        x: torch.Tensor,
        durations: torch.Tensor,
        max_len: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, d_model = x.shape
        expanded: list[torch.Tensor] = []
        mel_lengths: list[int] = []

        for b in range(batch_size):
            dur = durations[b].clamp(min=0).long()
            seq = torch.repeat_interleave(x[b], dur, dim=0)
            mel_lengths.append(seq.size(0))
            expanded.append(seq)

        target_len = max_len if max_len is not None else max(mel_lengths)
        target_len = max(target_len, 1)

        out = x.new_zeros((batch_size, target_len, d_model))
        for b, seq in enumerate(expanded):
            copy_len = min(seq.size(0), target_len)
            if copy_len > 0:
                out[b, :copy_len] = seq[:copy_len]

        mel_lens_tensor = torch.tensor(mel_lengths, dtype=torch.long, device=x.device)
        return out, mel_lens_tensor


class PostNet(nn.Module):
    """5-layer 1D-Conv PostNet to refine predicted mel-spectrograms."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        padding = (cfg.postnet_kernel_size - 1) // 2
        convs: list[nn.Module] = []
        for i in range(cfg.postnet_layers):
            in_ch = cfg.n_mel_channels if i == 0 else cfg.postnet_channels
            out_ch = cfg.n_mel_channels if i == cfg.postnet_layers - 1 else cfg.postnet_channels
            convs.append(
                nn.Conv1d(in_ch, out_ch, kernel_size=cfg.postnet_kernel_size, padding=padding)
            )
            convs.append(nn.BatchNorm1d(out_ch))
            if i < cfg.postnet_layers - 1:
                convs.append(nn.Tanh())
            convs.append(nn.Dropout(0.5))
        self.net = nn.Sequential(*convs)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return mel + self.net(mel.transpose(1, 2)).transpose(1, 2)
