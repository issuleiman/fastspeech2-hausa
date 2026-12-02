"""HiFi-GAN V2 neural vocoder generator (Kong et al., 2020).

Matches FastSpeech 2 Hausa's AudioConfig (hop_length=256, n_mel_channels=80,
sample_rate=22050) using upsample_rates=[8, 8, 2, 2] (product = 256) and
upsample_initial_channel=128 for fast, lightweight CPU/GPU synthesis.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


@dataclass
class HiFiGANV2Config:
    """Official HiFi-GAN V2 generator hyperparameters."""

    n_mel_channels: int = 80
    upsample_rates: tuple[int, ...] = (8, 8, 2, 2)
    upsample_kernel_sizes: tuple[int, ...] = (16, 16, 4, 4)
    upsample_initial_channel: int = 128
    resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11)
    resblock_dilation_sizes: tuple[tuple[int, ...], ...] = (
        (1, 3, 5),
        (1, 3, 5),
        (1, 3, 5),
    )
    leaky_relu_slope: float = 0.1


def _init_weights(m: nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
    if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
        m.weight.data.normal_(mean, std)


class ResBlock1(nn.Module):
    """HiFi-GAN Multi-Receptive Field Fusion residual block (Type 1)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: tuple[int, ...] = (1, 3, 5),
        leaky_relu_slope: float = 0.1,
    ) -> None:
        super().__init__()
        self.leaky_relu_slope = leaky_relu_slope
        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        stride=1,
                        dilation=d,
                        padding=(kernel_size * d - d) // 2,
                    )
                )
                for d in dilation
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        stride=1,
                        dilation=1,
                        padding=(kernel_size - 1) // 2,
                    )
                )
                for _ in dilation
            ]
        )
        self.convs1.apply(_init_weights)
        self.convs2.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, self.leaky_relu_slope)
            xt = c1(xt)
            xt = F.leaky_relu(xt, self.leaky_relu_slope)
            xt = c2(xt)
            x = xt + x
        return x


class HiFiGANV2Generator(nn.Module):
    """HiFi-GAN V2 Generator: Mel-spectrogram (B, T_mel, 80) -> Waveform (B, 1, T_wav)."""

    def __init__(self, cfg: HiFiGANV2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or HiFiGANV2Config()
        self.num_kernels = len(self.cfg.resblock_kernel_sizes)
        self.num_upsamples = len(self.cfg.upsample_rates)

        self.conv_pre = weight_norm(
            nn.Conv1d(
                self.cfg.n_mel_channels,
                self.cfg.upsample_initial_channel,
                kernel_size=7,
                stride=1,
                padding=3,
            )
        )

        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        ch = self.cfg.upsample_initial_channel
        for i, (u, k) in enumerate(
            zip(self.cfg.upsample_rates, self.cfg.upsample_kernel_sizes)
        ):
            out_ch = ch // 2
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        ch,
                        out_ch,
                        kernel_size=k,
                        stride=u,
                        padding=(k - u) // 2,
                    )
                )
            )
            ch = out_ch
            for rk, rd in zip(
                self.cfg.resblock_kernel_sizes, self.cfg.resblock_dilation_sizes
            ):
                self.resblocks.append(
                    ResBlock1(ch, rk, rd, leaky_relu_slope=self.cfg.leaky_relu_slope)
                )

        self.conv_post = weight_norm(
            nn.Conv1d(ch, 1, kernel_size=7, stride=1, padding=3)
        )
        self.ups.apply(_init_weights)
        self.conv_post.apply(_init_weights)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Convert mel-spectrogram (B, T_mel, n_mel) to waveform (B, 1, T_mel * 256)."""
        x = mel.transpose(1, 2)  # (B, n_mel, T_mel)
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, self.cfg.leaky_relu_slope)
            x = self.ups[i](x)
            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)
