"""Unified all-in-one Hausa Text-to-Waveform pipeline (FastSpeech 2 + HiFi-GAN V2)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from scipy.io import wavfile

from .config import ExperimentConfig
from .model import FastSpeech2Hausa
from .vocoder import HiFiGANV2Config, HiFiGANV2Generator


class HausaTTS(nn.Module):
    """Single-module end-to-end Hausa Text -> Mel -> HiFi-GAN V2 Waveform."""

    def __init__(
        self,
        cfg: Optional[ExperimentConfig] = None,
        vocoder_cfg: Optional[HiFiGANV2Config] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or ExperimentConfig()
        self.acoustic_model = FastSpeech2Hausa(self.cfg.model)
        v_cfg = vocoder_cfg or HiFiGANV2Config(
            n_mel_channels=self.cfg.model.n_mel_channels
        )
        self.vocoder = HiFiGANV2Generator(v_cfg)

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        tone_ids: torch.Tensor,
        src_lens: torch.Tensor,
        lang_ids: Optional[torch.Tensor] = None,
        mel_lens: Optional[torch.Tensor] = None,
        duration_target: Optional[torch.Tensor] = None,
        pitch_target: Optional[torch.Tensor] = None,
        energy_target: Optional[torch.Tensor] = None,
        duration_control: float = 1.0,
        pitch_control: float = 1.0,
        energy_control: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """End-to-end differentiable forward pass (supports joint fine-tuning)."""
        fs2_out = self.acoustic_model(
            phoneme_ids=phoneme_ids,
            tone_ids=tone_ids,
            src_lens=src_lens,
            lang_ids=lang_ids,
            mel_lens=mel_lens,
            duration_target=duration_target,
            pitch_target=pitch_target,
            energy_target=energy_target,
            duration_control=duration_control,
            pitch_control=pitch_control,
            energy_control=energy_control,
        )
        waveform = self.vocoder(fs2_out["mel_after"])
        fs2_out["waveform"] = waveform
        return fs2_out

    @torch.inference_mode()
    def synthesize_wav(
        self,
        text: str,
        duration_control: float = 1.0,
        pitch_control: float = 1.0,
        energy_control: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Synthesize a 1D waveform directly from raw Hausa text."""
        fs2_out = self.acoustic_model.synthesize_text(
            text=text,
            duration_control=duration_control,
            pitch_control=pitch_control,
            energy_control=energy_control,
        )
        wav = self.vocoder(fs2_out["mel_after"]).squeeze(0).squeeze(0)
        fs2_out["waveform"] = wav
        return fs2_out

    def save_wav(self, waveform: torch.Tensor, out_path: str | Path) -> Path:
        """Write a float32 [-1, 1] waveform tensor to a 16-bit PCM WAV file."""
        out = Path(out_path)
        audio_np = np.clip(waveform.detach().cpu().numpy(), -1.0, 1.0)
        pcm16 = (audio_np * 32767.0).astype(np.int16)
        wavfile.write(str(out), self.cfg.audio.sample_rate, pcm16)
        return out
