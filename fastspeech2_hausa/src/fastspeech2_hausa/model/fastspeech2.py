"""Complete FastSpeech 2 Hausa model."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..config import ModelConfig
from ..text import HausaTextFrontend
from .decoder import MelDecoder
from .encoder import HausaEncoder
from .layers import get_pad_mask
from .variance_adaptor import VarianceAdaptor


class FastSpeech2Hausa(nn.Module):
    """End-to-end FastSpeech 2 model customized for Hausa."""

    def __init__(
        self,
        cfg: Optional[ModelConfig] = None,
        frontend: Optional[HausaTextFrontend] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.frontend = frontend or HausaTextFrontend()
        self.encoder = HausaEncoder(self.cfg)
        self.variance_adaptor = VarianceAdaptor(self.cfg)
        self.decoder = MelDecoder(self.cfg)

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
        src_pad_mask = get_pad_mask(src_lens, max_len=phoneme_ids.size(1))
        mel_pad_mask = (
            get_pad_mask(mel_lens, max_len=int(mel_lens.max().item()))
            if mel_lens is not None
            else None
        )
        max_mel_len = int(mel_lens.max().item()) if mel_lens is not None else None

        enc_out = self.encoder(
            phoneme_ids=phoneme_ids,
            tone_ids=tone_ids,
            src_pad_mask=src_pad_mask,
            lang_ids=lang_ids,
        )

        var_out = self.variance_adaptor(
            x=enc_out,
            src_pad_mask=src_pad_mask,
            mel_pad_mask=mel_pad_mask,
            duration_target=duration_target,
            pitch_target=pitch_target,
            energy_target=energy_target,
            max_mel_len=max_mel_len,
            duration_control=duration_control,
            pitch_control=pitch_control,
            energy_control=energy_control,
        )

        mel_before, mel_after = self.decoder(
            var_out["hidden"], mel_pad_mask=var_out["mel_pad_mask"]
        )

        return {
            "mel_before": mel_before,
            "mel_after": mel_after,
            "mel_lens": var_out["mel_lens"],
            "mel_pad_mask": var_out["mel_pad_mask"],
            "src_pad_mask": src_pad_mask,
            "log_duration_pred": var_out["log_duration_pred"],
            "pitch_pred": var_out["pitch_pred"],
            "energy_pred": var_out["energy_pred"],
        }

    @torch.inference_mode()
    def synthesize_text(
        self,
        text: str,
        duration_control: float = 1.0,
        pitch_control: float = 1.0,
        energy_control: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Run end-to-end inference from raw Hausa (or diacritized) text."""
        device = next(self.parameters()).device
        p_ids, t_ids, l_ids = self.frontend.encode_text(text, add_eos=True)
        phoneme_ids = torch.tensor([p_ids], dtype=torch.long, device=device)
        tone_ids = torch.tensor([t_ids], dtype=torch.long, device=device)
        lang_ids = torch.tensor([l_ids], dtype=torch.long, device=device)
        src_lens = torch.tensor([len(p_ids)], dtype=torch.long, device=device)

        return self.forward(
            phoneme_ids=phoneme_ids,
            tone_ids=tone_ids,
            src_lens=src_lens,
            lang_ids=lang_ids,
            duration_control=duration_control,
            pitch_control=pitch_control,
            energy_control=energy_control,
        )
