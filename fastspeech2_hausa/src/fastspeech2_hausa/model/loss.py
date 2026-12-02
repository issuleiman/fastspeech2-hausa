"""Masked training loss for FastSpeech 2 Hausa."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FastSpeech2HausaLoss(nn.Module):
    """Mel L1 + PostNet Mel L1 + log-Duration MSE + Pitch MSE + Energy MSE."""

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        mel_target: torch.Tensor,
        duration_target: torch.Tensor,
        pitch_target: torch.Tensor,
        energy_target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        src_valid = ~outputs["src_pad_mask"]
        mel_valid = ~outputs["mel_pad_mask"]

        mel_loss = F.l1_loss(outputs["mel_before"][mel_valid], mel_target[mel_valid])
        postnet_loss = F.l1_loss(outputs["mel_after"][mel_valid], mel_target[mel_valid])

        log_dur_target = torch.log(duration_target.float() + 1.0)
        dur_loss = F.mse_loss(
            outputs["log_duration_pred"][src_valid], log_dur_target[src_valid]
        )
        pitch_loss = F.mse_loss(outputs["pitch_pred"][mel_valid], pitch_target[mel_valid])
        energy_loss = F.mse_loss(outputs["energy_pred"][mel_valid], energy_target[mel_valid])

        total = mel_loss + postnet_loss + dur_loss + pitch_loss + energy_loss
        return {
            "total_loss": total,
            "mel_loss": mel_loss,
            "postnet_loss": postnet_loss,
            "duration_loss": dur_loss,
            "pitch_loss": pitch_loss,
            "energy_loss": energy_loss,
        }
