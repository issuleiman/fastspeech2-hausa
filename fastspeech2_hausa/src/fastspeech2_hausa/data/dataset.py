"""Dataset and batch collator for FastSpeech 2 Hausa.

Expected JSONL manifest format (one JSON object per line):
{
  "audio_path": "path/to/clip.wav",
  "text": "Ina kwana?",                   // optional if "tokens" is provided
  "tokens": "i@H n a:@L <sp> kw a n a",   // optional phoneme@TONE#LANG spec
  "durations": [4, 3, 6, 2, 4, 3, 5, 3, 4] // frame durations matching tokens (+eos)
}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import Dataset

from ..audio import (
    extract_f0_autocorr,
    extract_mel_and_energy,
    interpolate_and_normalize,
    load_wav,
)
from ..config import AudioConfig
from ..text import HausaTextFrontend, encode_tokens


class HausaTTSDataset(Dataset):
    """Loads Hausa (audio, text/tokens, durations) items from a JSONL manifest."""

    def __init__(
        self,
        manifest_path: str | Path,
        audio_cfg: Optional[AudioConfig] = None,
        frontend: Optional[HausaTextFrontend] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.audio_cfg = audio_cfg or AudioConfig()
        self.frontend = frontend or HausaTextFrontend()
        self.items: list[dict[str, Any]] = []

        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.items.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.items[idx]
        if "tokens" in item:
            p_ids, t_ids, l_ids = encode_tokens(item["tokens"], add_eos=True)
        else:
            p_ids, t_ids, l_ids = self.frontend.encode_text(item["text"], add_eos=True)

        wav = load_wav(item["audio_path"], target_sr=self.audio_cfg.sample_rate)
        mel, energy_raw = extract_mel_and_energy(wav, self.audio_cfg)
        f0_raw = extract_f0_autocorr(wav, self.audio_cfg)

        n_frames = mel.size(0)
        f0_raw = f0_raw[:n_frames]
        if f0_raw.size(0) < n_frames:
            f0_raw = torch.nn.functional.pad(f0_raw, (0, n_frames - f0_raw.size(0)))

        pitch = interpolate_and_normalize(f0_raw)
        energy = interpolate_and_normalize(energy_raw)

        if "durations" in item:
            durations = torch.tensor(item["durations"], dtype=torch.long)
            if durations.size(0) != len(p_ids):
                raise ValueError(
                    f"Item {idx}: duration length {durations.size(0)} != token length {len(p_ids)}"
                )
        else:
            # Uniform fallback alignment if durations are not supplied
            durations = _uniform_durations(len(p_ids), n_frames)

        # Ensure mel/pitch/energy length matches sum(durations)
        target_frames = int(durations.sum().item())
        mel = _fit_frames(mel, target_frames)
        pitch = _fit_frames(pitch, target_frames)
        energy = _fit_frames(energy, target_frames)

        return {
            "phoneme_ids": torch.tensor(p_ids, dtype=torch.long),
            "tone_ids": torch.tensor(t_ids, dtype=torch.long),
            "lang_ids": torch.tensor(l_ids, dtype=torch.long),
            "durations": durations,
            "mel": mel,
            "pitch": pitch,
            "energy": energy,
        }


def _uniform_durations(n_tokens: int, n_frames: int) -> torch.Tensor:
    base, rem = divmod(max(n_frames, n_tokens), n_tokens)
    durs = torch.full((n_tokens,), base, dtype=torch.long)
    durs[:rem] += 1
    return durs


def _fit_frames(tensor: torch.Tensor, target_frames: int) -> torch.Tensor:
    cur = tensor.size(0)
    if cur == target_frames:
        return tensor
    if cur > target_frames:
        return tensor[:target_frames]
    pad_shape = (target_frames - cur,) + tensor.shape[1:]
    return torch.cat([tensor, tensor.new_zeros(pad_shape)], dim=0)


class HausaTTSCollate:
    """Pads variable-length Hausa TTS samples into a batch dict."""

    def __call__(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        B = len(batch)
        src_lens = torch.tensor([x["phoneme_ids"].size(0) for x in batch], dtype=torch.long)
        mel_lens = torch.tensor([x["mel"].size(0) for x in batch], dtype=torch.long)
        max_src = int(src_lens.max().item())
        max_mel = int(mel_lens.max().item())
        n_mel = batch[0]["mel"].size(1)

        phoneme_ids = torch.zeros((B, max_src), dtype=torch.long)
        tone_ids = torch.zeros((B, max_src), dtype=torch.long)
        lang_ids = torch.zeros((B, max_src), dtype=torch.long)
        durations = torch.zeros((B, max_src), dtype=torch.long)
        mel_target = torch.zeros((B, max_mel, n_mel), dtype=torch.float32)
        pitch_target = torch.zeros((B, max_mel), dtype=torch.float32)
        energy_target = torch.zeros((B, max_mel), dtype=torch.float32)

        for i, item in enumerate(batch):
            s = item["phoneme_ids"].size(0)
            m = item["mel"].size(0)
            phoneme_ids[i, :s] = item["phoneme_ids"]
            tone_ids[i, :s] = item["tone_ids"]
            lang_ids[i, :s] = item["lang_ids"]
            durations[i, :s] = item["durations"]
            mel_target[i, :m] = item["mel"]
            pitch_target[i, :m] = item["pitch"]
            energy_target[i, :m] = item["energy"]

        return {
            "phoneme_ids": phoneme_ids,
            "tone_ids": tone_ids,
            "lang_ids": lang_ids,
            "src_lens": src_lens,
            "mel_lens": mel_lens,
            "duration_target": durations,
            "mel_target": mel_target,
            "pitch_target": pitch_target,
            "energy_target": energy_target,
        }
