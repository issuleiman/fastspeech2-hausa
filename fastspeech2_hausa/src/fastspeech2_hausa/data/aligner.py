"""Pure-PyTorch Viterbi CTC Forced Aligner & Meta MMS Hausa Aligner.

Provides exact phoneme-level frame durations for FastSpeech 2 training:
1. `viterbi_ctc_align`: Pure-PyTorch Viterbi forced alignment over CTC
   log-probabilities (no external C++ ctc-forced-aligner dependency).
2. `MMSHausaAligner`: Wraps `facebook/mms-1b-all` with the `"hau"` Hausa
   adapter, aligns characters to 16 kHz CTC frames, and maps word/character
   spans onto `HausaTextFrontend` phoneme tokens at FastSpeech 2's mel rate.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from scipy.signal import resample_poly

from ..text import HausaTextFrontend, PhonemeToken, normalize_hausa_text


def viterbi_ctc_align(
    emissions: torch.Tensor,
    token_ids: list[int],
    blank_id: int = 0,
) -> list[tuple[int, int, int]]:
    """Run Viterbi forced alignment on CTC log-probabilities.

    Args:
        emissions: Tensor of shape (T, V) with log-probabilities.
        token_ids: Target sequence of token IDs (length L, without blanks).
        blank_id: Index of the CTC blank token.

    Returns:
        List of (token_id, start_frame, end_frame_exclusive) for each token.
    """
    T = emissions.size(0)
    if not token_ids or T == 0:
        return []

    # Build expanded state sequence: [blank, t0, blank, t1, ..., blank]
    S = 2 * len(token_ids) + 1
    states = [blank_id] * S
    for i, tid in enumerate(token_ids):
        states[2 * i + 1] = tid

    if T < len(token_ids):
        # Audio shorter than token count: distribute 1 frame greedily
        return [(tid, min(i, T - 1), min(i + 1, T)) for i, tid in enumerate(token_ids)]

    neg_inf = -1e9
    dp = torch.full((T, S), neg_inf, dtype=torch.float32)
    back = torch.zeros((T, S), dtype=torch.long)

    dp[0, 0] = float(emissions[0, states[0]])
    if S > 1:
        dp[0, 1] = float(emissions[0, states[1]])

    for t in range(1, T):
        em_t = emissions[t]
        for s in range(S):
            best_prev = dp[t - 1, s]
            best_idx = s
            if s > 0 and dp[t - 1, s - 1] > best_prev:
                best_prev = dp[t - 1, s - 1]
                best_idx = s - 1
            # Allow skipping blank between two different non-blank tokens
            if (
                s > 1
                and states[s] != blank_id
                and states[s] != states[s - 2]
                and dp[t - 1, s - 2] > best_prev
            ):
                best_prev = dp[t - 1, s - 2]
                best_idx = s - 2
            dp[t, s] = best_prev + float(em_t[states[s]])
            back[t, s] = best_idx

    # Backtrack from best of last blank or last token
    last_s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = [0] * T
    cur = last_s
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(back[t, cur])

    # Extract spans for odd state indices (non-blank tokens)
    spans: list[tuple[int, int, int]] = []
    for i, tid in enumerate(token_ids):
        target_s = 2 * i + 1
        frames = [t for t, s in enumerate(path) if s == target_s]
        if frames:
            spans.append((tid, frames[0], frames[-1] + 1))
        else:
            prev_end = spans[-1][2] if spans else 0
            spans.append((tid, prev_end, min(prev_end + 1, T)))
    return spans


def distribute_frames_to_tokens(
    n_tokens: int, total_mel_frames: int
) -> list[int]:
    """Proportional integer allocation summing to exactly total_mel_frames."""
    if n_tokens <= 0:
        return []
    base, rem = divmod(max(total_mel_frames, 0), n_tokens)
    durs = [base] * n_tokens
    for i in range(rem):
        durs[i] += 1
    return durs


class MMSHausaAligner:
    """Forced aligner using Meta `facebook/mms-1b-all` with Hausa (`hau`) adapter."""

    def __init__(
        self,
        model_id: str = "facebook/mms-1b-all",
        lang: str = "hau",
        device: Optional[str] = None,
        frontend: Optional[HausaTextFrontend] = None,
    ) -> None:
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.frontend = frontend or HausaTextFrontend()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device)
        self.processor.tokenizer.set_target_lang(lang)
        self.model.load_adapter(lang)
        self.model.eval()
        self.blank_id = self.processor.tokenizer.pad_token_id or 0

    @torch.inference_mode()
    def align_to_mel_durations(
        self,
        wav: np.ndarray,
        orig_sr: int,
        text: str,
        total_mel_frames: int,
    ) -> tuple[list[PhonemeToken], list[int]]:
        """Align Hausa text to audio and return (tokens_with_eos_or_not, mel_durations).

        Returns phoneme tokens (without <eos>) + a final 0/1-frame <eos> duration
        so len(durations) == len(tokens) + 1, matching `encode_text(..., add_eos=True)`.
        """
        if orig_sr != 16000:
            gcd = math.gcd(orig_sr, 16000)
            wav_16k = resample_poly(wav, 16000 // gcd, orig_sr // gcd).astype(np.float32)
        else:
            wav_16k = wav.astype(np.float32)

        inputs = self.processor(wav_16k, sampling_rate=16000, return_tensors="pt")
        logits = self.model(inputs.input_values.to(self.device)).logits
        emissions = torch.log_softmax(logits, dim=-1)[0].cpu()
        n_ctc = emissions.size(0)

        norm_text = normalize_hausa_text(text)
        tokens = self.frontend.text_to_tokens(norm_text)
        if not tokens:
            return [], [total_mel_frames]

        # Align characters from normalized text with CTC emissions
        vocab = self.processor.tokenizer.get_vocab()
        unk_id = self.processor.tokenizer.unk_token_id
        char_ids = [
            vocab.get("|" if ch == " " else ch, unk_id)
            for ch in norm_text
            if ch not in {",", ".", "?", "!"}
        ]
        spans = viterbi_ctc_align(emissions, char_ids, blank_id=self.blank_id)

        # Reserve 1 frame for <eos> if possible
        eos_dur = 1 if total_mel_frames > len(tokens) else 0
        speech_frames = max(total_mel_frames - eos_dur, len(tokens))

        # Map character-level CTC spans proportionally to phoneme tokens
        if spans:
            scale = speech_frames / max(n_ctc, 1)
            char_durs = [max(1, round((end - start) * scale)) for _, start, end in spans]
            # Resample char_durs to match len(tokens)
            idx_map = np.linspace(0, len(char_durs) - 1, len(tokens)).round().astype(int)
            raw_durs = [char_durs[idx] for idx in idx_map]
            # Normalize sum to exact speech_frames
            total_raw = sum(raw_durs) or 1
            durs = [max(1, int(round(d * speech_frames / total_raw))) for d in raw_durs]
            diff = speech_frames - sum(durs)
            if diff != 0:
                durs[-1] = max(1, durs[-1] + diff)
        else:
            durs = distribute_frames_to_tokens(len(tokens), speech_frames)

        durs.append(eos_dur)
        return tokens, durs
