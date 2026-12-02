"""Acoustic feature extraction (Mel-spectrogram, Energy, F0) without torchaudio."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly

from ..config import AudioConfig


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def build_mel_filterbank(cfg: AudioConfig) -> torch.Tensor:
    """Create an (n_mel_channels, n_fft // 2 + 1) triangular Mel filterbank."""
    n_freqs = cfg.n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, cfg.sample_rate / 2.0, n_freqs)
    mel_min = _hz_to_mel(cfg.mel_fmin)
    mel_max = _hz_to_mel(cfg.mel_fmax)
    mel_points = np.linspace(mel_min, mel_max, cfg.n_mel_channels + 2)
    hz_points = _mel_to_hz(mel_points)

    fb = np.zeros((cfg.n_mel_channels, n_freqs), dtype=np.float32)
    for m in range(1, cfg.n_mel_channels + 1):
        f_left, f_center, f_right = hz_points[m - 1], hz_points[m], hz_points[m + 1]
        up = (fft_freqs - f_left) / max(f_center - f_left, 1e-8)
        down = (f_right - fft_freqs) / max(f_right - f_center, 1e-8)
        fb[m - 1] = np.maximum(0.0, np.minimum(up, down))
        # Slaney area normalization
        enorm = 2.0 / max(f_right - f_left, 1e-8)
        fb[m - 1] *= enorm
    return torch.from_numpy(fb)


def load_wav(path: str | Path, target_sr: int) -> torch.Tensor:
    """Load a mono float32 waveform normalized to [-1, 1] and resample if needed."""
    sr, data = wavfile.read(str(path))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        audio = data.astype(np.float32) / max_val
    else:
        audio = data.astype(np.float32)

    if sr != target_sr:
        gcd = int(np.gcd(sr, target_sr))
        audio = resample_poly(audio, target_sr // gcd, sr // gcd).astype(np.float32)
    return torch.from_numpy(audio)


def extract_mel_and_energy(
    wav: torch.Tensor, cfg: AudioConfig
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute log-Mel spectrogram (T, n_mel) and frame L2 energy (T,)."""
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    window = torch.hann_window(cfg.win_length, device=wav.device)
    stft = torch.stft(
        wav,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    mag = torch.abs(stft).squeeze(0)  # (F, T)
    energy = torch.norm(mag, dim=0)  # (T,)
    mel_fb = build_mel_filterbank(cfg).to(wav.device)
    mel = torch.matmul(mel_fb, mag)  # (n_mel, T)
    log_mel = torch.log(torch.clamp(mel, min=1e-5)).transpose(0, 1)  # (T, n_mel)
    return log_mel, energy


def extract_f0_autocorr(wav: torch.Tensor, cfg: AudioConfig) -> torch.Tensor:
    """Lightweight frame-level F0 contour (Hz) via normalized autocorrelation."""
    x = wav.squeeze(0).cpu().numpy().astype(np.float32)
    n_frames = 1 + len(x) // cfg.hop_length
    pad = cfg.win_length // 2
    x_pad = np.pad(x, (pad, pad), mode="reflect")

    min_lag = max(1, int(cfg.sample_rate / cfg.f0_max))
    max_lag = max(min_lag + 1, int(cfg.sample_rate / cfg.f0_min))
    f0 = np.zeros(n_frames, dtype=np.float32)

    for i in range(n_frames):
        start = i * cfg.hop_length
        frame = x_pad[start : start + cfg.win_length]
        if len(frame) < cfg.win_length or np.sqrt(np.mean(frame ** 2)) < 1e-3:
            continue
        frame = frame - np.mean(frame)
        ac = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
        if ac[0] <= 1e-8:
            continue
        ac = ac / ac[0]
        search = ac[min_lag : min(max_lag, len(ac))]
        if len(search) == 0:
            continue
        best_idx = int(np.argmax(search))
        if search[best_idx] > 0.3:
            f0[i] = float(cfg.sample_rate) / float(min_lag + best_idx)

    return torch.from_numpy(f0)


def interpolate_and_normalize(values: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Linearly interpolate unvoiced (<=0) frames and z-score normalize."""
    arr = values.cpu().numpy().astype(np.float32)
    nonzero = np.where(arr > 0)[0]
    if len(nonzero) == 0:
        return torch.zeros_like(values)
    if len(nonzero) == 1:
        arr[:] = arr[nonzero[0]]
    else:
        idx = np.arange(len(arr))
        arr = np.interp(idx, nonzero, arr[nonzero]).astype(np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    arr = (arr - mean) / max(std, eps)
    return torch.from_numpy(arr).to(values.device)
