"""CLI inference script for all-in-one Hausa Text-to-Waveform (FastSpeech 2 + HiFi-GAN V2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastspeech2_hausa import ExperimentConfig, HausaTTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthesize audio (.wav) or Mel-spectrogram (.npy) from Hausa text"
    )
    parser.add_argument("--text", type=str, required=True, help="Hausa text to synthesize")
    parser.add_argument("--checkpoint", type=str, default=None, help="FastSpeech 2 checkpoint .pt")
    parser.add_argument("--vocoder_ckpt", type=str, default=None, help="Optional HiFi-GAN V2 .pt")
    parser.add_argument("--out_wav", type=str, default="output.wav", help="Output .wav path")
    parser.add_argument("--out_mel", type=str, default=None, help="Optional .npy mel output path")
    parser.add_argument("--duration_control", type=float, default=1.0)
    parser.add_argument("--pitch_control", type=float, default=1.0)
    parser.add_argument("--energy_control", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        cfg = ckpt.get("config", ExperimentConfig())
        tts = HausaTTS(cfg).to(device)
        tts.acoustic_model.load_state_dict(ckpt["model_state"])
    else:
        cfg = ExperimentConfig()
        tts = HausaTTS(cfg).to(device)

    if args.vocoder_ckpt:
        v_ckpt = torch.load(args.vocoder_ckpt, map_location=device, weights_only=False)
        state = v_ckpt.get("generator", v_ckpt.get("model_state", v_ckpt))
        tts.vocoder.load_state_dict(state)

    tts.eval()
    out = tts.synthesize_wav(
        args.text,
        duration_control=args.duration_control,
        pitch_control=args.pitch_control,
        energy_control=args.energy_control,
    )
    wav_path = tts.save_wav(out["waveform"], args.out_wav)
    print(f"Saved waveform {tuple(out['waveform'].shape)} to {wav_path}")

    if args.out_mel:
        mel = out["mel_after"].squeeze(0).cpu().numpy()
        np.save(args.out_mel, mel)
        print(f"Saved mel-spectrogram {mel.shape} to {args.out_mel}")


if __name__ == "__main__":
    main()
