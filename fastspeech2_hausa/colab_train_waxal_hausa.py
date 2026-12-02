"""Single-cell Google Colab training script for FastSpeech 2 + HiFi-GAN V2 on WaxalNLP (hau_tts).

Paste this entire file into ONE Google Colab cell after pushing `fastspeech2_hausa`
to your GitHub repository, and set `GITHUB_REPO_URL` below.
"""

# ==============================================================================
# 1. CONFIGURATION (Edit GITHUB_REPO_URL before running in Colab)
# ==============================================================================
GITHUB_REPO_URL = "https://github.com/issuleiman/fastspeech2-hausa.git"
REPO_DIR = "fastspeech2-hausa"
PACKAGE_SUBDIR = "fastspeech2_hausa"  # Set to "" if fastspeech2_hausa/ is the repo root

MAX_SAMPLES = 200          # Set to None to use the full hau_tts split
EPOCHS = 20
BATCH_SIZE = 8
VOCODER_EPOCHS = 5         # Set to 0 to skip HiFi-GAN V2 discriminator training
TEST_TEXT = "Ina kwana? Lafiya! Yau za mu tafi kasuwa."
# ==============================================================================

import json
import os
import subprocess
import sys
from pathlib import Path

# 2. Clone GitHub repo & install Colab dependencies
if not Path(REPO_DIR).exists():
    subprocess.check_call(["git", "clone", GITHUB_REPO_URL, REPO_DIR])
else:
    subprocess.check_call(["git", "-C", REPO_DIR, "pull"])

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "datasets", "transformers", "accelerate", "soundfile", "scipy",
])

pkg_root = Path(REPO_DIR) / PACKAGE_SUBDIR if PACKAGE_SUBDIR else Path(REPO_DIR)
sys.path.insert(0, str(pkg_root / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from scipy.io import wavfile
from scipy.signal import resample_poly
from torch.utils.data import DataLoader

from fastspeech2_hausa import (
    ExperimentConfig,
    FastSpeech2Hausa,
    HausaTTS,
    Trainer,
)
from fastspeech2_hausa.audio import extract_mel_and_energy
from fastspeech2_hausa.data import HausaTTSCollate, HausaTTSDataset, MMSHausaAligner
from fastspeech2_hausa.vocoder import (
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    discriminator_loss,
    feature_matching_loss,
    generator_loss,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 3. Load google/WaxalNLP (hau_tts)
print("Loading google/WaxalNLP (hau_tts)...")
ds_dict = load_dataset("google/WaxalNLP", "hau_tts")
split_name = "train" if "train" in ds_dict else list(ds_dict.keys())[0]
hf_ds = ds_dict[split_name]
if MAX_SAMPLES is not None:
    hf_ds = hf_ds.select(range(min(MAX_SAMPLES, len(hf_ds))))

cfg = ExperimentConfig()
cfg.train.device = device
cfg.train.batch_size = BATCH_SIZE
cfg.train.epochs = EPOCHS

# 4. Run MMS Hausa CTC Forced Alignment & build JSONL manifest
work_dir = Path("waxal_hausa_work")
wav_dir = work_dir / "wavs"
wav_dir.mkdir(parents=True, exist_ok=True)
manifest_path = work_dir / "train.jsonl"

print("Loading Meta MMS Hausa forced aligner (facebook/mms-1b-all, lang='hau')...")
aligner = MMSHausaAligner(device=device)

records = []
for idx, row in enumerate(hf_ds):
    audio_info = row["audio"]
    wav_arr = np.asarray(audio_info["array"], dtype=np.float32)
    orig_sr = int(audio_info["sampling_rate"])
    text = str(row.get("text") or row.get("transcript") or "").strip()
    if not text or len(wav_arr) < 1600:
        continue

    # Resample to FastSpeech 2 / HiFi-GAN V2 target sample rate (22050 Hz)
    if orig_sr != cfg.audio.sample_rate:
        g = int(np.gcd(orig_sr, cfg.audio.sample_rate))
        wav_22k = resample_poly(wav_arr, cfg.audio.sample_rate // g, orig_sr // g).astype(np.float32)
    else:
        wav_22k = wav_arr

    wav_22k = wav_22k / max(float(np.max(np.abs(wav_22k))), 1.0)
    wav_path = wav_dir / f"utt_{idx:05d}.wav"
    wavfile.write(str(wav_path), cfg.audio.sample_rate, (wav_22k * 32767.0).astype(np.int16))

    mel, _ = extract_mel_and_energy(torch.from_numpy(wav_22k), cfg.audio)
    tokens, durations = aligner.align_to_mel_durations(
        wav=wav_arr,
        orig_sr=orig_sr,
        text=text,
        total_mel_frames=mel.size(0),
    )
    if not tokens:
        continue

    token_spec = " ".join(f"{t.phoneme}@{t.tone}#{t.lang}" for t in tokens)
    records.append({
        "audio_path": str(wav_path),
        "text": text,
        "tokens": token_spec,
        "durations": durations,
    })

manifest_path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
print(f"Prepared {len(records)} CTC-aligned utterances at {manifest_path}")

# Free aligner VRAM before training
del aligner
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# 5. Train FastSpeech 2 Hausa
tts_ds = HausaTTSDataset(manifest_path, audio_cfg=cfg.audio)
train_loader = DataLoader(tts_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=HausaTTSCollate())

tts = HausaTTS(cfg).to(device)
trainer = Trainer(tts.acoustic_model, cfg, checkpoint_dir=work_dir / "checkpoints")

print("Training FastSpeech 2 Hausa...")
for epoch in range(1, EPOCHS + 1):
    trainer.epoch = epoch
    metrics = trainer.train_epoch(train_loader)
    if epoch % 5 == 0 or epoch == EPOCHS:
        print(f"Epoch {epoch}/{EPOCHS} | loss={metrics['total_loss']:.4f} | mel={metrics['mel_loss']:.4f}")
trainer.save_checkpoint("final")

# 6. Optional HiFi-GAN V2 + MPD/MSD Vocoder Training
if VOCODER_EPOCHS > 0:
    print("Training HiFi-GAN V2 with MPD + MSD discriminators...")
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)
    opt_g = torch.optim.AdamW(tts.vocoder.parameters(), lr=2e-4, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(msd.parameters()), lr=2e-4, betas=(0.8, 0.99)
    )
    seg_frames = 32  # 32 mel frames = 8192 audio samples per step
    for v_ep in range(1, VOCODER_EPOCHS + 1):
        g_losses = []
        for rec in records:
            _, pcm = wavfile.read(rec["audio_path"])
            wav_t = torch.from_numpy(pcm.astype(np.float32) / 32767.0).to(device)
            mel, _ = extract_mel_and_energy(wav_t, cfg.audio)
            if mel.size(0) < seg_frames + 1:
                continue
            start = int(np.random.randint(0, mel.size(0) - seg_frames))
            mel_seg = mel[start : start + seg_frames].unsqueeze(0)
            wav_seg = wav_t[start * 256 : (start + seg_frames) * 256].view(1, 1, -1)

            y_hat = tts.vocoder(mel_seg)
            min_len = min(wav_seg.size(-1), y_hat.size(-1))
            wav_seg, y_hat = wav_seg[..., :min_len], y_hat[..., :min_len]

            # Discriminator step
            opt_d.zero_grad()
            y_df_r, y_df_g, _, _ = mpd(wav_seg, y_hat.detach())
            y_ds_r, y_ds_g, _, _ = msd(wav_seg, y_hat.detach())
            loss_d = discriminator_loss(y_df_r, y_df_g) + discriminator_loss(y_ds_r, y_ds_g)
            loss_d.backward()
            opt_d.step()

            # Generator step
            opt_g.zero_grad()
            y_df_r, y_df_g, fmap_f_r, fmap_f_g = mpd(wav_seg, y_hat)
            y_ds_r, y_ds_g, fmap_s_r, fmap_s_g = msd(wav_seg, y_hat)
            loss_fm = feature_matching_loss(fmap_f_r, fmap_f_g) + feature_matching_loss(fmap_s_r, fmap_s_g)
            loss_adv = generator_loss(y_df_g) + generator_loss(y_ds_g)
            loss_mel_rec = F.l1_loss(
                extract_mel_and_energy(y_hat.squeeze(0).squeeze(0), cfg.audio)[0][:seg_frames],
                mel_seg.squeeze(0)[:seg_frames],
            ) * 45.0
            loss_g = loss_adv + loss_fm + loss_mel_rec
            loss_g.backward()
            opt_g.step()
            g_losses.append(float(loss_g.item()))
        if g_losses:
            print(f"Vocoder Epoch {v_ep}/{VOCODER_EPOCHS} | g_loss={np.mean(g_losses):.4f}")

# 7. Synthesize test Hausa audio
tts.eval()
out = tts.synthesize_wav(TEST_TEXT)
out_wav = tts.save_wav(out["waveform"], work_dir / "hausa_sample.wav")
print(f"Synthesized {TEST_TEXT!r} -> {out_wav}")

try:
    from IPython.display import Audio, display
    display(Audio(str(out_wav), rate=cfg.audio.sample_rate))
except ImportError:
    pass
