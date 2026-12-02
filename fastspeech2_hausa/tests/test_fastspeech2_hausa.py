"""Comprehensive unit and integration tests for fastspeech2_hausa."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastspeech2_hausa import (
    ExperimentConfig,
    FastSpeech2Hausa,
    FastSpeech2HausaLoss,
    HausaTTS,
    HausaTextFrontend,
    HiFiGANV2Generator,
    ModelConfig,
    Trainer,
    encode_tokens,
    vocab_summary,
)
from fastspeech2_hausa.audio import (
    extract_f0_autocorr,
    extract_mel_and_energy,
    interpolate_and_normalize,
    load_wav,
)
from fastspeech2_hausa.data import (
    HausaTTSCollate,
    HausaTTSDataset,
    distribute_frames_to_tokens,
    viterbi_ctc_align,
)
from fastspeech2_hausa.text import ID_TO_PHONEME, ID_TO_TONE
from fastspeech2_hausa.vocoder import (
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    discriminator_loss,
    feature_matching_loss,
    generator_loss,
)


class TestVocabAndG2P(unittest.TestCase):
    def test_vocab_summary(self) -> None:
        s = vocab_summary()
        self.assertEqual(s["phoneme_vocab_size"], 54)
        self.assertEqual(s["tone_vocab_size"], 4)
        self.assertEqual(s["lang_vocab_size"], 3)

    def test_g2p_digraphs_and_implosives(self) -> None:
        fe = HausaTextFrontend()
        tokens = fe.text_to_tokens("Ƙasa da ɗaki, ƴaƴa kwana.")
        phonemes = [t.phoneme for t in tokens]
        self.assertIn("ƙ", phonemes)
        self.assertIn("ɗ", phonemes)
        self.assertIn("ʼy", phonemes)
        self.assertIn("kw", phonemes)

    def test_diacritic_tone_and_length(self) -> None:
        fe = HausaTextFrontend()
        p_ids, t_ids, _ = fe.encode_text("fārā fàrā", add_eos=False)
        phs = [ID_TO_PHONEME[i] for i in p_ids]
        tones = [ID_TO_TONE[i] for i in t_ids]
        self.assertEqual(phs, ["f", "a:", "r", "a:", "<sp>", "f", "a", "r", "a:"])
        self.assertEqual(tones, ["NONE", "H", "NONE", "H", "NONE", "NONE", "L", "NONE", "H"])

    def test_code_switched_token_encoding(self) -> None:
        p_ids, t_ids, l_ids = encode_tokens("z a:@H <sp> s#EN k#EN u:#EN l#EN")
        self.assertEqual(len(p_ids), len(t_ids))
        self.assertEqual(len(p_ids), len(l_ids))


class TestAudioAndModel(unittest.TestCase):
    def test_audio_feature_extraction(self) -> None:
        cfg = ExperimentConfig().audio
        t = np.linspace(0, 0.5, int(cfg.sample_rate * 0.5), endpoint=False)
        wav = torch.from_numpy((0.5 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32))
        mel, energy = extract_mel_and_energy(wav, cfg)
        f0 = extract_f0_autocorr(wav, cfg)
        self.assertEqual(mel.shape[1], cfg.n_mel_channels)
        self.assertEqual(mel.shape[0], energy.shape[0])
        f0_norm = interpolate_and_normalize(f0)
        self.assertEqual(f0_norm.shape, f0.shape)

    def test_model_train_and_synthesize_text(self) -> None:
        cfg = ModelConfig(d_model=64, encoder_layers=2, decoder_layers=2, fft_conv1d_filter_size=128)
        model = FastSpeech2Hausa(cfg)
        criterion = FastSpeech2HausaLoss()

        p_ids, t_ids, l_ids = encode_tokens("f a:@H r a:@H")
        B, T_src = 2, len(p_ids)
        phoneme_ids = torch.tensor([p_ids, p_ids], dtype=torch.long)
        tone_ids = torch.tensor([t_ids, t_ids], dtype=torch.long)
        lang_ids = torch.tensor([l_ids, l_ids], dtype=torch.long)
        src_lens = torch.tensor([T_src, T_src], dtype=torch.long)
        durations = torch.full((B, T_src), 4, dtype=torch.long)
        mel_lens = durations.sum(dim=1)
        T_mel = int(mel_lens.max().item())

        mel_target = torch.randn(B, T_mel, cfg.n_mel_channels)
        pitch_target = torch.randn(B, T_mel).clamp(-2.5, 2.5)
        energy_target = torch.randn(B, T_mel).clamp(-2.5, 2.5)

        out = model(
            phoneme_ids=phoneme_ids,
            tone_ids=tone_ids,
            src_lens=src_lens,
            lang_ids=lang_ids,
            mel_lens=mel_lens,
            duration_target=durations,
            pitch_target=pitch_target,
            energy_target=energy_target,
        )
        losses = criterion(out, mel_target, durations, pitch_target, energy_target)
        losses["total_loss"].backward()

        self.assertIsNotNone(model.encoder.phoneme_emb.weight.grad)
        self.assertIsNotNone(model.encoder.tone_emb.weight.grad)
        self.assertIsNotNone(model.encoder.lang_emb.weight.grad)

        syn = model.synthesize_text("Ina kwana? Lafiya!")
        self.assertEqual(syn["mel_after"].dim(), 3)
        self.assertEqual(syn["mel_after"].shape[2], cfg.n_mel_channels)


class TestDatasetTrainerAndConfig(unittest.TestCase):
    def test_end_to_end_dataset_trainer_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sr = 22050
            t = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False)
            sig = (0.4 * np.sin(2 * np.pi * 200.0 * t) * 32767.0).astype(np.int16)
            wav_path = tmp_dir / "clip.wav"
            wavfile.write(str(wav_path), sr, sig)

            manifest = tmp_dir / "train.jsonl"
            records = [
                {"audio_path": str(wav_path), "text": "Ina kwana?"},
                {"audio_path": str(wav_path), "text": "Lafiya!"},
            ]
            manifest.write_text(
                "\n".join(json.dumps(r) for r in records), encoding="utf-8"
            )

            cfg = ExperimentConfig()
            cfg.model = ModelConfig(
                d_model=64,
                encoder_layers=2,
                decoder_layers=2,
                fft_conv1d_filter_size=128,
            )
            cfg.train.batch_size = 2

            cfg_path = tmp_dir / "exp.json"
            cfg.save(cfg_path)
            loaded_cfg = ExperimentConfig.load(cfg_path)
            self.assertEqual(loaded_cfg.model.d_model, 64)

            ds = HausaTTSDataset(manifest, audio_cfg=loaded_cfg.audio)
            loader = DataLoader(ds, batch_size=2, collate_fn=HausaTTSCollate())

            model = FastSpeech2Hausa(loaded_cfg.model)
            trainer = Trainer(model, loaded_cfg, checkpoint_dir=tmp_dir / "ckpts")
            trainer.epoch = 1
            train_metrics = trainer.train_epoch(loader)
            val_metrics = trainer.evaluate(loader)

            self.assertIn("total_loss", train_metrics)
            self.assertIn("total_loss", val_metrics)

            ckpt = trainer.save_checkpoint()
            self.assertTrue(ckpt.exists())
            trainer.load_checkpoint(ckpt)
            self.assertEqual(trainer.epoch, 1)

    def test_unified_hausa_tts_with_hifigan_v2(self) -> None:
        cfg = ExperimentConfig()
        cfg.model = ModelConfig(
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
            fft_conv1d_filter_size=128,
        )
        tts = HausaTTS(cfg)
        out = tts.synthesize_wav("Ina kwana? Lafiya!")
        mel_frames = out["mel_after"].shape[1]
        self.assertEqual(out["waveform"].shape, (mel_frames * 256,))

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = tts.save_wav(out["waveform"], Path(tmp) / "hausa.wav")
            self.assertTrue(wav_path.exists())
            sr, pcm = wavfile.read(str(wav_path))
            self.assertEqual(sr, cfg.audio.sample_rate)
            self.assertEqual(len(pcm), mel_frames * 256)

    def test_viterbi_ctc_align_and_discriminators(self) -> None:
        emissions = torch.log_softmax(torch.randn(20, 10), dim=-1)
        spans = viterbi_ctc_align(emissions, [1, 2, 3, 4], blank_id=0)
        self.assertEqual(len(spans), 4)
        for tid, start, end in spans:
            self.assertLess(start, end)
        self.assertEqual(sum(distribute_frames_to_tokens(5, 17)), 17)

        mpd = MultiPeriodDiscriminator(periods=(2, 3))
        msd = MultiScaleDiscriminator()
        real = torch.randn(1, 1, 2048)
        fake = torch.randn(1, 1, 2048)
        y_df_r, y_df_g, fmap_f_r, fmap_f_g = mpd(real, fake)
        y_ds_r, y_ds_g, fmap_s_r, fmap_s_g = msd(real, fake)
        d_loss = discriminator_loss(y_df_r, y_df_g) + discriminator_loss(y_ds_r, y_ds_g)
        g_loss = (
            generator_loss(y_df_g)
            + generator_loss(y_ds_g)
            + feature_matching_loss(fmap_f_r, fmap_f_g)
            + feature_matching_loss(fmap_s_r, fmap_s_g)
        )
        self.assertGreater(float(d_loss.item()), 0.0)
        self.assertGreater(float(g_loss.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
