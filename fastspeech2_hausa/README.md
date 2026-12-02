# FastSpeech 2 Hausa

A modular PyTorch implementation of **FastSpeech 2** ([arXiv:2006.04558](https://arxiv.org/abs/2006.04558)) customized for the **Hausa language** (and Hausa–English code-switching).

## Key Customizations
- **Hausa Phoneme Vocabulary (`text/vocab.py`)**: Includes implosives/ejectives (`ɓ`, `ɗ`, `ƙ`, `ʼy`), Hausa digraphs (`kw`, `gw`, `ƙw`, `ky`, `gy`, `ƙy`, `ts`, `sh`, `fy`), and separate short vs. long vowels (`a` vs `a:`).
- **Lexical Tone Embeddings (`model/encoder.py`)**: Adds explicit `NONE / H / L / HL` tone embeddings into the Encoder so the Variance Adaptor's Pitch Predictor has direct lexical tone conditioning.
- **Language-ID Embeddings (`model/encoder.py`)**: Optional `NONE / HA / EN` token-level language embeddings for code-switched utterances.
- **Hausa Text Normalizer & G2P (`text/g2p.py`)**: Normalizes Unicode (`ƴ` / `'y` → `ʼy`), groups digraphs, parses diacritic tone/length markers, and supports a pronunciation/tone lexicon.
- **Audio Feature Pipeline (`audio/features.py`)**: Pure `torch` + `scipy` + `numpy` log-Mel spectrogram, frame energy, and F0 extraction (no `torchaudio` dependency).
- **Dataset, Trainer & CLI (`data/`, `trainer.py`, `scripts/`)**: JSONL manifest dataset, padding collator, AdamW + Noam warmup trainer, checkpointing, and CLI scripts.

## Directory Layout
```text
fastspeech2_hausa/
├── pyproject.toml
├── requirements.txt
├── README.md
├── scripts/
│   ├── train.py
│   └── infer.py
├── src/fastspeech2_hausa/
│   ├── config.py
│   ├── trainer.py
│   ├── audio/
│   ├── data/
│   ├── model/
│   └── text/
└── tests/
    └── test_fastspeech2_hausa.py
```

## Quick Start

Run the test suite from inside `fastspeech2_hausa/`:
```bash
set PYTHONPATH=src
python -m unittest discover -s tests -v
```

Train on a JSONL manifest:
```bash
python scripts/train.py --manifest data/train.jsonl --epochs 20 --batch_size 16
```

Run inference from raw Hausa text (saves predicted mel-spectrogram `.npy` for a vocoder like HiFi-GAN):
```bash
python scripts/infer.py --checkpoint checkpoints/checkpoint_epoch_20.pt --text "Ina kwana? Lafiya!" --out_mel out.npy
```
