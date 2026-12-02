"""CLI training script for FastSpeech 2 Hausa."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastspeech2_hausa import ExperimentConfig, FastSpeech2Hausa, Trainer
from fastspeech2_hausa.data import HausaTTSCollate, HausaTTSDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FastSpeech 2 Hausa")
    parser.add_argument("--manifest", type=str, required=True, help="Path to train JSONL manifest")
    parser.add_argument("--val_manifest", type=str, default=None, help="Optional val JSONL manifest")
    parser.add_argument("--config", type=str, default=None, help="Optional JSON ExperimentConfig")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.device is not None:
        cfg.train.device = args.device

    torch.manual_seed(cfg.train.seed)

    train_ds = HausaTTSDataset(args.manifest, audio_cfg=cfg.audio)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        collate_fn=HausaTTSCollate(),
    )

    val_loader = None
    if args.val_manifest:
        val_ds = HausaTTSDataset(args.val_manifest, audio_cfg=cfg.audio)
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            collate_fn=HausaTTSCollate(),
        )

    model = FastSpeech2Hausa(cfg.model)
    trainer = Trainer(model, cfg, checkpoint_dir=args.checkpoint_dir)
    if args.resume:
        trainer.load_checkpoint(args.resume)

    for epoch in range(trainer.epoch + 1, cfg.train.epochs + 1):
        trainer.epoch = epoch
        train_metrics = trainer.train_epoch(train_loader)
        msg = f"Epoch {epoch}/{cfg.train.epochs} | train_loss={train_metrics['total_loss']:.4f}"
        if val_loader is not None:
            val_metrics = trainer.evaluate(val_loader)
            msg += f" | val_loss={val_metrics['total_loss']:.4f}"
        print(msg)

        if epoch % cfg.train.save_every_epochs == 0 or epoch == cfg.train.epochs:
            ckpt_path = trainer.save_checkpoint()
            print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
