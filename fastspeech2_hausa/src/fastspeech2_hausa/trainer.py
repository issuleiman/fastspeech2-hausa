"""Training loop, Noam warmup scheduler, and checkpointing for FastSpeech 2 Hausa."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .model import FastSpeech2Hausa, FastSpeech2HausaLoss


class NoamScheduler:
    """Transformer/FastSpeech 2 learning rate schedule with linear warmup."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int,
        warmup_steps: int = 4000,
        lr_scale: float = 1.0,
    ) -> None:
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = max(1, warmup_steps)
        self.lr_scale = lr_scale
        self.step_num = 0

    def step(self) -> float:
        self.step_num += 1
        lr = (
            self.lr_scale
            * (self.d_model ** -0.5)
            * min(self.step_num ** -0.5, self.step_num * (self.warmup_steps ** -1.5))
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr


class Trainer:
    """Manages FastSpeech 2 Hausa training, evaluation, and checkpoints."""

    def __init__(
        self,
        model: FastSpeech2Hausa,
        cfg: ExperimentConfig,
        checkpoint_dir: str | Path = "checkpoints",
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.train.device)
        self.model = model.to(self.device)
        self.criterion = FastSpeech2HausaLoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.train.learning_rate,
            betas=cfg.train.betas,
            eps=cfg.train.eps,
            weight_decay=cfg.train.weight_decay,
        )
        self.scheduler = NoamScheduler(
            self.optimizer,
            d_model=cfg.model.d_model,
            warmup_steps=cfg.train.warmup_steps,
        )
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.epoch = 0

    def _move_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device) for k, v in batch.items()}

    def train_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.train()
        totals: dict[str, float] = {}
        steps = 0

        for raw_batch in loader:
            batch = self._move_batch(raw_batch)
            self.optimizer.zero_grad(set_to_none=True)

            outputs = self.model(
                phoneme_ids=batch["phoneme_ids"],
                tone_ids=batch["tone_ids"],
                src_lens=batch["src_lens"],
                lang_ids=batch["lang_ids"],
                mel_lens=batch["mel_lens"],
                duration_target=batch["duration_target"],
                pitch_target=batch["pitch_target"],
                energy_target=batch["energy_target"],
            )
            losses = self.criterion(
                outputs=outputs,
                mel_target=batch["mel_target"],
                duration_target=batch["duration_target"],
                pitch_target=batch["pitch_target"],
                energy_target=batch["energy_target"],
            )
            losses["total_loss"].backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip_norm)
            self.optimizer.step()
            self.scheduler.step()

            for k, v in losses.items():
                totals[k] = totals.get(k, 0.0) + float(v.item())
            steps += 1

        return {k: v / max(1, steps) for k, v in totals.items()}

    @torch.inference_mode()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        totals: dict[str, float] = {}
        steps = 0

        for raw_batch in loader:
            batch = self._move_batch(raw_batch)
            outputs = self.model(
                phoneme_ids=batch["phoneme_ids"],
                tone_ids=batch["tone_ids"],
                src_lens=batch["src_lens"],
                lang_ids=batch["lang_ids"],
                mel_lens=batch["mel_lens"],
                duration_target=batch["duration_target"],
                pitch_target=batch["pitch_target"],
                energy_target=batch["energy_target"],
            )
            losses = self.criterion(
                outputs=outputs,
                mel_target=batch["mel_target"],
                duration_target=batch["duration_target"],
                pitch_target=batch["pitch_target"],
                energy_target=batch["energy_target"],
            )
            for k, v in losses.items():
                totals[k] = totals.get(k, 0.0) + float(v.item())
            steps += 1

        return {k: v / max(1, steps) for k, v in totals.items()}

    def save_checkpoint(self, tag: Optional[str] = None) -> Path:
        name = f"checkpoint_{tag or f'epoch_{self.epoch}'}.pt"
        path = self.checkpoint_dir / name
        torch.save(
            {
                "epoch": self.epoch,
                "step_num": self.scheduler.step_num,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "config": self.cfg,
            },
            path,
        )
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.epoch = int(ckpt.get("epoch", 0))
        self.scheduler.step_num = int(ckpt.get("step_num", 0))
