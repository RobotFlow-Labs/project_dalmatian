"""Paper-faithful training loop skeleton.

The loop is intentionally headless — it accepts any `nn.Module` that consumes
noisy latents + condition tokens and returns a velocity/noise prediction. The
actual FLUX backbone is loaded by the concrete entrypoint script once weights
are staged.

The trainer does NOT auto-start when imported, does NOT reach out to HF, and
hard-fails fast if the dataset / backbone / weights are missing. Fail-loud is
the ANIMA default — we never silently train on random noise.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .conditioning import UAVGenConditioning
from .dataset import UAVLayoutDataset
from .scheduler import FlowMatchingSchedule


class LatentEncoder(Protocol):
    def encode(self, image_paths: list[str]) -> torch.Tensor: ...


class TextEncoder(Protocol):
    def encode_global(self, prompts: list[str]) -> torch.Tensor: ...
    def encode_instance(self, prompts: list[list[str]]) -> torch.Tensor: ...


@dataclass
class TrainState:
    step: int = 0
    best_loss: float = math.inf
    history: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"step": self.step, "best_loss": self.best_loss, "history": self.history}


@dataclass
class TrainerConfig:
    total_steps: int
    learning_rate: float
    batch_size: int
    grad_clip: float = 1.0
    warmup_steps: int = 500
    save_every: int = 2000
    eval_every: int = 1000
    bf16: bool = True
    seed: int = 42
    checkpoint_dir: Path = Path("/mnt/artifacts-datai/checkpoints/project_dalmatian")
    log_dir: Path = Path("/mnt/artifacts-datai/logs/project_dalmatian")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_with_warmup(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


class UAVGenTrainer:
    def __init__(
        self,
        config: TrainerConfig,
        backbone: nn.Module,
        conditioning: UAVGenConditioning,
        schedule: FlowMatchingSchedule,
        latent_encoder: LatentEncoder,
        text_encoder: TextEncoder,
        dataset: UAVLayoutDataset,
        device: torch.device,
    ) -> None:
        self.config = config
        self.backbone = backbone
        self.conditioning = conditioning
        self.schedule = schedule
        self.latent_encoder = latent_encoder
        self.text_encoder = text_encoder
        self.dataset = dataset
        self.device = device
        self.state = TrainState()

        _set_seed(config.seed)
        config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        config.log_dir.mkdir(parents=True, exist_ok=True)

        params = list(backbone.parameters()) + list(conditioning.parameters())
        self.optimizer = torch.optim.AdamW(params, lr=config.learning_rate)

    def _loader(self) -> DataLoader:
        return DataLoader(
            self.dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=self.device.type == "cuda",
            collate_fn=UAVLayoutDataset.collate,
        )

    def train_step(self, batch: dict) -> float:
        self.backbone.train()
        self.conditioning.train()

        latents = self.latent_encoder.encode(batch["image_paths"])
        latents = latents.to(self.device)
        noise = torch.randn_like(latents)
        timesteps = self.schedule.sample_timesteps(latents.shape[0], self.device)
        noisy = self.schedule.add_noise(latents, noise, timesteps)
        target = self.schedule.target(latents, noise)

        text_global = self.text_encoder.encode_global(batch["global_prompts"]).to(self.device)
        text_instance = self.text_encoder.encode_instance(batch["instance_prompts"]).to(self.device)

        proto_emb = batch["prototype_embeddings"].to(self.device)
        proto_boxes = batch["prototype_boxes"].to(self.device)

        autocast_enabled = bool(self.config.bf16 and self.device.type == "cuda")
        with torch.autocast(
            device_type="cuda" if autocast_enabled else "cpu",
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            bundle = self.conditioning(
                prototype_embeddings=proto_emb,
                prototype_boxes=proto_boxes,
                text_global_embed=text_global,
                text_instance_embed=text_instance,
            )
            prediction = self.backbone(noisy, timesteps=timesteps, context=bundle.fused())
            loss = torch.nn.functional.mse_loss(prediction, target.to(prediction.dtype))

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.backbone.parameters()) + list(self.conditioning.parameters()),
            self.config.grad_clip,
        )
        lr_scale = _cosine_with_warmup(
            self.state.step, self.config.warmup_steps, self.config.total_steps
        )
        for group in self.optimizer.param_groups:
            group["lr"] = self.config.learning_rate * lr_scale
        self.optimizer.step()
        return float(loss.detach().cpu())

    def save(self, name: str = "latest") -> Path:
        path = self.config.checkpoint_dir / f"{name}.pth"
        payload = {
            "step": self.state.step,
            "best_loss": self.state.best_loss,
            "backbone": self.backbone.state_dict(),
            "conditioning": self.conditioning.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        torch.save(payload, path)
        return path

    def _prune_periodic_checkpoints(self, keep: int = 2) -> None:
        """Keep only the most recent `keep` periodic checkpoints (step_*.pth).

        ``best.pth`` and ``latest.pth`` are never touched — this only affects
        the periodic `save_every` rotation so `/mnt/artifacts-datai/` does not
        fill up on long runs.
        """
        periodic = sorted(
            self.config.checkpoint_dir.glob("step_*.pth"),
            key=lambda p: p.stat().st_mtime,
        )
        for stale in periodic[:-keep]:
            try:
                stale.unlink()
            except OSError:
                continue

    def log(self, metrics: dict) -> None:
        self.state.history.append({"step": self.state.step, **metrics})
        log_path = self.config.log_dir / "training_history.json"
        log_path.write_text(json.dumps(self.state.to_dict(), indent=2), encoding="utf-8")

    def fit(
        self,
        on_step: Callable[[int, float], None] | None = None,
    ) -> TrainState:
        loader = self._loader()
        loader_iter = iter(loader)
        while self.state.step < self.config.total_steps:
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                batch = next(loader_iter)
            loss = self.train_step(batch)
            self.state.step += 1
            if loss < self.state.best_loss:
                self.state.best_loss = loss
                self.save("best")
            if self.state.step % self.config.save_every == 0:
                self.save(f"step_{self.state.step}")
                self._prune_periodic_checkpoints(keep=2)
            if on_step is not None:
                on_step(self.state.step, loss)
            self.log({"loss": loss})
        return self.state
