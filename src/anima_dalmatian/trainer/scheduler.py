"""Diffusion / flow-matching scheduler wrapper.

Resolves the ambiguity between the paper body (60K iterations, 1xA800, DDPM)
and the supplement (30K steps, 8x3080Ti, flow matching). The user picks one via
config; both paths expose the same `sample_timesteps` / `add_noise` API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

SchedulerKind = Literal["ddpm", "flow_matching"]


@dataclass
class FlowMatchingSchedule:
    kind: SchedulerKind
    total_steps: int
    min_timestep: float = 0.0
    max_timestep: float = 1.0

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        u = torch.rand(batch_size, device=device)
        return self.min_timestep + (self.max_timestep - self.min_timestep) * u

    def add_noise(
        self,
        clean: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        if clean.shape != noise.shape:
            raise ValueError("clean and noise must share shape")
        if self.kind == "flow_matching":
            t = timesteps.view(-1, *([1] * (clean.ndim - 1)))
            return (1.0 - t) * clean + t * noise
        # DDPM linear schedule fallback
        alpha = 1.0 - timesteps.view(-1, *([1] * (clean.ndim - 1)))
        return alpha.sqrt() * clean + (1 - alpha).sqrt() * noise

    def target(
        self,
        clean: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        if self.kind == "flow_matching":
            return noise - clean
        return noise


def build_scheduler(kind: SchedulerKind, total_steps: int) -> FlowMatchingSchedule:
    if kind not in ("ddpm", "flow_matching"):
        raise ValueError(f"Unsupported scheduler kind: {kind}")
    return FlowMatchingSchedule(kind=kind, total_steps=total_steps)
