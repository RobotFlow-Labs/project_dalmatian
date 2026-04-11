"""Multi-source condition encoder (paper Sec. 3.2, Eq. 5-9).

Combines four signals:

1. Visual prototype layout embedding — projected to the model width.
2. Global text prompt "An aerial image with ..." (CLIP/T5 encoded upstream).
3. Per-object text prompts "An aerial image of {class}." (same encoder).
4. Fourier positional embedding over normalized (cx, cy, w, h).

A learned gated-attention block fuses them into a single sequence that can be
cross-attended by the FLUX backbone. The heavy lifting (FLUX transformer, text
encoder, VAE) is NOT implemented here — we wire the interfaces so the encoder
can be dropped into a full trainer once the weights are staged.
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import torch
from torch import nn


@dataclass
class ConditionBundle:
    prototype_tokens: torch.Tensor  # (B, P, D)
    text_global: torch.Tensor       # (B, Tg, D)
    text_instance: torch.Tensor     # (B, Ti, D)
    positional: torch.Tensor        # (B, P, D)

    def fused(self) -> torch.Tensor:
        return torch.cat(
            (self.text_global, self.text_instance, self.prototype_tokens + self.positional),
            dim=1,
        )


def _fourier_features(values: torch.Tensor, num_bands: int) -> torch.Tensor:
    """Sinusoidal positional features. values: (B, P, K)."""
    freqs = torch.arange(num_bands, device=values.device, dtype=values.dtype)
    freqs = 2.0 ** freqs * math.pi
    scaled = values.unsqueeze(-1) * freqs
    sin = torch.sin(scaled)
    cos = torch.cos(scaled)
    return torch.cat((sin, cos), dim=-1).flatten(start_dim=-2)


class GatedFusion(nn.Module):
    def __init__(self, dim: int, heads: int = 8) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(query)
        kv = self.norm_kv(context)
        attended, _ = self.attn(q, kv, kv, need_weights=False)
        gate = self.gate(attended)
        return query + gate * attended


class UAVGenConditioning(nn.Module):
    """Prototype + prompt + positional encoder used by the FLUX trainer."""

    def __init__(
        self,
        dim: int = 1024,
        prototype_dim: int = 256,
        num_fourier_bands: int = 6,
        heads: int = 8,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_fourier_bands = num_fourier_bands
        positional_dim = 4 * num_fourier_bands * 2  # sin/cos over (cx, cy, w, h)
        self.proto_proj = nn.Linear(prototype_dim, dim)
        self.positional_proj = nn.Linear(positional_dim, dim)
        self.text_global_proj = nn.Linear(dim, dim)
        self.text_instance_proj = nn.Linear(dim, dim)
        self.fusion = GatedFusion(dim, heads=heads)

    def forward(
        self,
        prototype_embeddings: torch.Tensor,
        prototype_boxes: torch.Tensor,
        text_global_embed: torch.Tensor,
        text_instance_embed: torch.Tensor,
    ) -> ConditionBundle:
        if prototype_boxes.shape[-1] != 4:
            raise ValueError("prototype_boxes must be (B, P, 4) in normalized xywh")

        proto_tokens = self.proto_proj(prototype_embeddings)
        positional = _fourier_features(prototype_boxes, self.num_fourier_bands)
        positional = self.positional_proj(positional)
        text_global = self.text_global_proj(text_global_embed)
        text_instance = self.text_instance_proj(text_instance_embed)

        bundle = ConditionBundle(
            prototype_tokens=proto_tokens,
            text_global=text_global,
            text_instance=text_instance,
            positional=positional,
        )
        fused = self.fusion(bundle.fused(), bundle.fused())
        p = proto_tokens.shape[1]
        tg = text_global.shape[1]
        ti = text_instance.shape[1]
        return ConditionBundle(
            prototype_tokens=fused[:, tg + ti : tg + ti + p],
            text_global=fused[:, :tg],
            text_instance=fused[:, tg : tg + ti],
            positional=positional,
        )
