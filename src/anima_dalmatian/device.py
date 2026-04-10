"""Dual-compute backend discovery utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

BackendName = Literal["auto", "mlx", "cuda", "cpu"]


@dataclass(frozen=True)
class BackendInfo:
    requested: BackendName
    resolved: Literal["mlx", "cuda", "cpu"]
    reason: str


def _mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def resolve_backend(requested: BackendName | None = None) -> BackendInfo:
    target = (requested or os.environ.get("ANIMA_BACKEND", "auto")).lower()
    if target not in {"auto", "mlx", "cuda", "cpu"}:
        raise ValueError(f"Unsupported backend: {target}")

    if target == "mlx":
        if not _mlx_available():
            raise RuntimeError("MLX requested but mlx is not installed")
        return BackendInfo("mlx", "mlx", "requested backend available")

    if target == "cuda":
        if not _cuda_available():
            raise RuntimeError("CUDA requested but torch.cuda is unavailable")
        return BackendInfo("cuda", "cuda", "requested backend available")

    if target == "cpu":
        return BackendInfo("cpu", "cpu", "requested backend available")

    if _mlx_available():
        return BackendInfo("auto", "mlx", "mlx detected")
    if _cuda_available():
        return BackendInfo("auto", "cuda", "torch cuda detected")
    return BackendInfo("auto", "cpu", "falling back to cpu")


def get_backend(requested: BackendName | None = None) -> str:
    return resolve_backend(requested).resolved


def get_device(requested: BackendName | None = None):
    resolved = resolve_backend(requested)
    if resolved.resolved == "mlx":
        return "mlx"

    import torch

    if resolved.resolved == "cuda":
        return torch.device("cuda")
    return torch.device("cpu")
