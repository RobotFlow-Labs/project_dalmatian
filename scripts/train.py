#!/usr/bin/env python
"""DALMATIAN training entrypoint.

Not runnable until:
  1. FLUX.1-dev weights are staged at /mnt/forge-data/models/flux/FLUX.1-dev
  2. VisDrone + UAVDT layout shards exist under /mnt/forge-data/datasets/dalmatian/
  3. GPUs 2-7 are released by NIGHTHAWK (see .claude/NIGHTHAWK_NOTICE.md)

Fails loud with a checklist if any precondition is missing — never silently
trains on random init + random data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REQUIRED_ASSETS = [
    ("FLUX.1-dev backbone", Path("/mnt/forge-data/models/flux/FLUX.1-dev")),
    ("VisDrone shards", Path("/mnt/forge-data/datasets/dalmatian/visdrone.layouts.jsonl")),
    ("UAVDT shards", Path("/mnt/forge-data/datasets/dalmatian/uavdt.layouts.jsonl")),
]


def _preflight() -> list[str]:
    missing: list[str] = []
    for name, path in REQUIRED_ASSETS:
        if not path.exists():
            missing.append(f"[MISSING] {name} -> {path}")
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description="DALMATIAN FLUX trainer")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--backend", default="cuda", choices=("cuda", "mlx", "cpu"))
    parser.add_argument("--total-steps", type=int, default=60000)
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Skip preflight (only for schema dry-runs, never real training)",
    )
    args = parser.parse_args()

    missing = _preflight()
    if missing and not args.allow_missing:
        print("DALMATIAN training preflight FAILED:\n", file=sys.stderr)
        for line in missing:
            print(f"  {line}", file=sys.stderr)
        print(
            "\nRefusing to start — see NEXT_STEPS.md and PIPELINE_MAP.md.\n"
            "GPUs 2-7 are locked by NIGHTHAWK. When released, stage the assets\n"
            "above and re-run this command.",
            file=sys.stderr,
        )
        return 2

    # Import here so `--help` does not require torch to be installed.
    import torch

    from anima_dalmatian.config import load_config
    from anima_dalmatian.trainer import (
        UAVGenConditioning,
        UAVLayoutDataset,
        build_scheduler,
    )
    from anima_dalmatian.trainer.trainer import TrainerConfig, UAVGenTrainer

    config = load_config(args.config)
    device = torch.device("cuda" if args.backend == "cuda" and torch.cuda.is_available() else "cpu")

    conditioning = UAVGenConditioning(dim=1024, prototype_dim=256).to(device)
    schedule = build_scheduler("flow_matching", total_steps=args.total_steps)

    # NOTE: real FLUX backbone + encoders are loaded in the concrete runner
    # once weights exist. The scaffold intentionally refuses to guess.
    raise RuntimeError(
        "FLUX backbone loader not wired yet — see PIPELINE_MAP Phase 2. "
        "Run with --allow-missing only for schema checks."
    )


if __name__ == "__main__":
    raise SystemExit(main())
