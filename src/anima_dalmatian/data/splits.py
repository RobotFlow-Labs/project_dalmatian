"""Deterministic 80/10/10 split indices for reproducibility."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SplitIndices:
    train: list[int]
    val: list[int]
    test: list[int]

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {"train": self.train, "val": self.val, "test": self.test},
                indent=2,
            ),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "SplitIndices":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(train=data["train"], val=data["val"], test=data["test"])


def make_splits(
    total: int,
    seed: int = 42,
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
) -> SplitIndices:
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 < train_ratio < 1 or not 0 <= val_ratio < 1:
        raise ValueError("ratios must live in (0,1)")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must leave room for test")

    rng = random.Random(seed)
    indices = list(range(total))
    rng.shuffle(indices)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    return SplitIndices(
        train=indices[:train_end],
        val=indices[train_end:val_end],
        test=indices[val_end:],
    )
