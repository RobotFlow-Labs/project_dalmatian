"""UAV layout dataset abstraction for the paper-faithful trainer.

The trainer does NOT read images directly during the first scaffold. It
consumes pre-computed layouts (prototype embeddings + boxes + captions) that
come from the synthetic pipeline. Raw image decoding lives in the ingestion
stage so the trainer can resume training without touching the filesystem
layout.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class UAVGenSample:
    image_path: Path
    prototype_embeddings: np.ndarray   # (P, D)
    prototype_boxes: np.ndarray        # (P, 4) normalized xywh
    global_prompt: str
    instance_prompts: list[str]

    def as_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "prototype_embeddings": torch.from_numpy(self.prototype_embeddings).float(),
            "prototype_boxes": torch.from_numpy(self.prototype_boxes).float(),
        }


class UAVLayoutDataset(Dataset):
    """Dataset of pre-computed layouts in JSONL shards.

    Each JSONL line must contain:
      - image_path
      - prototype_embeddings (list of lists)
      - prototype_boxes      (list of [cx, cy, w, h] in [0, 1])
      - global_prompt
      - instance_prompts     (list[str])
    """

    def __init__(self, shard_paths: Iterable[str | Path]) -> None:
        self.records: list[dict] = []
        for shard in shard_paths:
            shard_path = Path(shard)
            if not shard_path.exists():
                raise FileNotFoundError(f"Shard missing: {shard_path}")
            with shard_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    self.records.append(json.loads(line))
        if not self.records:
            raise ValueError("UAVLayoutDataset is empty — check shard_paths")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> UAVGenSample:
        record = self.records[index]
        return UAVGenSample(
            image_path=Path(record["image_path"]),
            prototype_embeddings=np.asarray(record["prototype_embeddings"], dtype=np.float32),
            prototype_boxes=np.asarray(record["prototype_boxes"], dtype=np.float32),
            global_prompt=record["global_prompt"],
            instance_prompts=list(record.get("instance_prompts", [])),
        )

    @staticmethod
    def collate(batch: list[UAVGenSample]) -> dict[str, torch.Tensor | list]:
        max_p = max(sample.prototype_embeddings.shape[0] for sample in batch)
        embed_dim = batch[0].prototype_embeddings.shape[1]
        emb = torch.zeros(len(batch), max_p, embed_dim)
        boxes = torch.zeros(len(batch), max_p, 4)
        mask = torch.zeros(len(batch), max_p, dtype=torch.bool)
        for i, sample in enumerate(batch):
            p = sample.prototype_embeddings.shape[0]
            emb[i, :p] = torch.from_numpy(sample.prototype_embeddings)
            boxes[i, :p] = torch.from_numpy(sample.prototype_boxes)
            mask[i, :p] = True
        return {
            "prototype_embeddings": emb,
            "prototype_boxes": boxes,
            "prototype_mask": mask,
            "global_prompts": [sample.global_prompt for sample in batch],
            "instance_prompts": [sample.instance_prompts for sample in batch],
            "image_paths": [str(sample.image_path) for sample in batch],
        }
