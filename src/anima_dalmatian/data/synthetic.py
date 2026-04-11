"""Synthetic sample writer.

The synthetic pipeline generates focal-region crops for the diffusion trainer
and for downstream YOLO26 adaptation. This module serializes those crops as
JSONL shards consumed by ``UAVLayoutDataset``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ..types import ImageLayout


@dataclass
class SyntheticSampleRecord:
    image_path: str
    prototype_embeddings: Sequence[Sequence[float]]
    prototype_boxes: Sequence[Sequence[float]]
    global_prompt: str
    instance_prompts: Sequence[str]

    def to_jsonl(self) -> str:
        payload = {
            "image_path": self.image_path,
            "prototype_embeddings": [list(v) for v in self.prototype_embeddings],
            "prototype_boxes": [list(v) for v in self.prototype_boxes],
            "global_prompt": self.global_prompt,
            "instance_prompts": list(self.instance_prompts),
        }
        return json.dumps(payload, ensure_ascii=False)


def normalize_boxes(layout: ImageLayout) -> list[list[float]]:
    width = max(1, layout.width)
    height = max(1, layout.height)
    out: list[list[float]] = []
    for item in layout.objects:
        cx = (item.bbox.x1 + item.bbox.x2) / 2.0 / width
        cy = (item.bbox.y1 + item.bbox.y2) / 2.0 / height
        w = (item.bbox.x2 - item.bbox.x1) / width
        h = (item.bbox.y2 - item.bbox.y1) / height
        out.append([cx, cy, w, h])
    return out


def write_layout_shard(path: str | Path, records: Iterable[SyntheticSampleRecord]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        count = 0
        for record in records:
            handle.write(record.to_jsonl())
            handle.write("\n")
            count += 1
    if count == 0:
        raise ValueError(f"No records written to {target}")
    return target
