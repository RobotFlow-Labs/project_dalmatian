"""UAVDT loader.

UAVDT ships as per-sequence folders with `img1/` and `gt/gt.txt`. Annotations
use the MOTChallenge format: ``frame,id,x,y,w,h,conf,class,visibility``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ..types import BoundingBox, ImageLayout, LabeledBox


UAVDT_CATEGORIES = {1: "car", 2: "truck", 3: "bus"}


@dataclass
class UAVDTLoader:
    sequences_dir: Path
    image_suffix: str = ".jpg"

    def __iter__(self) -> Iterator[tuple[Path, ImageLayout]]:
        if not self.sequences_dir.exists():
            raise FileNotFoundError(f"UAVDT sequences missing: {self.sequences_dir}")

        for seq in sorted(self.sequences_dir.iterdir()):
            if not seq.is_dir():
                continue
            gt_path = seq / "gt" / "gt.txt"
            images_dir = seq / "img1"
            if not gt_path.exists() or not images_dir.exists():
                continue
            frames = _group_by_frame(gt_path)
            for frame_id, boxes in frames.items():
                image_path = images_dir / f"img{frame_id:06d}{self.image_suffix}"
                if not image_path.exists():
                    continue
                try:
                    width, height = _image_size(image_path)
                except OSError:
                    continue
                yield image_path, ImageLayout(
                    image_id=f"{seq.name}_{frame_id:06d}",
                    width=width,
                    height=height,
                    objects=tuple(boxes),
                )


def _group_by_frame(gt_path: Path) -> dict[int, list[LabeledBox]]:
    frames: dict[int, list[LabeledBox]] = {}
    for line in gt_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) < 8:
            continue
        try:
            frame = int(parts[0])
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            category = int(parts[7])
        except ValueError:
            continue
        label = UAVDT_CATEGORIES.get(category, "unknown")
        frames.setdefault(frame, []).append(
            LabeledBox(bbox=BoundingBox(x, y, x + w, y + h), label=label)
        )
    return frames


def _image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to read UAVDT image sizes") from exc
    with Image.open(path) as img:
        return int(img.width), int(img.height)
