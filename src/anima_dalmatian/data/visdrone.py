"""VisDrone loader.

Parses the native VisDrone annotation format: one .txt per image with
comma-separated rows ``x1,y1,w,h,score,category,truncation,occlusion``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ..types import BoundingBox, ImageLayout, LabeledBox


VISDRONE_CATEGORIES = {
    0: "ignored",
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
    11: "others",
}


@dataclass
class VisDroneLoader:
    images_dir: Path
    annotations_dir: Path
    image_suffix: str = ".jpg"
    keep_ignored: bool = False

    def __iter__(self) -> Iterator[tuple[Path, ImageLayout]]:
        if not self.images_dir.exists():
            raise FileNotFoundError(f"VisDrone images missing: {self.images_dir}")
        if not self.annotations_dir.exists():
            raise FileNotFoundError(f"VisDrone annotations missing: {self.annotations_dir}")

        for ann_path in sorted(self.annotations_dir.glob("*.txt")):
            image_path = self.images_dir / (ann_path.stem + self.image_suffix)
            if not image_path.exists():
                continue
            try:
                width, height = _image_size(image_path)
            except OSError:
                continue
            objects = _parse_annotation(ann_path, keep_ignored=self.keep_ignored)
            layout = ImageLayout(
                image_id=image_path.stem,
                width=width,
                height=height,
                objects=tuple(objects),
            )
            yield image_path, layout


def _parse_annotation(path: Path, keep_ignored: bool) -> list[LabeledBox]:
    boxes: list[LabeledBox] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) < 6:
            continue
        try:
            x1 = float(parts[0])
            y1 = float(parts[1])
            w = float(parts[2])
            h = float(parts[3])
            category = int(parts[5])
        except ValueError:
            continue
        if category == 0 and not keep_ignored:
            continue
        label = VISDRONE_CATEGORIES.get(category, "unknown")
        boxes.append(LabeledBox(bbox=BoundingBox(x1, y1, x1 + w, y1 + h), label=label))
    return boxes


def _image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to read VisDrone image sizes") from exc
    with Image.open(path) as img:
        return int(img.width), int(img.height)
