"""1.8M Mega UAV internal dataset loader.

Format: YOLO-style ``labels/{stem}.txt`` with one row per object
``class_id cx cy w h`` in normalized coordinates; images under ``images/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ..types import BoundingBox, ImageLayout, LabeledBox


@dataclass
class MegaUAVLoader:
    root: Path
    class_names: list[str]
    image_suffix: str = ".jpg"

    def __iter__(self) -> Iterator[tuple[Path, ImageLayout]]:
        images_dir = self.root / "images"
        labels_dir = self.root / "labels"
        if not images_dir.exists() or not labels_dir.exists():
            raise FileNotFoundError(f"MegaUAV layout missing images/ and labels/ under {self.root}")

        for label_path in sorted(labels_dir.glob("*.txt")):
            image_path = images_dir / (label_path.stem + self.image_suffix)
            if not image_path.exists():
                continue
            try:
                width, height = _image_size(image_path)
            except OSError:
                continue
            objects = _parse_yolo_labels(label_path, width, height, self.class_names)
            yield image_path, ImageLayout(
                image_id=image_path.stem,
                width=width,
                height=height,
                objects=tuple(objects),
            )


def _parse_yolo_labels(
    path: Path,
    width: int,
    height: int,
    class_names: list[str],
) -> list[LabeledBox]:
    boxes: list[LabeledBox] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(parts[0])
            cx = float(parts[1]) * width
            cy = float(parts[2]) * height
            w = float(parts[3]) * width
            h = float(parts[4]) * height
        except ValueError:
            continue
        if cls < 0 or cls >= len(class_names):
            continue
        label = class_names[cls]
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        boxes.append(LabeledBox(bbox=BoundingBox(x1, y1, x1 + w, y1 + h), label=label))
    return boxes


def _image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to read MegaUAV image sizes") from exc
    with Image.open(path) as img:
        return int(img.width), int(img.height)
