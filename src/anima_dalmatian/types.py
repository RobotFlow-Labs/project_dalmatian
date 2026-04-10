"""Common geometry and annotation types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def clip(self, width: int, height: int) -> "BoundingBox":
        return BoundingBox(
            max(0.0, min(self.x1, width)),
            max(0.0, min(self.y1, height)),
            max(0.0, min(self.x2, width)),
            max(0.0, min(self.y2, height)),
        )

    def contains(self, other: "BoundingBox") -> bool:
        return (
            self.x1 <= other.x1
            and self.y1 <= other.y1
            and self.x2 >= other.x2
            and self.y2 >= other.y2
        )


def iou(lhs: BoundingBox, rhs: BoundingBox) -> float:
    ix1 = max(lhs.x1, rhs.x1)
    iy1 = max(lhs.y1, rhs.y1)
    ix2 = min(lhs.x2, rhs.x2)
    iy2 = min(lhs.y2, rhs.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = lhs.area + rhs.area - inter
    if union <= 0.0:
        return 0.0
    return inter / union


@dataclass(frozen=True)
class LabeledBox:
    bbox: BoundingBox
    label: str


@dataclass(frozen=True)
class Detection:
    bbox: BoundingBox
    label: str
    score: float


@dataclass(frozen=True)
class PrototypeCandidate:
    bbox: BoundingBox
    label: str
    score: float
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class ImageLayout:
    image_id: str
    width: int
    height: int
    objects: tuple[LabeledBox, ...]

    def labels(self) -> list[str]:
        return [item.label for item in self.objects]


@dataclass(frozen=True)
class FocalRegion:
    bbox: BoundingBox
    object_indices: tuple[int, ...]


def as_layout(
    image_id: str,
    width: int,
    height: int,
    objects: Iterable[LabeledBox],
) -> ImageLayout:
    return ImageLayout(image_id=image_id, width=width, height=height, objects=tuple(objects))
