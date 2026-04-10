"""Focal region generation from Sec. 3.3."""

from __future__ import annotations

import numpy as np

from .types import BoundingBox, FocalRegion, ImageLayout, LabeledBox


def _kmeans(points: np.ndarray, k: int, iterations: int = 16) -> np.ndarray:
    if len(points) == 0:
        return np.empty((0, 2), dtype=float)
    if len(points) <= k:
        return points.copy()

    centers = points[:k].astype(float).copy()
    for _ in range(iterations):
        distances = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        assignment = distances.argmin(axis=1)
        next_centers = centers.copy()
        for idx in range(k):
            members = points[assignment == idx]
            if len(members) > 0:
                next_centers[idx] = members.mean(axis=0)
        if np.allclose(next_centers, centers):
            break
        centers = next_centers
    return centers


def _candidate_windows(center: tuple[float, float], size: int, width: int, height: int) -> list[BoundingBox]:
    cx, cy = center
    half = size / 2.0
    offsets = (0.0, -size / 4.0, size / 4.0)
    windows: list[BoundingBox] = []
    for dx in offsets:
        for dy in offsets:
            box = BoundingBox(cx - half + dx, cy - half + dy, cx + half + dx, cy + half + dy)
            windows.append(box.clip(width, height))
    return windows


def select_focal_regions(layout: ImageLayout, cluster_count: int, region_size: int) -> list[FocalRegion]:
    centers = np.asarray([item.bbox.center for item in layout.objects], dtype=float)
    clustered = _kmeans(centers, cluster_count)
    regions: list[FocalRegion] = []

    for center in clustered:
        candidates = _candidate_windows((float(center[0]), float(center[1])), region_size, layout.width, layout.height)
        best_window = None
        best_indices: tuple[int, ...] = ()
        for window in candidates:
            indices = tuple(idx for idx, item in enumerate(layout.objects) if window.contains(item.bbox))
            if best_window is None or len(indices) > len(best_indices):
                best_window = window
                best_indices = indices
        if best_window is not None:
            regions.append(FocalRegion(bbox=best_window, object_indices=best_indices))
    return regions


def crop_layout_to_region(layout: ImageLayout, region: FocalRegion) -> ImageLayout:
    cropped: list[LabeledBox] = []
    for index in region.object_indices:
        item = layout.objects[index]
        cropped.append(
            LabeledBox(
                bbox=BoundingBox(
                    item.bbox.x1 - region.bbox.x1,
                    item.bbox.y1 - region.bbox.y1,
                    item.bbox.x2 - region.bbox.x1,
                    item.bbox.y2 - region.bbox.y1,
                ),
                label=item.label,
            )
        )
    return ImageLayout(
        image_id=f"{layout.image_id}:focal",
        width=int(region.bbox.width),
        height=int(region.bbox.height),
        objects=tuple(cropped),
    )
