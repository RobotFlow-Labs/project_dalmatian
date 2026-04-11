"""Visual prototype selection from Sec. 3.2."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .types import Detection, ImageLayout, PrototypeCandidate, iou


@dataclass(frozen=True)
class PrototypeSelectionResult:
    candidates_by_label: dict[str, list[PrototypeCandidate]]
    prototypes_by_label: dict[str, list[PrototypeCandidate]]


def _quantile_threshold(scores: list[float], alpha: float) -> float:
    if not scores:
        return 1.0
    return float(np.quantile(np.asarray(scores, dtype=float), alpha))


def select_visual_candidates(
    layout: ImageLayout,
    detections: list[Detection],
    embeddings: dict[int, tuple[float, ...]],
    tau_det: float,
    alpha: float,
) -> PrototypeSelectionResult:
    matched_scores: dict[str, list[float]] = defaultdict(list)
    matched_pairs: list[tuple[int, Detection]] = []
    for index, real_box in enumerate(layout.objects):
        for detection in detections:
            if detection.label != real_box.label:
                continue
            if iou(real_box.bbox, detection.bbox) < tau_det:
                continue
            matched_scores[detection.label].append(detection.score)
            matched_pairs.append((index, detection))

    thresholds = {
        label: _quantile_threshold(scores, alpha)
        for label, scores in matched_scores.items()
    }

    candidates_by_label: dict[str, list[PrototypeCandidate]] = defaultdict(list)
    for index, detection in matched_pairs:
        if detection.score < thresholds.get(detection.label, 1.0):
            continue
        embedding = embeddings.get(index)
        if embedding is None:
            continue
        real_box = layout.objects[index]
        candidates_by_label[real_box.label].append(
            PrototypeCandidate(
                bbox=real_box.bbox,
                label=real_box.label,
                score=detection.score,
                embedding=embedding,
            )
        )

    prototypes_by_label: dict[str, list[PrototypeCandidate]] = {}
    for label, items in candidates_by_label.items():
        vectors = np.asarray([item.embedding for item in items], dtype=float)
        centroid = vectors.mean(axis=0)
        distances = ((vectors - centroid) ** 2).sum(axis=1)
        cutoff = float(np.quantile(distances, 0.6)) if len(distances) > 1 else float(distances[0])
        prototypes_by_label[label] = [
            item for item, distance in zip(items, distances) if float(distance) <= cutoff
        ]

    return PrototypeSelectionResult(
        candidates_by_label=dict(candidates_by_label),
        prototypes_by_label=prototypes_by_label,
    )


def build_global_prompt(layout: ImageLayout) -> str:
    labels = ", ".join(layout.labels())
    return f"An aerial image with {labels}."


def build_instance_prompts(layout: ImageLayout) -> list[str]:
    return [f"An aerial image of {item.label}." for item in layout.objects]
