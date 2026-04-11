"""Label refinement from Eq. 12-16."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .types import Detection, ImageLayout, LabeledBox, iou


def _score_thresholds(detections: list[Detection], quantile: float) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for detection in detections:
        grouped[detection.label].append(detection.score)
    return {
        label: float(np.quantile(np.asarray(scores, dtype=float), quantile))
        for label, scores in grouped.items()
    }


def refine_labels(
    layout: ImageLayout,
    detections: list[Detection],
    tau_ref: float,
    alpha: float,
    beta: float,
    gamma: float,
) -> list[LabeledBox]:
    matched_real: dict[int, int] = {}
    matched_det: set[int] = set()
    for real_index, real_box in enumerate(layout.objects):
        best_det = None
        best_iou = 0.0
        for det_index, detection in enumerate(detections):
            if detection.label != real_box.label:
                continue
            current_iou = iou(real_box.bbox, detection.bbox)
            if current_iou < tau_ref or current_iou < best_iou:
                continue
            best_iou = current_iou
            best_det = det_index
        if best_det is not None:
            matched_real[real_index] = best_det
            matched_det.add(best_det)

    matched_detections = [detections[i] for i in sorted(matched_det)]
    unmatched_detections = [
        detections[i] for i in range(len(detections)) if i not in matched_det
    ]
    alpha_thresholds = _score_thresholds(matched_detections, alpha)
    gamma_thresholds = _score_thresholds(matched_detections, gamma)
    beta_thresholds = _score_thresholds(unmatched_detections or detections, beta)

    refined: list[LabeledBox] = []
    for real_index, real_box in enumerate(layout.objects):
        det_index = matched_real.get(real_index)
        if det_index is None:
            continue
        detection = detections[det_index]
        alpha_threshold = alpha_thresholds.get(detection.label, 1.0)
        gamma_threshold = gamma_thresholds.get(detection.label, 1.0)
        if detection.score < alpha_threshold:
            continue
        if detection.score >= gamma_threshold:
            refined.append(LabeledBox(bbox=detection.bbox, label=detection.label))
        else:
            refined.append(real_box)

    for det_index, detection in enumerate(detections):
        if det_index in matched_det:
            continue
        if detection.score >= beta_thresholds.get(detection.label, 1.0):
            refined.append(LabeledBox(bbox=detection.bbox, label=detection.label))
    return refined
