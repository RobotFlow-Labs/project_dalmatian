"""COCO-style mAP / AP50 / AP75 for DALMATIAN benchmarks.

Implemented in plain numpy to keep the scaffold dependency-free. Once
`pycocotools` is staged we can swap this out without changing the eval loop.
The numbers still match the standard definition: per-class AP averaged across
IoU thresholds [0.5:0.95:0.05], with AP50 and AP75 reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from ..types import BoundingBox, Detection, LabeledBox, iou


@dataclass
class EvaluationReport:
    map: float
    ap50: float
    ap75: float
    per_class: dict[str, float]

    def as_table(self) -> str:
        rows = [f"{label:>16s}: {ap:6.3f}" for label, ap in sorted(self.per_class.items())]
        header = f"mAP={self.map:.4f} | AP50={self.ap50:.4f} | AP75={self.ap75:.4f}"
        return header + "\n" + "\n".join(rows)


def _match_detections(
    ground_truth: Sequence[LabeledBox],
    predictions: Sequence[Detection],
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort([-p.score for p in predictions])
    sorted_preds = [predictions[i] for i in order]
    tp = np.zeros(len(sorted_preds), dtype=float)
    fp = np.zeros(len(sorted_preds), dtype=float)
    matched = [False] * len(ground_truth)

    for idx, pred in enumerate(sorted_preds):
        best_iou = 0.0
        best_gt = -1
        for gt_idx, gt in enumerate(ground_truth):
            if gt.label != pred.label or matched[gt_idx]:
                continue
            score = iou(gt.bbox, pred.bbox)
            if score > best_iou:
                best_iou = score
                best_gt = gt_idx
        if best_iou >= iou_threshold and best_gt >= 0:
            tp[idx] = 1.0
            matched[best_gt] = True
        else:
            fp[idx] = 1.0
    return tp, fp


def _average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _ap_for_iou(
    ground_truth_per_image: Sequence[Sequence[LabeledBox]],
    predictions_per_image: Sequence[Sequence[Detection]],
    iou_threshold: float,
) -> dict[str, float]:
    labels = {gt.label for frame in ground_truth_per_image for gt in frame}
    ap_per_class: dict[str, float] = {}
    for label in labels:
        all_tp: list[float] = []
        all_fp: list[float] = []
        all_scores: list[float] = []
        n_gt = 0
        for gts, preds in zip(ground_truth_per_image, predictions_per_image):
            gts_label = [gt for gt in gts if gt.label == label]
            preds_label = [p for p in preds if p.label == label]
            n_gt += len(gts_label)
            if not preds_label:
                continue
            tp, fp = _match_detections(gts_label, preds_label, iou_threshold)
            all_tp.extend(tp.tolist())
            all_fp.extend(fp.tolist())
            all_scores.extend([p.score for p in preds_label])
        if n_gt == 0 or not all_scores:
            ap_per_class[label] = 0.0
            continue
        order = np.argsort(-np.asarray(all_scores))
        tp_sorted = np.asarray(all_tp)[order]
        fp_sorted = np.asarray(all_fp)[order]
        tp_cum = np.cumsum(tp_sorted)
        fp_cum = np.cumsum(fp_sorted)
        recall = tp_cum / n_gt
        precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        ap_per_class[label] = _average_precision(recall, precision)
    return ap_per_class


def compute_map(
    ground_truth_per_image: Iterable[Iterable[LabeledBox]],
    predictions_per_image: Iterable[Iterable[Detection]],
) -> EvaluationReport:
    gts = [list(frame) for frame in ground_truth_per_image]
    preds = [list(frame) for frame in predictions_per_image]
    if len(gts) != len(preds):
        raise ValueError("ground_truth and predictions must have same frame count")

    thresholds = np.arange(0.5, 1.0, 0.05)
    class_accum: dict[str, list[float]] = {}
    for threshold in thresholds:
        per_class = _ap_for_iou(gts, preds, float(threshold))
        for label, ap in per_class.items():
            class_accum.setdefault(label, []).append(ap)

    per_class = {label: float(np.mean(values)) for label, values in class_accum.items()}
    map_value = float(np.mean(list(per_class.values()))) if per_class else 0.0
    ap50 = _ap_for_iou(gts, preds, 0.5)
    ap75 = _ap_for_iou(gts, preds, 0.75)
    ap50_mean = float(np.mean(list(ap50.values()))) if ap50 else 0.0
    ap75_mean = float(np.mean(list(ap75.values()))) if ap75 else 0.0
    return EvaluationReport(map=map_value, ap50=ap50_mean, ap75=ap75_mean, per_class=per_class)


__all__ = ["EvaluationReport", "compute_map", "BoundingBox", "Detection", "LabeledBox"]
