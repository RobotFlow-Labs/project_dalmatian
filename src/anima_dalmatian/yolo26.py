"""YOLO26 adaptation helpers."""

from __future__ import annotations

from pathlib import Path

import yaml

from .config import DalmatianConfig


def build_yolo26_manifest(
    config: DalmatianConfig,
    train_path: str,
    val_path: str,
    test_path: str,
    class_names: list[str],
) -> dict[str, object]:
    return {
        "path": ".",
        "train": train_path,
        "val": val_path,
        "test": test_path,
        "names": {index: name for index, name in enumerate(class_names)},
        "adaptation": {
            "detector": config.detector_training.adaptation_detector,
            "base_weights": config.yolo26.model,
            "imgsz": config.yolo26.imgsz,
            "source_method": config.paper.short_name,
        },
    }


def write_yolo26_manifest(path: str | Path, manifest: dict[str, object]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return target
