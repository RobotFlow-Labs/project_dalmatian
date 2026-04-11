"""Command-line entrypoints for DALMATIAN."""

from __future__ import annotations

import argparse
import json

from .config import load_config
from .device import resolve_backend
from .pipeline import UAVGenBootstrapPipeline
from .types import BoundingBox, Detection, LabeledBox, as_layout
from .yolo26 import build_yolo26_manifest, write_yolo26_manifest


def _demo_layout():
    layout = as_layout(
        image_id="demo",
        width=1280,
        height=720,
        objects=[
            LabeledBox(BoundingBox(120, 160, 170, 210), "car"),
            LabeledBox(BoundingBox(220, 170, 260, 215), "car"),
            LabeledBox(BoundingBox(820, 220, 860, 290), "bus"),
        ],
    )
    detections = [
        Detection(BoundingBox(121, 161, 171, 211), "car", 0.94),
        Detection(BoundingBox(221, 172, 261, 216), "car", 0.88),
        Detection(BoundingBox(818, 219, 862, 291), "bus", 0.91),
        Detection(BoundingBox(920, 260, 960, 305), "truck", 0.84),
    ]
    embeddings = {
        0: (0.10, 0.15, 0.20),
        1: (0.12, 0.17, 0.18),
        2: (0.80, 0.70, 0.65),
    }
    return layout, detections, embeddings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="anima-dalmatian")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--backend", default="auto", choices=("auto", "mlx", "cuda", "cpu"))

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status")
    subparsers.add_parser("plan-sample")

    export = subparsers.add_parser("export-yolo26")
    export.add_argument("--output", default="artifacts/yolo26-dataset.yaml")
    export.add_argument("--train", default="datasets/train/images")
    export.add_argument("--val", default="datasets/val/images")
    export.add_argument("--test", default="datasets/test/images")
    export.add_argument("--names", nargs="+", default=["car", "bus", "truck", "person"])

    split = subparsers.add_parser("make-splits")
    split.add_argument("--total", type=int, required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--train-ratio", type=float, default=0.9)
    split.add_argument("--val-ratio", type=float, default=0.05)
    split.add_argument("--output", default="artifacts/splits.json")

    shard = subparsers.add_parser("write-shard")
    shard.add_argument("--output", required=True)
    shard.add_argument("--image-root", required=True)
    shard.add_argument("--prompt", default="An aerial image.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    config = load_config(args.config)
    backend = resolve_backend(args.backend)

    if args.command == "status":
        payload = {
            "project": config.project.codename,
            "paper": config.paper.title,
            "verification": config.verification.status,
            "backend": backend.resolved,
            "backend_reason": backend.reason,
            "public_code_available": config.verification.public_code_available,
            "yolo26_model": config.yolo26.model,
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "plan-sample":
        layout, detections, embeddings = _demo_layout()
        summary = UAVGenBootstrapPipeline(config).summarize(layout, detections, embeddings)
        print(json.dumps(UAVGenBootstrapPipeline.to_dict(summary), indent=2))
        return 0

    if args.command == "export-yolo26":
        manifest = build_yolo26_manifest(
            config=config,
            train_path=args.train,
            val_path=args.val,
            test_path=args.test,
            class_names=args.names,
        )
        target = write_yolo26_manifest(args.output, manifest)
        print(target.as_posix())
        return 0

    if args.command == "make-splits":
        from .data import make_splits

        split_indices = make_splits(
            total=args.total,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
        )
        target = split_indices.save(args.output)
        print(target.as_posix())
        return 0

    if args.command == "write-shard":
        from .data import SyntheticSampleRecord, write_layout_shard
        from .data.synthetic import normalize_boxes

        layout, _, embeddings = _demo_layout()
        proto_boxes = normalize_boxes(layout)
        proto_emb = [list(embeddings.get(i, (0.0, 0.0, 0.0))) for i in range(len(layout.objects))]
        record = SyntheticSampleRecord(
            image_path=f"{args.image_root}/{layout.image_id}.jpg",
            prototype_embeddings=proto_emb,
            prototype_boxes=proto_boxes,
            global_prompt=args.prompt,
            instance_prompts=[f"An aerial image of {item.label}." for item in layout.objects],
        )
        target = write_layout_shard(args.output, [record])
        print(target.as_posix())
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2
