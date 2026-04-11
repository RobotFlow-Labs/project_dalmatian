"""FastAPI service for DALMATIAN synthetic generation.

Endpoints:
  GET  /health   — liveness probe
  GET  /info     — module identity + verification status
  POST /generate — request a synthetic sample plan (deterministic, no weights)

Real diffusion serving is not yet wired — the endpoint returns the paper-
faithful plan (prototypes + prompts + focal regions) so downstream agents can
test orchestration without needing the FLUX backbone on disk.
"""

from __future__ import annotations

import os
from typing import Any

from .config import DalmatianConfig, load_config
from .pipeline import UAVGenBootstrapPipeline
from .types import BoundingBox, Detection, ImageLayout, LabeledBox, as_layout


def _load_app_config() -> DalmatianConfig:
    return load_config(os.environ.get("DALMATIAN_CONFIG", "configs/default.toml"))


def _layout_from_request(payload: dict[str, Any]) -> tuple[ImageLayout, list[Detection], dict]:
    objects = [
        LabeledBox(
            bbox=BoundingBox(*item["bbox"]),
            label=item["label"],
        )
        for item in payload.get("objects", [])
    ]
    layout = as_layout(
        image_id=payload.get("image_id", "request"),
        width=int(payload.get("width", 1280)),
        height=int(payload.get("height", 720)),
        objects=objects,
    )
    detections = [
        Detection(
            bbox=BoundingBox(*det["bbox"]),
            label=det["label"],
            score=float(det.get("score", 1.0)),
        )
        for det in payload.get("detections", [])
    ]
    embeddings = {
        int(k): tuple(v) for k, v in payload.get("embeddings", {}).items()
    }
    return layout, detections, embeddings


def create_app():
    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as exc:
        raise RuntimeError(
            "fastapi is required for serving. Install with `pip install .[serve]`."
        ) from exc

    app = FastAPI(title="DALMATIAN", version="0.1.0")
    config = _load_app_config()
    pipeline = UAVGenBootstrapPipeline(config)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "module": config.project.codename}

    @app.get("/info")
    def info() -> dict[str, Any]:
        return {
            "module": config.project.codename,
            "wave": config.project.wave,
            "paper": {
                "title": config.paper.title,
                "short_name": config.paper.short_name,
                "arxiv": config.paper.arxiv_id,
            },
            "verification": config.verification.status,
            "public_code_available": config.verification.public_code_available,
            "training_blocked_reason": "NIGHTHAWK mega dataset occupies GPUs 2-7",
        }

    @app.post("/generate")
    def generate(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            layout, detections, embeddings = _layout_from_request(payload)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"invalid payload: {exc}") from exc

        summary = pipeline.summarize(layout, detections, embeddings)
        return {
            "image_id": layout.image_id,
            "plan": UAVGenBootstrapPipeline.to_dict(summary),
            "note": "diffusion decoder not wired; returning paper-faithful plan only",
        }

    return app


app = None
if os.environ.get("DALMATIAN_AUTOBOOT", "0") == "1":
    app = create_app()
