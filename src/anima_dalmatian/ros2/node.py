"""DalmatianNode — ROS2 adapter for the synthetic generation plan service.

Imports rclpy lazily so the scaffold can be imported on machines without
ROS2 installed (Mac, GPU server without /opt/ros). The node publishes
planned focal regions + prototypes and subscribes to an RGB camera topic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config import load_config
from ..pipeline import UAVGenBootstrapPipeline


@dataclass
class NodeTopics:
    publish_plan: str = "/dalmatian/synthetic_frame"
    publish_prototypes: str = "/dalmatian/prototypes"
    subscribe_image: str = "/camera/image_raw"


class DalmatianNode:
    """Thin wrapper so anima-ros2-bridge can spin the pipeline via rclpy."""

    def __init__(
        self,
        config_path: str = "configs/default.toml",
        topics: NodeTopics | None = None,
    ) -> None:
        self.config = load_config(config_path)
        self.pipeline = UAVGenBootstrapPipeline(self.config)
        self.topics = topics or NodeTopics()
        self._rclpy_node: Any | None = None

    def bind(self, rclpy_node: Any) -> None:
        """Called by anima-ros2-bridge after rclpy.init(). Keeps a handle for later."""
        self._rclpy_node = rclpy_node

    def plan_from_image(
        self,
        image_id: str,
        width: int,
        height: int,
        objects: list[dict[str, Any]],
        detections: list[dict[str, Any]],
        embeddings: dict[int, tuple[float, ...]],
    ) -> dict[str, Any]:
        from ..types import BoundingBox, Detection, LabeledBox, as_layout

        layout = as_layout(
            image_id=image_id,
            width=width,
            height=height,
            objects=[
                LabeledBox(bbox=BoundingBox(*o["bbox"]), label=o["label"]) for o in objects
            ],
        )
        det_list = [
            Detection(bbox=BoundingBox(*d["bbox"]), label=d["label"], score=float(d["score"]))
            for d in detections
        ]
        summary = self.pipeline.summarize(layout, det_list, embeddings)
        return UAVGenBootstrapPipeline.to_dict(summary)

    def spin_once(self) -> None:
        if self._rclpy_node is None:
            raise RuntimeError("DalmatianNode.bind(rclpy_node) must be called first")
        # Bridge will drive callbacks; nothing to do here in scaffold mode.
        return
