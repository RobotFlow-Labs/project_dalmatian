"""Bootstrap pipeline for paper-faithful preprocessing pieces."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .config import DalmatianConfig
from .focal import crop_layout_to_region, select_focal_regions
from .prototype import PrototypeSelectionResult, build_global_prompt, build_instance_prompts, select_visual_candidates
from .refine import refine_labels
from .types import Detection, ImageLayout


@dataclass(frozen=True)
class PipelineSummary:
    global_prompt: str
    instance_prompts: list[str]
    focal_region_count: int
    refined_label_count: int
    prototype_count_by_label: dict[str, int]


class UAVGenBootstrapPipeline:
    """Implements the deterministic pieces we can build before the public code release."""

    def __init__(self, config: DalmatianConfig):
        self.config = config

    def select_prototypes(
        self,
        layout: ImageLayout,
        detections: list[Detection],
        embeddings: dict[int, tuple[float, ...]],
    ) -> PrototypeSelectionResult:
        return select_visual_candidates(
            layout=layout,
            detections=detections,
            embeddings=embeddings,
            tau_det=self.config.prototype_selection.tau_det,
            alpha=self.config.prototype_selection.alpha,
        )

    def summarize(
        self,
        layout: ImageLayout,
        detections: list[Detection],
        embeddings: dict[int, tuple[float, ...]],
    ) -> PipelineSummary:
        prototype_result = self.select_prototypes(layout, detections, embeddings)
        focal_regions = select_focal_regions(
            layout,
            cluster_count=min(self.config.focal_region.cluster_count, max(1, len(layout.objects))),
            region_size=self.config.focal_region.default_resolution,
        )
        refined_labels = refine_labels(
            layout=layout,
            detections=detections,
            tau_ref=self.config.label_refinement.tau_ref,
            alpha=self.config.label_refinement.alpha,
            beta=self.config.label_refinement.beta,
            gamma=self.config.label_refinement.gamma,
        )
        return PipelineSummary(
            global_prompt=build_global_prompt(layout),
            instance_prompts=build_instance_prompts(layout),
            focal_region_count=len(focal_regions),
            refined_label_count=len(refined_labels),
            prototype_count_by_label={
                label: len(items) for label, items in prototype_result.prototypes_by_label.items()
            },
        )

    def crop_focal_layouts(self, layout: ImageLayout) -> list[ImageLayout]:
        focal_regions = select_focal_regions(
            layout,
            cluster_count=min(self.config.focal_region.cluster_count, max(1, len(layout.objects))),
            region_size=self.config.focal_region.default_resolution,
        )
        return [crop_layout_to_region(layout, region) for region in focal_regions]

    @staticmethod
    def to_dict(summary: PipelineSummary) -> dict[str, object]:
        return asdict(summary)
