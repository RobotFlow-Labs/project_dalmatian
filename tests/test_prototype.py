from anima_dalmatian.prototype import build_global_prompt, select_visual_candidates
from anima_dalmatian.types import BoundingBox, Detection, LabeledBox, as_layout


def test_visual_candidate_selection_filters_by_iou_and_score():
    layout = as_layout(
        "demo",
        640,
        480,
        [LabeledBox(BoundingBox(10, 10, 30, 30), "car")],
    )
    detections = [
        Detection(BoundingBox(10, 10, 30, 30), "car", 0.9),
        Detection(BoundingBox(120, 120, 160, 160), "car", 0.95),
    ]
    embeddings = {0: (0.2, 0.2, 0.2)}

    result = select_visual_candidates(layout, detections, embeddings, tau_det=0.5, alpha=0.5)

    assert build_global_prompt(layout) == "An aerial image with car."
    assert len(result.candidates_by_label["car"]) == 1
    assert len(result.prototypes_by_label["car"]) == 1
