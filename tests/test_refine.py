from anima_dalmatian.refine import refine_labels
from anima_dalmatian.types import BoundingBox, Detection, LabeledBox, as_layout


def test_label_refinement_replaces_good_matches_and_adds_false_generations():
    layout = as_layout(
        "refine",
        640,
        480,
        [LabeledBox(BoundingBox(10, 10, 30, 30), "car")],
    )
    detections = [
        Detection(BoundingBox(11, 11, 31, 31), "car", 0.95),
        Detection(BoundingBox(100, 100, 130, 130), "truck", 0.99),
    ]
    refined = refine_labels(layout, detections, tau_ref=0.5, alpha=0.5, beta=0.5, gamma=0.5)
    assert len(refined) == 2
    assert refined[0].bbox.x1 == 11
