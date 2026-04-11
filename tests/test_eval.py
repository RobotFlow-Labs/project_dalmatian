from anima_dalmatian.eval import compute_map
from anima_dalmatian.types import BoundingBox, Detection, LabeledBox


def test_perfect_predictions_yield_perfect_map():
    gts = [[
        LabeledBox(BoundingBox(10, 10, 20, 20), "car"),
        LabeledBox(BoundingBox(30, 30, 40, 40), "bus"),
    ]]
    preds = [[
        Detection(BoundingBox(10, 10, 20, 20), "car", 0.99),
        Detection(BoundingBox(30, 30, 40, 40), "bus", 0.97),
    ]]
    report = compute_map(gts, preds)
    assert report.map == 1.0
    assert report.ap50 == 1.0
    assert report.ap75 == 1.0


def test_low_iou_predictions_miss_at_ap75():
    gts = [[LabeledBox(BoundingBox(0, 0, 100, 100), "car")]]
    preds = [[Detection(BoundingBox(0, 0, 74, 74), "car", 0.99)]]
    report = compute_map(gts, preds)
    assert report.ap50 > 0.0
    assert report.ap75 == 0.0
