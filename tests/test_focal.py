from anima_dalmatian.focal import crop_layout_to_region, select_focal_regions
from anima_dalmatian.types import BoundingBox, LabeledBox, as_layout


def test_focal_region_selects_dense_cluster():
    layout = as_layout(
        "dense",
        512,
        512,
        [
            LabeledBox(BoundingBox(40, 40, 60, 60), "car"),
            LabeledBox(BoundingBox(70, 50, 90, 70), "car"),
            LabeledBox(BoundingBox(400, 400, 420, 420), "bus"),
        ],
    )
    regions = select_focal_regions(layout, cluster_count=2, region_size=128)
    assert len(regions) == 2
    cropped = crop_layout_to_region(layout, regions[0])
    assert cropped.width <= 128
    assert len(cropped.objects) >= 1
