from pathlib import Path

from anima_dalmatian.data import SyntheticSampleRecord, make_splits, write_layout_shard
from anima_dalmatian.data.synthetic import normalize_boxes
from anima_dalmatian.data.visdrone import _parse_annotation
from anima_dalmatian.types import BoundingBox, LabeledBox, as_layout


def test_make_splits_are_disjoint_and_complete():
    splits = make_splits(total=100, seed=7)
    joined = splits.train + splits.val + splits.test
    assert sorted(joined) == list(range(100))
    assert len(splits.train) == 80
    assert len(splits.val) == 10
    assert len(splits.test) == 10


def test_splits_save_load_roundtrip(tmp_path: Path):
    splits = make_splits(total=30, seed=1)
    target = splits.save(tmp_path / "split.json")
    from anima_dalmatian.data import SplitIndices

    loaded = SplitIndices.load(target)
    assert loaded.train == splits.train
    assert loaded.val == splits.val
    assert loaded.test == splits.test


def test_visdrone_parser_skips_ignored(tmp_path: Path):
    ann = tmp_path / "demo.txt"
    ann.write_text("100,200,50,80,1,0,0,0\n150,220,40,60,1,4,0,0\n", encoding="utf-8")
    boxes = _parse_annotation(ann, keep_ignored=False)
    assert len(boxes) == 1
    assert boxes[0].label == "car"


def test_synthetic_shard_write(tmp_path: Path):
    layout = as_layout(
        "demo",
        1280,
        720,
        [LabeledBox(BoundingBox(100, 100, 200, 200), "car")],
    )
    record = SyntheticSampleRecord(
        image_path="/tmp/demo.jpg",
        prototype_embeddings=[[0.1, 0.2, 0.3]],
        prototype_boxes=normalize_boxes(layout),
        global_prompt="An aerial image with car.",
        instance_prompts=["An aerial image of car."],
    )
    out = write_layout_shard(tmp_path / "shard.jsonl", [record])
    text = out.read_text()
    assert "prototype_boxes" in text
    assert "car" in text
