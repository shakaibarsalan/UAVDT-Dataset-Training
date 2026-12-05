import json
from pathlib import Path

import pytest

from uavdt_det.data import (CLASS_TO_IDX, list_annotated, parse_annotation, sample_evenly, sequence_of,
                            split_by_sequence)


def write_ann(path: Path, objects):
    path.write_text(json.dumps({"objects": objects}), encoding="utf-8")


def rect(cls, a, b):
    return {"classTitle": cls, "geometryType": "rectangle", "points": {"exterior": [a, b]}}


def test_parse_fixes_corner_order_and_drops_empty_boxes(tmp_path):
    f = tmp_path / "a.json"
    write_ann(f, [rect("car", [30, 40], [10, 20]), rect("bus", [5, 5], [5, 9]), rect("truck", [0, 0], [4, 4])])
    boxes, labels, names = parse_annotation(str(f))
    assert boxes == [[10.0, 20.0, 30.0, 40.0], [0.0, 0.0, 4.0, 4.0]]
    assert labels == [CLASS_TO_IDX["car"], CLASS_TO_IDX["truck"]] and names == ["car", "truck"]


def test_unknown_class_dropped_unless_mapped(tmp_path):
    f = tmp_path / "a.json"
    write_ann(f, [rect("vehicle", [0, 0], [9, 9]), rect("car", [0, 0], [5, 5])])
    assert parse_annotation(str(f))[1] == [CLASS_TO_IDX["car"]]
    agnostic = {"car": 1, "vehicle": 1}
    assert parse_annotation(str(f), agnostic)[1] == [1, 1]


def test_sequence_of():
    assert sequence_of("M0603_img000325.jpg") == "M0603"
    assert sequence_of("/x/y/M1401_img000001.jpg") == "M1401"


def test_split_by_sequence_never_shares_a_video():
    files = ["M%04d_img%06d.jpg" % (s, i) for s in range(10) for i in range(5)]
    train, val = split_by_sequence(files, 0.2, seed=3)
    assert {sequence_of(f) for f in train}.isdisjoint({sequence_of(f) for f in val})
    assert len({sequence_of(f) for f in val}) == 2 and len(train) + len(val) == len(files)
    assert split_by_sequence(files, 0.2, seed=3) == (train, val)


def test_sample_evenly_spreads_over_sequences():
    files = ["M0001_img%06d.jpg" % i for i in range(100)] + ["M0002_img%06d.jpg" % i for i in range(5)]
    picked = sample_evenly(files, 10, seed=1)
    assert len(picked) == 10 and sum(f.startswith("M0002") for f in picked) == 5


def test_list_annotated_needs_both_files(tmp_path):
    (tmp_path / "train" / "img").mkdir(parents=True)
    (tmp_path / "train" / "ann").mkdir(parents=True)
    for name in ("M0001_img000001.jpg", "M0001_img000002.jpg"):
        (tmp_path / "train" / "img" / name).write_bytes(b"")
    write_ann(tmp_path / "train" / "ann" / "M0001_img000001.jpg.json", [])
    assert list_annotated(str(tmp_path), "train") == ["M0001_img000001.jpg"]


torch = pytest.importorskip("torch")
pytest.importorskip("torchmetrics")


def test_perfect_predictions_score_one():
    from uavdt_det.metrics import map_from_lists

    t = [{"boxes": torch.tensor([[10.0, 10, 50, 50], [60, 60, 90, 90]]), "labels": torch.tensor([2, 1])}]
    p = [{"boxes": t[0]["boxes"].clone(), "scores": torch.tensor([0.9, 0.8]), "labels": t[0]["labels"].clone()}]
    r = map_from_lists(p, t, ["bus", "car", "truck"])
    assert r["map"] == pytest.approx(1.0) and r["map_50"] == pytest.approx(1.0)
    assert r["map_per_class"]["car"] == pytest.approx(1.0)


def test_wrong_boxes_score_zero():
    from uavdt_det.metrics import map_from_lists

    t = [{"boxes": torch.tensor([[10.0, 10, 50, 50]]), "labels": torch.tensor([2])}]
    p = [{"boxes": torch.tensor([[200.0, 200, 240, 240]]), "scores": torch.tensor([0.9]), "labels": torch.tensor([2])}]
    assert map_from_lists(p, t)["map"] == pytest.approx(0.0)
