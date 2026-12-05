"""End to end on a fake UAVDT folder: two tiny videos, CPU, random weights, one epoch."""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("torchmetrics")
Image = pytest.importorskip("PIL.Image")


def make_split(root, split, seqs, frames=3, cls="car"):
    (root / split / "img").mkdir(parents=True)
    (root / split / "ann").mkdir(parents=True)
    for s in seqs:
        for i in range(frames):
            name = "%s_img%06d.jpg" % (s, i)
            Image.new("RGB", (96, 64), (40 * i, 80, 120)).save(root / split / "img" / name)
            objs = [{"classTitle": cls, "geometryType": "rectangle", "points": {"exterior": [[10, 10], [40, 30]]}}]
            if i == 0:
                objs = []  # a frame with no vehicles
            (root / split / "ann" / (name + ".json")).write_text(json.dumps({"objects": objs}))


def test_hflip_keeps_boxes_inside_the_image(tmp_path):
    from uavdt_det.data import UAVDTDataset

    make_split(tmp_path, "train", ["M0001"])
    ds = UAVDTDataset(str(tmp_path), "train", ["M0001_img000001.jpg"], hflip=True)
    for _ in range(10):
        img, t = ds[0]
        b = t["boxes"][0]
        assert img.max() <= 1.0 and b[0] < b[2] and 0 <= b[0] and b[2] <= 96
        assert b.tolist() in ([10.0, 10.0, 40.0, 30.0], [56.0, 10.0, 86.0, 30.0])


def test_empty_frame_gets_an_empty_target(tmp_path):
    from uavdt_det.data import UAVDTDataset

    make_split(tmp_path, "train", ["M0001"])
    _, t = UAVDTDataset(str(tmp_path), "train", ["M0001_img000000.jpg"])[0]
    assert t["boxes"].shape == (0, 4) and t["labels"].shape == (0,)


def test_train_and_score_end_to_end(tmp_path):
    import train

    make_split(tmp_path, "train", ["M0001", "M0002", "M0003", "M0004", "M0005"])
    make_split(tmp_path, "test", ["M1001"], cls="vehicle")
    out = tmp_path / "run"
    m = train.main(["--root", str(tmp_path), "--train-images", "4", "--val-images", "3", "--test-images", "3",
                    "--epochs", "1", "--batch", "2", "--workers", "0", "--no-pretrained", "--out", str(out)])
    assert (out / "model.pth").exists() and (out / "metrics.json").exists()
    assert set(m["info"]["train_sequences"]).isdisjoint(m["info"]["val_sequences"])
    assert 0.0 <= m["held_out_sequences"]["map"] <= 1.0 or m["held_out_sequences"]["map"] == -1.0
    assert m["test_class_agnostic"] is not None and len(m["history"]) == 1
