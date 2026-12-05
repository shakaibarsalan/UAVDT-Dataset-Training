"""UAVDT frames and their Supervisely JSON boxes, with a split by video sequence.

Frames come from videos (M0603_img000325.jpg is frame 325 of sequence M0603),
so neighbouring frames are almost the same picture. Holding out random frames
would test the model on near copies of its training data. This module holds
out whole sequences instead.

Two fixes over the notebook's dataset:
- Images go in as plain [0, 1] tensors. torchvision's Faster R-CNN normalises
  with ImageNet mean and std itself, so the notebook normalised twice.
- A frame with no boxes gets an empty target. The notebook gave it a dummy
  50x50 box labelled background, which taught the model a box that isn't there.
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

CLASSES = ("bus", "car", "truck")  # the training classes; index 0 is background
CLASS_TO_IDX = {c: i + 1 for i, c in enumerate(CLASSES)}
SEQ = re.compile(r"^(M\d+)_")


def sequence_of(filename: str) -> str:
    m = SEQ.match(os.path.basename(filename))
    return m.group(1) if m else os.path.basename(filename).split("_")[0]


def list_annotated(root: str, split: str) -> List[str]:
    """Image names in <root>/<split>/img that have <name>.json in <split>/ann, sorted."""
    img_dir, ann_dir = os.path.join(root, split, "img"), os.path.join(root, split, "ann")
    anns = set(os.listdir(ann_dir))
    return sorted(f for f in os.listdir(img_dir) if f.endswith(".jpg") and f + ".json" in anns)


def parse_annotation(path: str, class_to_idx: Dict[str, int] = CLASS_TO_IDX, keep_unknown_as: int = 0):
    """Return (boxes, labels, class names). Corners are put in order and empty boxes dropped.

    A class not in class_to_idx (the test split's generic "vehicle") gets
    `keep_unknown_as`; 0 drops it.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    boxes, labels, names = [], [], []
    for obj in data.get("objects", []):
        ext = obj.get("points", {}).get("exterior", [])
        if obj.get("geometryType", "rectangle") != "rectangle" or len(ext) < 2:
            continue
        (x1, y1), (x2, y2) = ext[0], ext[1]
        x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        name = obj.get("classTitle", "")
        label = class_to_idx.get(name, keep_unknown_as)
        if label == 0:
            continue
        boxes.append([float(x1), float(y1), float(x2), float(y2)])
        labels.append(label)
        names.append(name)
    return boxes, labels, names


def split_by_sequence(files: Sequence[str], val_fraction: float, seed: int = 0) -> Tuple[List[str], List[str]]:
    """Hold out whole sequences. Returns (train files, val files)."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    seqs = sorted({sequence_of(f) for f in files})
    if len(seqs) < 2:
        raise ValueError("need at least two sequences to split")
    random.Random(seed).shuffle(seqs)
    n_val = max(1, int(round(len(seqs) * val_fraction)))
    val_seqs = set(seqs[:n_val])
    train = [f for f in files if sequence_of(f) not in val_seqs]
    val = [f for f in files if sequence_of(f) in val_seqs]
    return train, val


def sample_evenly(files: Sequence[str], n: int, seed: int = 0) -> List[str]:
    """Up to n files spread over every sequence, so one long video can't dominate."""
    if n >= len(files):
        return list(files)
    by_seq = defaultdict(list)
    for f in files:
        by_seq[sequence_of(f)].append(f)
    rng = random.Random(seed)
    for v in by_seq.values():
        rng.shuffle(v)
    out, queues = [], [by_seq[k] for k in sorted(by_seq)]
    while len(out) < n:
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop())
    return sorted(out)


class UAVDTDataset:
    """A torch-style dataset over a fixed list of frames."""

    def __init__(self, root: str, split: str, files: Sequence[str], hflip: bool = False,
                 class_agnostic: bool = False):
        self.root, self.split, self.files = root, split, list(files)
        self.hflip = hflip
        # class_agnostic: every box, the generic "vehicle" included, becomes class 1
        self.class_to_idx = ({c: 1 for c in CLASSES + ("vehicle",)} if class_agnostic else CLASS_TO_IDX)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import torch
        from PIL import Image
        from torchvision.transforms import functional as F

        name = self.files[i]
        image = Image.open(os.path.join(self.root, self.split, "img", name)).convert("RGB")
        boxes, labels, _ = parse_annotation(os.path.join(self.root, self.split, "ann", name + ".json"), self.class_to_idx)
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        img = F.to_tensor(image)  # [0, 1]; the model normalises
        if self.hflip and random.random() < 0.5:
            img = img.flip(-1)
            w = img.shape[-1]
            boxes = boxes[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([w, 0, w, 0])
        return img, {"boxes": boxes, "labels": labels, "image_id": torch.tensor(i)}


def collate(batch):
    return tuple(zip(*batch))
