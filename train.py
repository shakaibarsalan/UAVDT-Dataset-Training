#!/usr/bin/env python3
"""Fine-tune Faster R-CNN on UAVDT and score it with COCO mAP.

The notebook counted detections but never scored them. This script holds out
whole video sequences from the training split, trains on the rest, and reports:

- mAP@[.5:.95], mAP@.5 and per-class AP for bus, car and truck on the held-out
  sequences, which carry full bus/car/truck labels;
- class-agnostic mAP on the official test split, where many boxes are labelled
  with a generic "vehicle" class: any predicted vehicle box can match any
  ground-truth vehicle box there.

  python train.py --root /path/to/uavdt-dataset                         # notebook settings
  python train.py --root ... --train-images 4000 --epochs 6 --hflip      # longer run

Writes <out>/metrics.json, <out>/model.pth and a line per epoch to stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from uavdt_det.data import CLASSES, UAVDTDataset, collate, list_annotated, sample_evenly, split_by_sequence
from uavdt_det.metrics import evaluate
from uavdt_det.model import get_model


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="folder with train/img, train/ann, test/img, test/ann")
    p.add_argument("--train-images", type=int, default=1000)
    p.add_argument("--val-images", type=int, default=1000, help="frames scored from the held-out sequences")
    p.add_argument("--test-images", type=int, default=1000, help="frames scored from the test split (0 skips it)")
    p.add_argument("--val-fraction", type=float, default=0.2, help="share of training sequences held out")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--step", type=int, default=3, help="StepLR step size in epochs (gamma 0.1)")
    p.add_argument("--hflip", action="store_true", help="random horizontal flips while training")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-pretrained", action="store_true", help="random weights (tests only)")
    p.add_argument("--out", default="runs/uavdt")
    return p.parse_args(argv)


def main(argv=None):
    import torch
    from torch.utils.data import DataLoader

    args = parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_train = list_annotated(args.root, "train")
    train_pool, val_pool = split_by_sequence(all_train, args.val_fraction, args.seed)
    train_files = sample_evenly(train_pool, args.train_images, args.seed)
    val_files = sample_evenly(val_pool, args.val_images, args.seed)
    test_files = sample_evenly(list_annotated(args.root, "test"), args.test_images, args.seed) if args.test_images else []
    info = {
        "train_frames_available": len(all_train),
        "train_sequences": sorted({f.split("_")[0] for f in train_pool}),
        "val_sequences": sorted({f.split("_")[0] for f in val_pool}),
        "train_frames": len(train_files), "val_frames": len(val_files), "test_frames": len(test_files),
        "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "step": args.step, "hflip": args.hflip,
        "seed": args.seed, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
    }
    print(json.dumps(info), flush=True)

    loader = lambda ds, shuffle: DataLoader(ds, batch_size=args.batch, shuffle=shuffle, collate_fn=collate,
                                            num_workers=args.workers)
    train_loader = loader(UAVDTDataset(args.root, "train", train_files, hflip=args.hflip), True)
    model = get_model(len(CLASSES) + 1, pretrained=not args.no_pretrained).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.step, gamma=0.1)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for images, targets in train_loader:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item(), n + 1
        sched.step()
        history.append({"epoch": epoch, "loss": total / max(n, 1), "seconds": time.time() - t0})
        print(json.dumps(history[-1]), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pth")

    val = evaluate(model, loader(UAVDTDataset(args.root, "train", val_files), False), device, CLASSES)
    print("held-out sequences:", json.dumps(val), flush=True)
    test = None
    if test_files:
        test = evaluate(model, loader(UAVDTDataset(args.root, "test", test_files, class_agnostic=True), False),
                        device, class_agnostic=True)
        print("test split, class-agnostic:", json.dumps(test), flush=True)
    metrics = {"info": info, "history": history, "held_out_sequences": val, "test_class_agnostic": test}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
