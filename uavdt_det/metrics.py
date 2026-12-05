"""COCO-style mAP with torchmetrics."""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence


def map_from_lists(preds: Sequence[dict], targets: Sequence[dict], class_names: Optional[Sequence[str]] = None) -> Dict:
    """preds: boxes/scores/labels per image; targets: boxes/labels per image. Returns plain floats."""
    from torchmetrics.detection import MeanAveragePrecision

    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=class_names is not None)
    metric.update(list(preds), list(targets))
    r = metric.compute()
    out = {k: float(r[k]) for k in ("map", "map_50", "map_75", "map_small", "map_medium", "map_large", "mar_100")}
    if class_names is not None:
        classes = [int(c) for c in r["classes"].reshape(-1).tolist()]
        per = r["map_per_class"].reshape(-1).tolist()
        out["map_per_class"] = {class_names[c - 1]: float(v) for c, v in zip(classes, per) if 0 < c <= len(class_names)}
    return out


def evaluate(model, loader: Iterable, device, class_names: Optional[Sequence[str]] = None,
             class_agnostic: bool = False) -> Dict:
    """Run the model over a loader and score it. class_agnostic counts any vehicle box as a hit."""
    import torch

    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for images, tgts in loader:
            outs = model([im.to(device) for im in images])
            for o, t in zip(outs, tgts):
                p = {k: o[k].detach().cpu() for k in ("boxes", "scores", "labels")}
                g = {"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()}
                if class_agnostic:
                    p["labels"] = torch.ones_like(p["labels"])
                    g["labels"] = torch.ones_like(g["labels"])
                preds.append(p)
                targets.append(g)
    return map_from_lists(preds, targets, None if class_agnostic else class_names)
