"""Faster R-CNN on UAVDT drone footage: data, model and mAP."""
from .data import CLASSES, UAVDTDataset, collate, list_annotated, parse_annotation, sample_evenly, sequence_of, split_by_sequence

__all__ = ["CLASSES", "UAVDTDataset", "collate", "list_annotated", "parse_annotation", "sample_evenly",
           "sequence_of", "split_by_sequence"]
