"""Crowns for OSM tree points without a size, sized by the release model's own detections.

The model runs over an area's train and val regions; its detections are matched to the OSM points, and
each point gets a crown box by one of two approaches:

- ``median``: a square of the area's median matched crown size, centred on the point;
- ``pertree``: the matched detection box itself, the median square where there is no usable match.

Rules: only detections scoring at least ``SIZE_SCORE`` size a point; a point takes one detection and a
detection serves one point; a detection covering two or more points sizes none of them; the median comes
from train points only, falls back to ``FALLBACK_M`` below ``MIN_MATCHES`` matches and is clamped to
``CLAMP_M``; a per-tree box outside ``CLAMP_M`` counts as unmatched. A detection scoring at least
``IGNORE_SCORE`` that overlaps no final label is an unmapped crown: an ignore box, never a label.
"""

import numpy as np

from experiments.recall_check import _inside
from experiments.teacher import _on_labels
from fair_trees.dataset import DEFAULT_CROWN_M

SIZE_SCORE = 0.2  # v0.2.0's tree threshold: only detections it would keep size a point
IGNORE_SCORE = 0.1  # unmapped crowns: wrongly ignoring a spot costs little
MIN_MATCHES = 30  # matched train points needed to trust the median
FALLBACK_M = DEFAULT_CROWN_M
CLAMP_M = (3.0, 9.0)
APPROACHES = ("median", "pertree")


def box_size_m(boxes: np.ndarray) -> np.ndarray:
    """Per metric XYXY box, the mean of its width and height."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    return ((boxes[:, 2] - boxes[:, 0]) + (boxes[:, 3] - boxes[:, 1])) / 2


def match_crowns(points: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Per point, the index of the box that sizes it, or -1.

    Boxes covering two or more points are skipped; the rest, by descending score, each claim the one point
    they cover while it is free.
    """
    points = np.asarray(points, np.float64).reshape(-1, 2)
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    matched = np.full(len(points), -1, dtype=int)
    if len(points) == 0 or len(boxes) == 0:
        return matched
    covers = _inside(points, boxes)  # (points, boxes)
    single = covers.sum(axis=0) == 1
    for j in np.argsort(-np.asarray(scores, np.float64), kind="stable"):
        if single[j]:
            i = int(np.flatnonzero(covers[:, j])[0])
            if matched[i] < 0:
                matched[i] = j
    return matched


def area_median_m(sizes: np.ndarray) -> tuple[float, bool]:
    """(the median crown size clamped to ``CLAMP_M``, whether it fell back to ``FALLBACK_M``)."""
    sizes = np.asarray(sizes, np.float64).ravel()
    if len(sizes) < MIN_MATCHES:
        return float(FALLBACK_M), True
    return float(np.clip(np.median(sizes), *CLAMP_M)), False


def _in_range(sizes: np.ndarray) -> np.ndarray:
    return (sizes >= CLAMP_M[0]) & (sizes <= CLAMP_M[1])


def crown_boxes(
    points: np.ndarray, matched: np.ndarray, boxes: np.ndarray, median_m: float, approach: str
) -> np.ndarray:
    """Metric XYXY label box per point: the median square, or for ``pertree`` its matched box in range."""
    if approach not in APPROACHES:
        raise ValueError(f"unknown approach {approach!r}, expected one of {APPROACHES}")
    points = np.asarray(points, np.float64).reshape(-1, 2)
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    matched = np.asarray(matched, int)
    half = median_m / 2
    out = np.concatenate([points - half, points + half], axis=1)
    if approach == "pertree":
        has = matched >= 0
        keep = np.zeros(len(points), bool)
        keep[has] = _in_range(box_size_m(boxes[matched[has]]))
        out[keep] = boxes[matched[keep]]
    return out


def unmapped_mask(boxes: np.ndarray, scores: np.ndarray, label_boxes: np.ndarray) -> np.ndarray:
    """Per detection: scores at least ``IGNORE_SCORE`` and overlaps no label box with positive area."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    labels = np.asarray(label_boxes, np.float64).reshape(-1, 4)
    return (np.asarray(scores, np.float64) >= IGNORE_SCORE) & ~_on_labels(boxes, labels)
