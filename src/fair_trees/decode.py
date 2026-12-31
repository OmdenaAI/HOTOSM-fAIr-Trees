"""Numpy steps after the network: confidence filter, deterministic NMS, edge band and cross-window merging.

One class at a time, in model-input or mosaic pixels (no CRS).
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np

from fair_trees.params import GROUP_MERGE_RULES
from fair_trees.preprocess import Window, WindowScale

DETECTIONS_PER_IMG = 300


@dataclass(frozen=True, eq=False)
class Detections:
    """XYXY float32 boxes (N, 4) with float32 scores (N,)."""

    boxes: np.ndarray
    scores: np.ndarray

    @classmethod
    def empty(cls) -> "Detections":
        return cls(np.zeros((0, 4), np.float32), np.zeros(0, np.float32))


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy NMS; ties break by ascending index. Suppresses IoU strictly above the threshold."""
    n = len(scores)
    if n == 0:
        return np.zeros(0, np.int64)
    order = np.lexsort((np.arange(n), -scores))
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    suppressed = np.zeros(n, bool)
    keep = []
    for pos, i in enumerate(order):
        if suppressed[i]:
            continue
        keep.append(i)
        rest = order[pos + 1 :]
        iw = np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0])
        ih = np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1])
        inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
        union = areas[i] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        suppressed[rest[iou > iou_threshold]] = True
    return np.array(keep, np.int64)


def select_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    confidence_threshold: float,
    nms_threshold: float,
    class_index: int = 0,
) -> Detections:
    """One class's detections among one window's candidates: confidence filter, NMS and the box cap.

    `boxes` (N, 4), `scores` (N,) and `labels` (N,) are one image of the serving graph's outputs, where every
    class of the model has candidates. NMS breaks score ties by candidate order.
    """
    num_classes = int(labels.max())
    if not 0 <= class_index < num_classes:
        raise ValueError(f"class_index {class_index} out of range for {num_classes} classes")
    keep = (labels == class_index + 1) & (scores > confidence_threshold) & np.isfinite(boxes).all(axis=1)
    boxes, scores = boxes[keep], scores[keep]
    keep = nms_xyxy(boxes, scores, nms_threshold)[:DETECTIONS_PER_IMG]
    return Detections(boxes[keep], scores[keep])


def window_to_mosaic(dets: Detections, window: Window, scale: WindowScale) -> Detections:
    """Map model-input pixel boxes back to mosaic pixels."""
    shift = np.array([window.x, window.y, window.x, window.y], np.float32)
    div = np.array([scale.scale_x, scale.scale_y, scale.scale_x, scale.scale_y], np.float32)
    return Detections((dets.boxes / div + shift).astype(np.float32), dets.scores)


def interior_sides(
    window: Window, active: Collection[tuple[int, int]], xs: Sequence[int], ys: Sequence[int]
) -> set[str]:
    """Sides of the window that border another non-blank window."""
    i, j = xs.index(window.x), ys.index(window.y)
    sides = set()
    if i > 0 and (xs[i - 1], window.y) in active:
        sides.add("left")
    if i < len(xs) - 1 and (xs[i + 1], window.y) in active:
        sides.add("right")
    if j > 0 and (window.x, ys[j - 1]) in active:
        sides.add("top")
    if j < len(ys) - 1 and (window.x, ys[j + 1]) in active:
        sides.add("bottom")
    return sides


def cut_boxes(dets: Detections, window: Window, interior: set[str], band: float) -> np.ndarray:
    """Boxes (bool per box) reaching into the edge band of an interior window side."""
    bx, by = band * window.width, band * window.height
    x1, y1, x2, y2 = dets.boxes.T
    cut = np.zeros(len(dets.scores), bool)
    if "left" in interior:
        cut |= x1 < window.x + bx
    if "right" in interior:
        cut |= x2 > window.x + window.width - bx
    if "top" in interior:
        cut |= y1 < window.y + by
    if "bottom" in interior:
        cut |= y2 > window.y + window.height - by
    return cut


def drop_edge_boxes(dets: Detections, window: Window, interior: set[str], band: float) -> Detections:
    """Drop boxes reaching into the edge band of an interior window side."""
    keep = ~cut_boxes(dets, window, interior, band)
    return Detections(dets.boxes[keep], dets.scores[keep])


JOIN_MIN_OVERLAP = 0.5  # "overlap" rule: intersection over the smaller box's area


def merge_group_detections(
    parts: Sequence[tuple[Detections, np.ndarray]], iou_threshold: float, rule: str = "drop_edge"
) -> Detections:
    """Join or drop tree_group boxes cut by window edges, then NMS.

    ``parts`` holds each window's boxes (mosaic pixels) and whether each is cut (``cut_boxes``). With
    ``join`` a cut box joins every box of another window it overlaps, transitively; with ``overlap`` only
    those sharing more than ``JOIN_MIN_OVERLAP`` of the smaller box; a joined set becomes its union extent
    with the highest score. ``drop_edge`` drops cut boxes, as trees do.
    """
    if rule not in GROUP_MERGE_RULES:
        raise ValueError(f"group_merge must be one of {GROUP_MERGE_RULES}, got {rule!r}")
    if rule == "drop_edge":
        uncut = [(d, ~np.asarray(c, bool)) for d, c in parts]
        kept = concat_detections([Detections(d.boxes[k], d.scores[k]) for d, k in uncut])
        return merge_window_detections(kept, iou_threshold)
    dets = concat_detections([d for d, _ in parts])
    if not len(dets.scores):
        return Detections.empty()
    cut = np.concatenate([np.asarray(c, bool) for _, c in parts])
    window = np.repeat(np.arange(len(parts)), [len(d.scores) for d, _ in parts])
    b = dets.boxes.astype(np.float64)
    parent = np.arange(len(b))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    for i in np.flatnonzero(cut):  # one row at a time: memory stays linear in the box count
        iw = np.minimum(b[i, 2], b[:, 2]) - np.maximum(b[i, 0], b[:, 0])
        ih = np.minimum(b[i, 3], b[:, 3]) - np.maximum(b[i, 1], b[:, 1])
        joins = (iw > 0) & (ih > 0) & (window != window[i])
        if rule == "overlap":
            joins &= iw * ih > JOIN_MIN_OVERLAP * np.minimum(area[i], area)
        for j in np.flatnonzero(joins):
            parent[find(j)] = find(i)
    roots = np.array([find(i) for i in range(len(b))], np.int64)
    _, member_of = np.unique(roots, return_inverse=True)
    n = int(member_of.max()) + 1
    lo, hi = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
    np.minimum.at(lo, member_of, b[:, :2])
    np.maximum.at(hi, member_of, b[:, 2:])
    scores = np.full(n, -np.inf, np.float32)
    np.maximum.at(scores, member_of, dets.scores)
    joined = Detections(np.hstack([lo, hi]).astype(np.float32), scores)
    return merge_window_detections(joined, iou_threshold)


def filter_group_parts(
    parts: Sequence[tuple[Detections, np.ndarray]], threshold: float
) -> list[tuple[Detections, np.ndarray]]:
    """Each window's group boxes scoring strictly above the threshold, with their cut flags."""
    return [(filter_score(d, threshold), np.asarray(c, bool)[d.scores > threshold]) for d, c in parts]


def merge_window_detections(dets: Detections, iou_threshold: float) -> Detections:
    keep = nms_xyxy(dets.boxes, dets.scores, iou_threshold)
    return Detections(dets.boxes[keep], dets.scores[keep])


def filter_score(dets: Detections, threshold: float) -> Detections:
    """Keep scores strictly greater than the threshold."""
    keep = dets.scores > threshold
    return Detections(dets.boxes[keep], dets.scores[keep])


def centres_inside(boxes: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """(N,) bool: whether each xyxy box's centre lies inside any of the xyxy regions, edges inclusive."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    r = np.asarray(regions, np.float64).reshape(-1, 4)
    cx, cy = (b[:, None, 0] + b[:, None, 2]) / 2, (b[:, None, 1] + b[:, None, 3]) / 2
    inside = (cx >= r[None, :, 0]) & (cx <= r[None, :, 2]) & (cy >= r[None, :, 1]) & (cy <= r[None, :, 3])
    return inside.any(axis=1)


def concat_detections(parts: Sequence[Detections]) -> Detections:
    if not parts:
        return Detections.empty()
    return Detections(np.concatenate([p.boxes for p in parts]), np.concatenate([p.scores for p in parts]))
