"""Per-tree crowns for OSM tree points without a size, sized by the start model's own detections.

Each tree Point without a usable ``diameter_crown`` becomes a box: the start model's detection that
covers it, or a square of the area's median detected crown where no detection does. Detections on no label
that score high enough for a user to see become ignore zones, so unmapped trees are not learned as background.

Rules: only detections scoring at least ``SIZE_SCORE`` size a point; a point takes one detection and a
detection serves one point; a detection covering two or more tree points sizes none of them; the median
comes from points matched by train detections, falls back to ``FALLBACK_M`` below ``MIN_MATCHES`` matches
and is clamped to ``CLAMP_M``; a matched box outside ``CLAMP_M`` counts as unmatched. A detection scoring
at least ``ignore_score`` that overlaps no final label is an unmapped crown: an ignore box, never a label.
A weaker one is learned as background: hidden from training, it could turn into a new visible box.

Torch-free: numpy, pyproj and the serving path only.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence

import numpy as np
from pyproj import Transformer

from fair_trees.dataset import DEFAULT_CROWN_M, Region, _label_of, crown_diameter_m
from fair_trees.georef import mosaic_px_to_4326_rings
from fair_trees.params import InferenceParams
from fair_trees.preprocess import mosaic_chips
from fair_trees.serve import RunFn, predict_mosaic

SIZE_SCORE = 0.2  # v0.2.0's tree threshold: only detections it would keep size a point
IGNORE_SCORE = 0.175  # the score fAIr shows boxes at: a spot is ignored only where the start model shows one
MIN_MATCHES = 30  # train points matched by a detection needed to trust the median
FALLBACK_M = DEFAULT_CROWN_M
CLAMP_M = (3.0, 9.0)
SPLITS = ("train", "val")

Detection = tuple[np.ndarray, float, str]  # EPSG:4326 box [w, s, e, n], score, split


def box_size_m(boxes: np.ndarray) -> np.ndarray:
    """Per metric XYXY box, the mean of its width and height."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    return ((boxes[:, 2] - boxes[:, 0]) + (boxes[:, 3] - boxes[:, 1])) / 2


def _inside(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """(points, boxes) bool: point i inside box j, edges inclusive."""
    x, y = points[:, None, 0], points[:, None, 1]
    return (
        (x >= boxes[None, :, 0])
        & (x <= boxes[None, :, 2])
        & (y >= boxes[None, :, 1])
        & (y <= boxes[None, :, 3])
    )


def _on_labels(boxes: np.ndarray, label_boxes: np.ndarray) -> np.ndarray:
    """Per box, whether it overlaps any label box with positive area."""
    if len(boxes) == 0 or len(label_boxes) == 0:
        return np.zeros(len(boxes), bool)
    w = np.minimum(boxes[:, None, 2], label_boxes[None, :, 2]) - np.maximum(
        boxes[:, None, 0], label_boxes[None, :, 0]
    )
    h = np.minimum(boxes[:, None, 3], label_boxes[None, :, 3]) - np.maximum(
        boxes[:, None, 1], label_boxes[None, :, 1]
    )
    return ((w > 0) & (h > 0)).any(axis=1)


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


def _kept(matched: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Per point, whether its matched box is in ``CLAMP_M`` and so becomes its crown."""
    has = matched >= 0
    kept = np.zeros(len(matched), bool)
    kept[has] = _in_range(box_size_m(boxes[matched[has]]))
    return kept


def crown_boxes(points: np.ndarray, matched: np.ndarray, boxes: np.ndarray, median_m: float) -> np.ndarray:
    """Metric XYXY crown per point: its matched box when in ``CLAMP_M``, else the median square."""
    points = np.asarray(points, np.float64).reshape(-1, 2)
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    matched = np.asarray(matched, int)
    half = median_m / 2
    out = np.concatenate([points - half, points + half], axis=1)
    keep = _kept(matched, boxes)
    out[keep] = boxes[matched[keep]]
    return out


def unmapped_mask(
    boxes: np.ndarray, scores: np.ndarray, label_boxes: np.ndarray, ignore_score: float = IGNORE_SCORE
) -> np.ndarray:
    """Per detection: scores at least ``ignore_score`` and overlaps no label box with positive area."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    labels = np.asarray(label_boxes, np.float64).reshape(-1, 4)
    return (np.asarray(scores, np.float64) >= ignore_score) & ~_on_labels(boxes, labels)


def _position(feature: Mapping) -> tuple[float, float] | None:
    """A Point feature's (lon, lat), or None when it is no Point or its position is not a valid one."""
    geometry = feature.get("geometry") or {}
    if geometry.get("type") != "Point":
        return None
    try:
        lon, lat = (float(v) for v in (geometry.get("coordinates") or [])[:2])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
        return None
    return lon, lat


def _vertices(coords) -> list[tuple[float, float]]:
    """Every (lon, lat) of a GeoJSON coordinates array, at any nesting depth."""
    if isinstance(coords, (list, tuple)) and coords and isinstance(coords[0], int | float):
        return [(float(coords[0]), float(coords[1]))] if len(coords) >= 2 else []
    if isinstance(coords, (list, tuple)):
        return [v for c in coords for v in _vertices(c)]
    return []


def _utm_crs(lon: float, lat: float) -> str:
    """The WGS 84 UTM zone holding (lon, lat)."""
    zone = int((lon + 180) // 6) % 60 + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def _project_boxes(boxes: np.ndarray, transformer: Transformer) -> np.ndarray:
    """XYXY boxes through ``transformer``: the bounds of their four projected corners."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    xs = boxes[:, [0, 2, 2, 0]]
    ys = boxes[:, [1, 1, 3, 3]]
    px, py = transformer.transform(xs, ys)
    px, py = np.asarray(px).reshape(-1, 4), np.asarray(py).reshape(-1, 4)
    return np.column_stack([px.min(axis=1), py.min(axis=1), px.max(axis=1), py.max(axis=1)])


def _box_polygon(box: Sequence[float]) -> dict:
    w, s, e, n = (float(v) for v in box)
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


def _other_label_boxes(features: Sequence[Mapping], skip: set[int], to_utm: Transformer) -> np.ndarray:
    """Metric bounds of every label feature not in ``skip``: a sized tree Point's square of its diameter,
    any other geometry's vertex bounds. Positions that do not project are left out."""
    boxes = []
    for i, feature in enumerate(features):
        if i in skip:
            continue
        properties = feature.get("properties") or {}
        position = _position(feature)
        if position is not None:
            diameter = crown_diameter_m(properties) if _label_of(properties) == 1 else None
            if diameter is not None:
                x, y = to_utm.transform(*position)
                boxes.append([x - diameter / 2, y - diameter / 2, x + diameter / 2, y + diameter / 2])
            continue
        vertices = _vertices((feature.get("geometry") or {}).get("coordinates"))
        if vertices:
            x, y = to_utm.transform(*np.asarray(vertices, np.float64).T)
            boxes.append([np.min(x), np.min(y), np.max(x), np.max(y)])
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    return boxes[np.isfinite(boxes).all(axis=1)]


def size_point_labels(
    labels: dict, detections: Sequence[Detection], ignore_score: float = IGNORE_SCORE
) -> tuple[dict, dict, dict]:
    """Crowns for a labels file's tree Points without a usable ``diameter_crown``, from detections.

    ``detections``: (EPSG:4326 box ``[w, s, e, n]``, score, split ``"train"`` or ``"val"``). Returns the
    labels GeoJSON with each such Point turned into a Polygon box (same properties; every other feature
    unchanged), the ignore GeoJSON of the unmapped crowns (those scoring at least ``ignore_score``, with
    their ``score``) and the stats. Train and val
    points are both matched; a point's split is that of the detection that sized it, and only train ones
    set the median. Metric work happens in the UTM zone of the labels' centroid.
    """
    features = labels.get("features", [])
    tree_points = {}  # feature index -> (lon, lat, diameter or None)
    for i, feature in enumerate(features):
        position = _position(feature)
        properties = feature.get("properties") or {}
        if position is not None and _label_of(properties) == 1:
            tree_points[i] = (*position, crown_diameter_m(properties))
    unsized = [i for i, (_, _, diameter) in tree_points.items() if diameter is None]

    det_4326 = np.asarray([np.asarray(d[0], np.float64) for d in detections], np.float64).reshape(-1, 4)
    scores = np.asarray([d[1] for d in detections], np.float64)
    det_split = np.asarray([d[2] for d in detections], dtype=object)

    vertices = [v for f in features for v in _vertices((f.get("geometry") or {}).get("coordinates"))]
    vertices = [(lon, lat) for lon, lat in vertices if -180 <= lon <= 180 and -90 <= lat <= 90]
    if not vertices:
        vertices = [((w + e) / 2, (s + n) / 2) for w, s, e, n in det_4326] or [(0.0, 0.0)]
    utm = _utm_crs(*np.mean(np.asarray(vertices, np.float64), axis=0))
    to_utm = Transformer.from_crs(4326, utm, always_xy=True)
    to_4326 = Transformer.from_crs(utm, 4326, always_xy=True)

    def project(lonlat: np.ndarray) -> np.ndarray:
        lonlat = np.asarray(lonlat, np.float64).reshape(-1, 2)
        return np.column_stack(to_utm.transform(lonlat[:, 0], lonlat[:, 1])).reshape(-1, 2)

    all_xy = project([(lon, lat) for lon, lat, _ in tree_points.values()])
    xy = project([tree_points[i][:2] for i in unsized])
    det_utm = _project_boxes(det_4326, to_utm)

    sizing = np.flatnonzero(scores >= SIZE_SCORE)
    # a box over two or more tree points (sized or not) sizes none of them
    multi = (
        _inside(all_xy, det_utm[sizing]).sum(axis=0) >= 2
        if len(all_xy) and len(sizing)
        else np.zeros(0, bool)
    )
    if len(multi):
        sizing = sizing[~multi]
    local = match_crowns(xy, det_utm[sizing], scores[sizing])
    matched = np.full(len(unsized), -1, dtype=int)
    matched[local >= 0] = sizing[local[local >= 0]]
    point_split = np.full(len(unsized), None, dtype=object)
    point_split[matched >= 0] = det_split[matched[matched >= 0]]

    train_sizes = box_size_m(det_utm[matched[point_split == "train"]])
    median_raw = float(np.median(train_sizes)) if len(train_sizes) else None
    median_m, fallback = area_median_m(train_sizes)

    crowns_utm = crown_boxes(xy, matched, det_utm, median_m)
    kept = _kept(matched, det_utm)
    bounds = _project_boxes(crowns_utm, to_4326)
    bounds[kept] = det_4326[matched[kept]]  # the detection's own bounds, not a round trip

    label_boxes = np.concatenate([crowns_utm, _other_label_boxes(features, set(unsized), to_utm)])
    free = unmapped_mask(det_utm, scores, label_boxes, ignore_score)

    sized = copy.deepcopy(labels)
    for i, box in zip(unsized, bounds, strict=True):
        sized["features"][i]["geometry"] = _box_polygon(box)
    ignore = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": _box_polygon(det_4326[j]),
                "properties": {"score": float(scores[j])},
            }
            for j in np.flatnonzero(free)
        ],
    }
    stats = {
        "detections": len(detections),
        "sizing_detections": int((scores >= SIZE_SCORE).sum()),
        "matched": {s: int((point_split == s).sum()) for s in SPLITS},
        "skipped_multi_point_boxes": int(multi.sum()),
        "median_raw_m": median_raw,
        "median_m": median_m,
        "fallback": fallback,
        "pertree_boxes_kept": {s: int(((point_split == s) & kept).sum()) for s in SPLITS},
        "pertree_rejected_size": int(((matched >= 0) & ~kept).sum()),
        "unmapped": int(free.sum()),
    }
    return sized, ignore, stats


def detect_trees(run_fn: RunFn, regions: Sequence[Region], params: InferenceParams) -> list[Detection]:
    """The tree detections over each region's mosaic: (EPSG:4326 box ``[w, s, e, n]``, score, the region's
    split). A region is read at z20 when it has it, else at its lowest zoom, so the same ground is not
    detected twice."""
    out = []
    for region in regions:
        z = 20 if 20 in region.chips else min(region.chips)
        for mosaic in mosaic_chips(region.chips[z], use_sidecar=False):
            det = predict_mosaic(run_fn, mosaic, params)
            for ring, score in zip(mosaic_px_to_4326_rings(det.boxes, mosaic), det.scores, strict=True):
                ring = np.asarray(ring, np.float64)
                out.append((np.concatenate([ring.min(axis=0), ring.max(axis=0)]), float(score), region.split))
    return out
