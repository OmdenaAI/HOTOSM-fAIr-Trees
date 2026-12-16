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

import csv
import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from experiments.areas.package import AREAS
from experiments.label_study.hot import read_hot
from experiments.recall_check import _inside
from experiments.teacher import _on_labels
from fair_trees.dataset import DEFAULT_CROWN_M, load_regions
from fair_trees.georef import mosaic_px_to_4326_rings
from fair_trees.params import InferenceParams
from fair_trees.preprocess import mosaic_chips
from fair_trees.serve import RunFn, predict_mosaic

logger = logging.getLogger(__name__)

SIZE_SCORE = 0.2  # v0.2.0's tree threshold: only detections it would keep size a point
IGNORE_SCORE = 0.1  # unmapped crowns: wrongly ignoring a spot costs little
MIN_MATCHES = 30  # matched train points needed to trust the median
FALLBACK_M = DEFAULT_CROWN_M
CLAMP_M = (3.0, 9.0)
APPROACHES = ("median", "pertree")
MATCH_SPLITS = ("train", "validation")  # package splits whose points are matched (val regions are "val")
RECORD_COLUMNS = ["osm_id", "status", "west", "south", "east", "north"]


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


def _to_4326_bounds(boxes: np.ndarray, utm: str) -> np.ndarray:
    geoms = [shapely.box(*b) for b in np.asarray(boxes, np.float64).reshape(-1, 4)]
    return np.array(gpd.GeoSeries(geoms, crs=utm).to_crs(4326).bounds, np.float64).reshape(-1, 4)


def build_crowns(
    points: gpd.GeoDataFrame, detections: gpd.GeoDataFrame, utm: str
) -> tuple[dict[str, tuple[pd.DataFrame, gpd.GeoDataFrame]], dict]:
    """Per approach, ``(records, unmapped)``, and the stats.

    ``points``: ``osm_id``, ``split`` (package split) and EPSG:4326 Point ``geometry``. ``detections``:
    ``score``, ``split`` (region split) and EPSG:4326 box ``geometry``. ``records`` is one ``box`` row per
    point in the ``relabeled_boxes`` CSV layout (EPSG:4326 bounds); ``unmapped`` the EPSG:4326 boxes of the
    unmapped crowns. Only train and validation points are matched; only train matches set the median.
    """
    split = points["split"].to_numpy()
    xy = np.array([(g.x, g.y) for g in points.to_crs(utm).geometry], np.float64).reshape(-1, 2)
    det_4326 = detections.geometry.bounds.to_numpy().reshape(-1, 4)
    det_utm = detections.to_crs(utm).geometry.bounds.to_numpy().reshape(-1, 4)
    scores = detections["score"].to_numpy(np.float64)

    sizing = np.flatnonzero(scores >= SIZE_SCORE)
    # a box over two or more points of any split sizes none: test and drop points only veto, never size
    multi = _inside(xy, det_utm[sizing]).sum(axis=0) >= 2 if len(xy) and len(sizing) else np.zeros(0, bool)
    sizing = sizing[~multi] if len(multi) else sizing
    matchable = np.flatnonzero(np.isin(split, MATCH_SPLITS))
    local = match_crowns(xy[matchable], det_utm[sizing], scores[sizing])
    matched = np.full(len(points), -1, dtype=int)
    matched[matchable[local >= 0]] = sizing[local[local >= 0]]

    train_sizes = box_size_m(det_utm[matched[(split == "train") & (matched >= 0)]])
    median_raw = float(np.median(train_sizes)) if len(train_sizes) else None
    median_m, fallback = area_median_m(train_sizes)

    stats = {
        "detections": len(detections),
        "sizing_detections": int((scores >= SIZE_SCORE).sum()),
        "points": {s: int((split == s).sum()) for s in pd.unique(split)},
        "matched": {s: int(((split == s) & (matched >= 0)).sum()) for s in MATCH_SPLITS},
        "skipped_multi_point_boxes": int(multi.sum()),
        "median_raw_m": median_raw,
        "median_m": median_m,
        "fallback": fallback,
    }
    results = {}
    for approach in APPROACHES:
        labels = crown_boxes(xy, matched, det_utm, median_m, approach)
        bounds = _to_4326_bounds(labels, utm)
        kept = np.zeros(len(points), bool)
        if approach == "pertree":
            has = matched >= 0
            kept[has] = _in_range(box_size_m(det_utm[matched[has]]))
            bounds[kept] = det_4326[matched[kept]]  # the detection's own bounds, not a round trip
        records = pd.DataFrame(bounds, columns=RECORD_COLUMNS[2:])
        records.insert(0, "status", "box")
        records.insert(0, "osm_id", points["osm_id"].to_numpy())
        free = unmapped_mask(det_utm, scores, labels)
        unmapped = gpd.GeoDataFrame(
            {"score": scores[free]}, geometry=list(detections.geometry.to_numpy()[free]), crs=4326
        )
        results[approach] = (records, unmapped)
        stats[approach] = {"unmapped": int(free.sum())}
        if approach == "pertree":
            stats[approach]["pertree_boxes_kept"] = {
                s: int(((split == s) & kept).sum()) for s in MATCH_SPLITS
            }
            stats[approach]["pertree_rejected_size"] = int(((matched >= 0) & ~kept).sum())
    return results, stats


def write_crowns(
    out_dir: Path, results: dict[str, tuple[pd.DataFrame, gpd.GeoDataFrame]], stats: dict
) -> list[Path]:
    """Write ``crowns_<approach>.csv``, ``crowns_<approach>_unmapped.geojson`` and ``crowns_stats.json``."""
    out_dir = Path(out_dir)
    paths = [out_dir / f"crowns_{a}{suffix}" for a in results for suffix in (".csv", "_unmapped.geojson")]
    paths.append(out_dir / "crowns_stats.json")
    existing = [p for p in paths if p.exists()]
    if existing:
        raise FileExistsError(f"{existing[0]} exists; move it aside to rebuild the crowns")
    out_dir.mkdir(parents=True, exist_ok=True)
    for approach, (records, unmapped) in results.items():
        with (out_dir / f"crowns_{approach}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=RECORD_COLUMNS)
            writer.writeheader()
            for row in records.itertuples(index=False):
                writer.writerow(
                    {k: repr(float(v)) if isinstance(v, float) else v for k, v in row._asdict().items()}
                )
        unmapped.to_file(out_dir / f"crowns_{approach}_unmapped.geojson", driver="GeoJSON")
    (out_dir / "crowns_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return paths


def detect_regions(
    root: Path, run_fn: RunFn, params: InferenceParams, *, splits=("train", "val"), zoom: int = 20
) -> gpd.GeoDataFrame:
    """The tree detections of every region of ``splits`` under ``root``: ``score``, ``split``, ``region``
    and EPSG:4326 box ``geometry``. A region without ``zoom`` is read at its lowest zoom."""
    regions = [r for r in load_regions(root) if r.split in splits]
    rows = {"score": [], "split": [], "region": [], "geometry": []}
    for i, region in enumerate(regions, 1):
        z = zoom if zoom in region.chips else min(region.chips)
        n = 0
        for mosaic in mosaic_chips(region.chips[z], use_sidecar=False):
            det = predict_mosaic(run_fn, mosaic, params)
            for ring, score in zip(mosaic_px_to_4326_rings(det.boxes, mosaic), det.scores, strict=True):
                ring = np.asarray(ring)
                rows["geometry"].append(shapely.box(*ring.min(axis=0), *ring.max(axis=0)))
                rows["score"].append(float(score))
                rows["split"].append(region.split)
                rows["region"].append(region.id)
                n += 1
        logger.info(f"{region.id} ({i}/{len(regions)}): {n} boxes")
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=4326)


def run_point_crowns(area: str, data_root: Path, package_dir: Path, run_fn: RunFn, out_dir: Path) -> dict:
    """Detect over the area's staged train and val regions, size its OSM points, write the crowns files to
    ``out_dir``; returns the stats."""
    package_dir = Path(package_dir)
    trees = read_hot(package_dir / "labels.parquet", package_dir / "tiles.parquet").trees
    params = InferenceParams(window_m=60.0, confidence_threshold=IGNORE_SCORE)
    detections = detect_regions(Path(data_root), run_fn, params)
    results, stats = build_crowns(trees[["osm_id", "split", "geometry"]], detections, AREAS[area].utm)
    write_crowns(Path(out_dir), results, stats)
    return stats
