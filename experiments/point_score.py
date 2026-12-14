"""A run's tree boxes scored against the OSM points themselves, before and after annotation.

    python -m experiments.point_score RUN_ID PART PACKAGE_DIR [--relabeled CSV] [--weights PT] [--config YAML]

``PACKAGE_DIR`` holds the area package's ``labels.parquet``. A detection is a hit when its box covers a test
OSM tree point (one box per point, one point per box); a point no box covers is a miss.

- before annotation: every test tree point, every detection, nothing masked;
- after annotation (needs ``--relabeled``): only the points the annotation tool drew a box for, detections
  centred in a unit's ignore mask (unmapped crowns) dropped, and points inside the mask left out.

Each unit is decoded once at the picked tree threshold of ``--weights`` (default the run's ``best.pt``; the
val params of the run's stored config, or ``--config`` for a run folder without one).
Writes ``runs/<RUN_ID>/point_score_<PART>.json`` with per-unit counts, the weights and the config used.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from fair_trees.georef import ORIGIN_SHIFT

STAGES = ("before", "after")


def points_px(lonlat: np.ndarray, transform_3857) -> np.ndarray:
    """(N, 2) lon/lat degrees as (N, 2) pixels of a mosaic with the given 3857 affine transform."""
    lonlat = np.asarray(lonlat, np.float64).reshape(-1, 2)
    mx = lonlat[:, 0] * ORIGIN_SHIFT / 180
    lat = np.radians(lonlat[:, 1])
    my = np.log(np.tan(np.pi / 4 + lat / 2)) * ORIGIN_SHIFT / np.pi
    inv = ~transform_3857
    return np.stack([inv.a * mx + inv.b * my + inv.c, inv.d * mx + inv.e * my + inv.f], axis=1)


def match_points(boxes: np.ndarray, scores: np.ndarray, points: np.ndarray) -> tuple[int, int, int]:
    """(tp, fp, fn): boxes by descending score each claim the free point they cover nearest the centre."""
    from experiments.recall_check import _inside

    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    points = np.asarray(points, np.float64).reshape(-1, 2)
    if len(boxes) == 0 or len(points) == 0:
        return 0, len(boxes), len(points)
    covers = _inside(points, boxes)  # (points, boxes)
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    claimed = np.zeros(len(points), bool)
    tp = 0
    for j in np.argsort(-np.asarray(scores), kind="stable"):
        free = np.flatnonzero(covers[:, j] & ~claimed)
        if len(free):
            claimed[free[np.argmin(np.hypot(*(points[free] - centres[j]).T))]] = True
            tp += 1
    return tp, len(boxes) - tp, int((~claimed).sum())


def score_unit(dets, unit, points_lonlat: np.ndarray, *, masked: bool) -> dict:
    """``tp, fp, fn`` of a unit's kept detections against the points on its valid pixels; ``masked`` also
    drops detections centred in the unit's ignore mask and the points inside it."""
    from fair_trees.evaluate import _drop_ignored

    px = points_px(points_lonlat, unit.mosaic.transform_3857)
    h, w = unit.mosaic.valid.shape
    col, row = np.floor(px[:, 0]).astype(int), np.floor(px[:, 1]).astype(int)
    keep = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    keep[keep] = unit.mosaic.valid[row[keep], col[keep]]
    if masked and unit.ignore_mask is not None:
        mask = np.asarray(unit.ignore_mask, bool)
        keep[keep] = ~mask[row[keep], col[keep]]
        dets = _drop_ignored(dets, mask)
    tp, fp, fn = match_points(dets.boxes, dets.scores, px[keep])
    return {"tp": tp, "fp": fp, "fn": fn}


def _pooled(rows: dict[str, dict]) -> dict:
    from fair_trees.evaluate import Counts, prf

    tp, fp, fn = (sum(r[k] for r in rows.values()) for k in ("tp", "fp", "fn"))
    p, r, f1 = prf(Counts(tp, fp, fn))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": p,
        "recall": r,
        "f1": f1,
        "units": {uid: [r["tp"], r["fp"], r["fn"]] for uid, r in rows.items()},
    }


def load_test_points(package_dir: Path, relabeled: Path | None) -> tuple[np.ndarray, np.ndarray | None]:
    """(lon/lat of every test tree point, lon/lat of those with a relabeled box or None without a CSV)."""
    import geopandas as gpd

    labels = gpd.read_parquet(Path(package_dir) / "labels.parquet")
    labels = labels[(labels["split"] == "test") & (labels["class"] == "tree")]
    xy = np.stack([labels.geometry.x, labels.geometry.y], axis=1)
    if relabeled is None:
        return xy, None
    from experiments.converters.hot import read_relabeled_boxes

    drawn = read_relabeled_boxes(relabeled)
    boxed = np.array(
        [drawn.get(int(i)) is not None and drawn[int(i)].status == "box" for i in labels["osm_id"]]
    )
    return xy, xy[boxed]


def score_units(units: Sequence, detections: Sequence, before: np.ndarray, after: np.ndarray | None) -> dict:
    """Both stages over ``units`` and their once-decoded (unmasked) ``detections``."""
    out = {
        "before": _pooled(
            {
                u.unit_id: score_unit(d, u, before, masked=False)
                for u, d in zip(units, detections, strict=True)
            }
        )
    }
    if after is not None:
        out["after"] = _pooled(
            {u.unit_id: score_unit(d, u, after, masked=True) for u, d in zip(units, detections, strict=True)}
        )
    return out


def run_point_score(
    run_id: str,
    part: str,
    package_dir: Path,
    *,
    relabeled: Path | None = None,
    weights: Path | None = None,
    config: Path | None = None,
    drive_root=None,
    data_root=None,
    benchmark=None,
) -> dict:
    """``score_units`` on ``weights`` (default the run's ``best.pt``) over a benchmark region part."""
    from experiments.recall_check import decode_trees, run_units
    from fair_trees.decode import filter_score

    out_dir, params, units, run_fn, threshold = run_units(
        run_id,
        part=part,
        drive_root=drive_root,
        data_root=data_root,
        benchmark=benchmark,
        weights=weights,
        config=config,
    )
    if not units:
        raise ValueError(f"{run_id} {part}: no units; stage the part's sources")
    before, after = load_test_points(package_dir, relabeled)
    kept = [filter_score(d, threshold) for d in decode_trees(run_fn, units, params, drop_ignored=False)]
    result = {
        "run_id": run_id,
        "part": part,
        "weights": str(Path(weights) if weights else out_dir / "best.pt"),
        "config": str(config) if config else "stored",
        "threshold": float(threshold),
    } | score_units(units, kept, before, after)
    (out_dir / f"point_score_{part}.json").write_text(json.dumps(result, indent=2))
    return result


def compare_point_scores(a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over the shared unit ids of F1(b) - F1(a) per stage: ``{"delta", "ci95"}``."""
    from fair_trees.evaluate import Counts, paired_bootstrap_diff

    out = {}
    for stage in STAGES:
        if stage not in a or stage not in b:
            continue
        shared = sorted(set(a[stage]["units"]) & set(b[stage]["units"]))
        ca = [Counts(*a[stage]["units"][u]) for u in shared]
        cb = [Counts(*b[stage]["units"][u]) for u in shared]
        delta, lo, hi = paired_bootstrap_diff(cb, ca, n=n_boot, seed=seed)
        out[stage] = {"delta": delta, "ci95": [lo, hi]}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_id")
    parser.add_argument("part")
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("--relabeled", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    result = run_point_score(
        args.run_id,
        args.part,
        args.package_dir,
        relabeled=args.relabeled,
        weights=args.weights,
        config=args.config,
    )
    for stage in STAGES:
        if stage in result:
            s = result[stage]
            print(
                f"{stage:>6}  F1 {s['f1']:.3f}  P {s['precision']:.3f}  R {s['recall']:.3f}  "
                f"tp {s['tp']} fp {s['fp']} fn {s['fn']}"
            )


if __name__ == "__main__":
    main()
