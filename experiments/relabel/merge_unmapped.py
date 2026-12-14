"""Merge agent CSVs (`id,x0,y0,x1,y1` or `id,none`, tile px) of a build_unmapped batch into unmapped boxes.
A box is dropped when it holds an OSM tree point or covers over 30 % of a hand-drawn crown box.
usage: python -m experiments.relabel.merge_unmapped RAW BATCH_DIR [RELABELED_BOXES_CSV]
Reads BATCH_DIR/out/part_*.csv, writes BATCH_DIR/unmapped.geojson (read by converters.hot.read_unmapped)."""

import csv
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import geopandas as gpd
import shapely
import shapely.geometry

from experiments.converters.hot import RelabeledBox, read_relabeled_boxes
from experiments.label_study.hot import TILE_PX, read_hot

OVERLAP_DROP = 0.3  # of a drawn box's area


def _lonlat(gx: float, gy: float, z: int) -> tuple[float, float]:
    n = TILE_PX * 2**z
    return gx / n * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * gy / n))))


def merge_unmapped(
    items: Sequence[dict],
    rows: Sequence[tuple],
    trees: gpd.GeoDataFrame,
    drawn: Mapping[int, RelabeledBox],
) -> gpd.GeoDataFrame:
    """EPSG:4326 boxes of the ``(id, x0, y0, x1, y1)`` rows, minus those over a mapped tree or a drawn box.

    ``attrs`` carries the counts ``dropped_over_trees``, ``dropped_over_drawn`` and ``dropped_empty``."""
    by_id = {i["id"]: i for i in items}
    boxes, ids, empty = [], [], 0
    for item_id, *px in rows:
        item = by_id[item_id]
        x0, x1 = sorted(min(max(float(v), 0.0), TILE_PX) for v in (px[0], px[2]))
        y0, y1 = sorted(min(max(float(v), 0.0), TILE_PX) for v in (px[1], px[3]))
        if x1 - x0 < 1 or y1 - y0 < 1:
            empty += 1
            continue
        gx, gy = item["x"] * TILE_PX, item["y"] * TILE_PX
        west, north = _lonlat(gx + x0, gy + y0, item["z"])
        east, south = _lonlat(gx + x1, gy + y1, item["z"])
        boxes.append(shapely.box(west, south, east, north))
        ids.append(item_id)
    series = gpd.GeoSeries(boxes, crs="EPSG:4326")
    over_trees = {int(b) for b in series.sindex.query(trees.geometry, predicate="within")[1]}
    over_drawn = set()
    drawn_boxes = [shapely.box(*r.bounds) for r in drawn.values() if r.bounds is not None]
    if drawn_boxes:
        drawn_idx, box_idx = series.sindex.query(drawn_boxes, predicate="intersects")
        for d, b in zip(drawn_idx, box_idx, strict=True):
            if (
                b not in over_trees
                and boxes[b].intersection(drawn_boxes[d]).area > OVERLAP_DROP * drawn_boxes[d].area
            ):
                over_drawn.add(int(b))
    keep = [i for i in range(len(boxes)) if i not in over_trees and i not in over_drawn]
    out = gpd.GeoDataFrame({"id": [ids[i] for i in keep]}, geometry=[boxes[i] for i in keep], crs="EPSG:4326")
    out.attrs.update(
        dropped_over_trees=len(over_trees), dropped_over_drawn=len(over_drawn), dropped_empty=empty
    )
    return out


def write_unmapped(boxes: gpd.GeoDataFrame, path: Path) -> None:
    features = [
        {"type": "Feature", "properties": {"id": i}, "geometry": shapely.geometry.mapping(g)}
        for i, g in zip(boxes["id"], boxes.geometry, strict=True)
    ]
    Path(path).write_text(json.dumps({"type": "FeatureCollection", "features": features}))


def read_rows(batch: Path, item_ids: set[str]) -> tuple[list[tuple], set[str]]:
    """The box rows of ``batch/out/part_*.csv`` of known items (repeats once) and the ids with any row."""
    rows, seen = [], set()
    for path in sorted((batch / "out").glob("part_*.csv")):
        for line in csv.reader(path.open()):
            line = [c.strip() for c in line]
            if not line or line[0] not in item_ids:
                continue
            seen.add(line[0])
            if len(line) == 2 and line[1] == "none":
                continue
            if len(line) != 5:
                raise ValueError(f"{path}: expected id,x0,y0,x1,y1 or id,none, got {line}")
            row = (line[0], *map(float, line[1:5]))
            if row not in rows:
                rows.append(row)
    return rows, seen


def main(raw: Path, batch: Path, boxes_csv: Path | None) -> None:
    items = json.loads((batch / "items.json").read_text())
    rows, seen = read_rows(batch, {i["id"] for i in items})
    trees = read_hot(raw / "labels.parquet", raw / "tiles.parquet").trees
    drawn = read_relabeled_boxes(boxes_csv) if boxes_csv else {}
    out = merge_unmapped(items, rows, trees, drawn)
    write_unmapped(out, batch / "unmapped.geojson")
    a = out.attrs
    print(
        f"kept {len(out)}, dropped over trees {a['dropped_over_trees']}, "
        f"over drawn boxes {a['dropped_over_drawn']}, "
        f"empty {a['dropped_empty']}, items missing {len(items) - len(seen)}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
