"""Package an OSM-mapped OpenAerialMap area into the raw layout of HOT's Freetown dataset.

``labels.parquet`` and ``tiles.parquet`` load with ``experiments.label_study.hot.read_hot``; the tile images
are in ``data/{split}.parquet``. Splits are ``train``, ``validation``, ``test`` and ``drop`` (buffer tiles
the block split removed): ``drop`` tiles and their trees are kept so an annotation pass can still draw the
trees on them, which the converter needs, though it makes no region of them.
"""

import argparse
import io
import json
import logging
import math
import urllib.error
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
import shapely.prepared
from PIL import Image
from shapely.geometry import shape

from experiments.areas.sources import Fetch, http_fetch, oam_images, osm_trees, tm_aoi, tms_url
from experiments.split import block_split
from fair_trees.georef import tile_bounds_4326

logger = logging.getLogger(__name__)

Z = 20
MIN_VALID_SHARE = 0.25
WORKERS = 4
OFF_IMAGE_CODES = (403, 404, 410)  # what a tile server answers for a tile off the image
SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test", "drop": "drop"}
IMAGE_TYPE = pa.struct([("bytes", pa.binary())])


@dataclass(frozen=True)
class AreaSpec:
    name: str
    utm: str
    tm_projects: tuple[int, ...]  # their AOIs are united; empty: the AOI is the footprint of the images
    oam_ids: tuple[str, ...]  # empty: every image in ``oam_bbox`` acquired in ``acquired`` meeting the AOI
    oam_bbox: tuple[float, float, float, float]
    acquired: str | None  # "YYYY-MM" prefix of the acquisition date


AREAS = {
    "nungwi": AreaSpec(
        "nungwi", "EPSG:32737", (9588,), ("5b1023762b6a08001185f393",), (39.26, -5.76, 39.32, -5.70), None
    ),
    "kakuma": AreaSpec(
        "kakuma", "EPSG:32636", (15203, 15208, 15209), (), (34.80, 3.68, 34.90, 3.80), "2022-11"
    ),
    "chattogram": AreaSpec(
        "chattogram", "EPSG:32646", (), ("6a9e95b98cb6541dae9edfbf",), (91.70, 22.20, 91.95, 22.50), None
    ),
}


def _valid_share(png: bytes) -> float:
    rgba = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
    return float(((rgba[..., 3] > 0) & (rgba[..., :3].max(axis=-1) > 0)).mean())


def pick_tile(candidates: Sequence[bytes | None]) -> tuple[bytes, float] | None:
    """The candidate with the largest valid share (alpha > 0 and not RGB (0, 0, 0)) and that share.

    None when there is no candidate or the best share is below 0.25.
    """
    scored = [(_valid_share(c), i) for i, c in enumerate(candidates) if c is not None]
    if not scored:
        return None
    share, best = max(scored, key=lambda s: (s[0], -s[1]))
    return (candidates[best], share) if share >= MIN_VALID_SHARE else None


def aoi_tiles(aoi: shapely.Geometry, z: int = Z) -> list[tuple[int, int, int]]:
    """Every ``z`` tile whose square intersects the AOI, sorted."""
    west, south, east, north = aoi.bounds
    x0, y1, _ = _tile_of(west, south, z)
    x1, y0, _ = _tile_of(east, north, z)
    prepared = shapely.prepared.prep(aoi)
    tiles = [
        (x, y, z)
        for x in range(x0, x1 + 1)
        for y in range(y0, y1 + 1)
        if prepared.intersects(shapely.box(*tile_bounds_4326(x, y, z)))
    ]
    return sorted(tiles)


def _tile_of(lon: float, lat: float, z: int) -> tuple[int, int, int]:
    n = 2**z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1), z


def _select_images(spec: AreaSpec, aoi: shapely.Geometry | None, fetch: Fetch) -> list[dict]:
    images = oam_images(spec.oam_bbox, fetch)
    if spec.oam_ids:
        by_id = {i["_id"]: i for i in images}
        missing = [i for i in spec.oam_ids if i not in by_id]
        if missing:
            raise ValueError(f"{spec.name}: OAM images {missing} not found in {spec.oam_bbox}")
        return [by_id[i] for i in spec.oam_ids]
    month = [i for i in images if str(i.get("acquisition_start", "")).startswith(spec.acquired or "")]
    return [i for i in month if shape(i["geojson"]).intersects(aoi)]


def _fetch_tile(url: str, fetch: Fetch) -> bytes | None:
    try:
        return fetch(url)
    except urllib.error.HTTPError as error:
        if error.code in OFF_IMAGE_CODES:
            return None
        raise  # a server error or timeout is not "no imagery": do not shrink the area quietly


def _best_tile(xyz, candidates: list[tuple[str, str]], fetch: Fetch) -> tuple[bytes, float, str] | None:
    """Fetch from each candidate image (best first), stopping at a full tile; keep ``pick_tile``'s choice."""
    x, y, z = xyz
    got, ids = [], []
    for image_id, template in candidates:
        png = _fetch_tile(template.format(z=z, x=x, y=y), fetch)
        got.append(png)
        ids.append(image_id)
        if png is not None and _valid_share(png) == 1.0:
            break
    picked = pick_tile(got)
    if picked is None:
        return None
    return picked[0], picked[1], ids[got.index(picked[0])]


def _labelled(features: gpd.GeoDataFrame, kind: str, points: gpd.GeoSeries, tiles: gpd.GeoDataFrame):
    """Label rows with the split of the tile under each point; features off every kept tile are left out."""
    under = gpd.GeoDataFrame(geometry=points, crs=features.crs).sjoin(
        tiles[["split", "geometry"]], predicate="intersects"
    )
    split = under[~under.index.duplicated()]["split"]  # a point on a tile edge: the first tile
    rows = features.loc[split.index].assign(**{"class": kind, "split": split})
    return rows[["class", "osm_id", "tags", "split", "geometry"]]


def _write_images(path: Path, tile_ids: list[str], images: list[bytes]) -> None:
    table = pa.table(
        {
            "tile_id": pa.array(tile_ids, pa.string()),
            "image": pa.array([{"bytes": b} for b in images], IMAGE_TYPE),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def package_area(spec: AreaSpec, out_dir: Path, fetch: Fetch = http_fetch) -> dict:
    """Write the area's labels, tiles, tile images and ``package.json`` into ``out_dir``; return the JSON."""
    out_dir = Path(out_dir)
    aoi = shapely.union_all([tm_aoi(p, fetch) for p in spec.tm_projects]) if spec.tm_projects else None
    images = _select_images(spec, aoi, fetch)
    if not images:
        raise ValueError(f"{spec.name}: no OAM image selected")
    if aoi is None:
        aoi = shapely.union_all([shape(i["geojson"]) for i in images])
    # largest overlap with the AOI first
    images.sort(key=lambda i: -shape(i["geojson"]).intersection(aoi).area)
    candidates = [(i["_id"], tms_url(i)) for i in images]

    xyzs = aoi_tiles(aoi)
    with ThreadPoolExecutor(WORKERS) as pool:
        found = list(pool.map(lambda t: _best_tile(t, candidates, fetch), xyzs))
    kept = [(t, f) for t, f in zip(xyzs, found, strict=True) if f is not None]
    skipped = len(xyzs) - len(kept)
    if not kept:
        raise ValueError(f"{spec.name}: no tile with imagery")
    kept_xyz = [t for t, _ in kept]
    sides = block_split(kept_xyz, block_size=8, val_ratio=0.2, test_ratio=0.2, seed=0, z_ref=Z, buffer_m=40.0)
    split_of = [SPLIT_NAMES[s] for s in sides]
    tile_ids = [f"OAM-{x}-{y}-{z}" for x, y, z in kept_xyz]
    tiles = gpd.GeoDataFrame(
        {"tile_id": tile_ids, "split": split_of},
        geometry=[shapely.box(*tile_bounds_4326(*t)) for t in kept_xyz],
        crs="EPSG:4326",
    )

    trees, groups, stamp = osm_trees(aoi, fetch)
    n_trees = len(trees)
    labels = pd.concat(
        [
            _labelled(trees, "tree", trees.geometry, tiles),
            _labelled(groups, "tree_group", groups.representative_point(), tiles),
        ],
        ignore_index=True,
    )
    trees_left_out = n_trees - int((labels["class"] == "tree").sum())

    out_dir.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(out_dir / "labels.parquet")
    tiles.to_parquet(out_dir / "tiles.parquet")
    for name in SPLIT_NAMES.values():
        rows = [i for i, s in enumerate(split_of) if s == name]
        _write_images(
            out_dir / "data" / f"{name}.parquet", [tile_ids[i] for i in rows], [kept[i][1][0] for i in rows]
        )

    stats = {
        "spec": asdict(spec),
        "image_ids": sorted({f[2] for _, f in kept}),
        "osm_timestamp": stamp,
        "tiles": {name: split_of.count(name) for name in SPLIT_NAMES.values()},
        "tiles_skipped_nodata": skipped,
        "trees": int((labels["class"] == "tree").sum()),
        "tree_groups": int((labels["class"] == "tree_group").sum()),
        "trees_without_imagery": trees_left_out,
    }
    (out_dir / "package.json").write_text(json.dumps(stats, indent=2))
    logger.info("packaged %s: %s", spec.name, stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("area", choices=sorted(AREAS))
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    package_area(AREAS[args.area], args.out_dir)


if __name__ == "__main__":
    main()
