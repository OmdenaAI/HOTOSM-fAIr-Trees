import json

import geopandas as gpd
import numpy as np
import pytest
import shapely
from PIL import Image

from experiments.areas.package import package_area
from experiments.converters.hot import RelabeledBox, read_unmapped
from experiments.label_study.hot import read_hot
from experiments.relabel import build_unmapped
from experiments.relabel.build_unmapped import green_share
from experiments.relabel.merge_unmapped import merge_unmapped, write_unmapped
from fair_trees.georef import tile_bounds_4326
from tests.experiments.test_area_package import _fake_fetch, _spec

TILE = ("OAM-100-200-20", 100, 200, 20)
ITEMS = [{"id": "u_0", "tile_id": TILE[0], "x": TILE[1], "y": TILE[2], "z": TILE[3]}]


def tile_px_to_lonlat(px, py, x=100, y=200, z=20):
    west, south, east, north = tile_bounds_4326(x, y, z)
    return west + (east - west) * px / 256, north - (north - south) * py / 256


def trees_at(*points):
    return gpd.GeoDataFrame(
        {"osm_id": range(len(points))}, geometry=[shapely.Point(*p) for p in points], crs="EPSG:4326"
    )


def test_green_share_counts_vegetation_only():
    green = np.zeros((4, 4, 4), np.uint8)
    green[..., 1], green[..., 3] = 255, 255
    assert green_share(green) == 1.0
    roof = np.full((4, 4, 4), 128, np.uint8)
    assert green_share(roof) == 0.0
    half = green.copy()
    half[:2, :, 3] = 0  # transparent pixels are not valid pixels
    half[:2, :, 1] = 0
    assert green_share(half) == 1.0
    assert green_share(np.zeros((4, 4, 4), np.uint8)) == 0.0  # nothing valid


def test_merge_unmapped_drops_boxes_over_mapped_trees():
    rows = [("u_0", 10, 10, 40, 40), ("u_0", 100, 100, 140, 140)]
    out = merge_unmapped(ITEMS, rows, trees_at(tile_px_to_lonlat(20, 20)), drawn={})
    assert len(out) == 1 and out.attrs["dropped_over_trees"] == 1
    assert out.geometry.iloc[0].contains(shapely.Point(*tile_px_to_lonlat(120, 120)))


def test_merge_unmapped_drops_boxes_over_drawn_crowns():
    west, south = tile_px_to_lonlat(10, 50)
    east, north = tile_px_to_lonlat(50, 10)
    drawn = {1: RelabeledBox("box", (west, south, east, north)), 2: RelabeledBox("cant_tell", None)}
    rows = [("u_0", 12, 12, 48, 48), ("u_0", 40, 40, 60, 60), ("u_0", 100, 100, 140, 140)]
    out = merge_unmapped(ITEMS, rows, trees_at(), drawn)
    assert len(out) == 2 and out.attrs["dropped_over_drawn"] == 1


def test_merge_unmapped_tile_px_to_lonlat():
    out = merge_unmapped(ITEMS, [("u_0", 0, 0, 256, 256)], trees_at(), drawn={})
    assert out.crs == "EPSG:4326"
    assert out.geometry.iloc[0].bounds == pytest.approx(tile_bounds_4326(100, 200, 20), abs=1e-9)


def test_unmapped_geojson_round_trips_through_read_unmapped(tmp_path):
    out = merge_unmapped(ITEMS, [("u_0", 10, 10, 40, 40), ("u_0", 100, 100, 140, 140)], trees_at(), drawn={})
    write_unmapped(out, tmp_path / "unmapped.geojson")
    back = read_unmapped(tmp_path / "unmapped.geojson")
    assert len(back) == 2 and back.geometry.iloc[0].bounds == pytest.approx(out.geometry.iloc[0].bounds)


def test_build_unmapped_sheets_and_skips_bare_tiles(tmp_path, monkeypatch):
    fetch, _, _ = _fake_fetch()
    raw = tmp_path / "pkg"
    package_area(_spec(), raw, fetch=fetch)
    n_tiles = len(read_hot(raw / "labels.parquet", raw / "tiles.parquet").tiles)
    calls = []

    def first_tile_bare(rgb):
        calls.append(1)
        return 0.0 if len(calls) == 1 else 0.5

    monkeypatch.setattr(build_unmapped, "green_share", first_tile_bare)
    n = build_unmapped.build(raw, tmp_path / "batch", "u")
    items = json.loads((tmp_path / "batch/items.json").read_text())
    skipped = json.loads((tmp_path / "batch/skipped.json").read_text())
    assert n == len(items) == n_tiles - 1 and len(skipped) == 1
    assert set(items[0]) == {"id", "tile_id", "x", "y", "z"} and items[0]["id"] == "u_00000"
    sheets = sorted((tmp_path / "batch/sheets").glob("*.png"))
    assert len(sheets) == -(-len(items) // 4)
    assert Image.open(sheets[0]).size == (1034, 1034)
    assert (tmp_path / "batch/ids_by_sheet.txt").read_text().startswith("s0000: u_00000 u_00001")
