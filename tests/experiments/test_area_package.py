import io
import json
import urllib.error

import numpy as np
import pyarrow.parquet as pq
import pytest
import shapely
from PIL import Image
from shapely.geometry import mapping, shape

from experiments.areas.package import AREAS, AreaSpec, aoi_tiles, package_area, pick_tile
from experiments.areas.sources import oam_images, osm_trees, tm_aoi, tms_url
from experiments.converters.hot import SPLITS, convert
from experiments.label_study.hot import read_hot
from fair_trees.georef import parse_oam_name, tile_bounds_4326

AOI_BOX = (39.300, -5.730, 39.3068, -5.7232)  # about 20 x 20 z20 tiles
UUID = "https://oin-hotosm.s3.amazonaws.com/folder1/0/file1.tif"


def rgba_png(valid_cols: int) -> bytes:
    arr = np.zeros((256, 256, 4), np.uint8)
    arr[:, :valid_cols] = (90, 120, 60, 255)
    out = io.BytesIO()
    Image.fromarray(arr, "RGBA").save(out, format="PNG")
    return out.getvalue()


def test_pick_tile_prefers_most_valid_and_keeps_alpha():
    half = rgba_png(valid_cols=128)
    full = rgba_png(valid_cols=256)
    img, share = pick_tile([half, None, full])
    assert share == 1.0 and img == full
    img, share = pick_tile([half])
    assert share == 0.5 and Image.open(io.BytesIO(img)).mode == "RGBA"
    assert pick_tile([rgba_png(valid_cols=32)]) is None  # 0.125 < 0.25
    assert pick_tile([None]) is None


def test_pick_tile_counts_black_rgb_as_nodata():
    arr = np.zeros((256, 256, 4), np.uint8)
    arr[..., 3] = 255
    arr[:, :64, :3] = 50  # a quarter valid, the rest opaque black
    out = io.BytesIO()
    Image.fromarray(arr, "RGBA").save(out, format="PNG")
    assert pick_tile([out.getvalue()])[1] == 0.25


def test_aoi_tiles_cover_the_aoi():
    x0, y0 = 39.30, -5.73
    half = 50 / 111_320  # a 100 m square, in degrees
    aoi = shapely.box(x0, y0, x0 + 2 * half, y0 + 2 * half)
    tiles = aoi_tiles(aoi)
    assert 9 <= len(tiles) <= 16 and all(z == 20 for _, _, z in tiles)
    for x, y, z in tiles:
        assert shapely.box(*tile_bounds_4326(x, y, z)).intersects(aoi)
    xs, ys = {x for x, _, _ in tiles}, {y for _, y, _ in tiles}
    assert len(tiles) == len(xs) * len(ys)  # a full grid, no gaps


def test_tms_url_from_uuid():
    assert tms_url({"uuid": UUID}) == "https://tiles.openaerialmap.org/folder1/0/file1/{z}/{x}/{y}.png"


def test_sources_parse_responses():
    geom = mapping(shapely.box(*AOI_BOX))

    def fetch(url, data=None):
        if "queries/aoi" in url:
            assert "/projects/7/" in url
            return json.dumps(geom).encode()
        if "api.openaerialmap.org/meta" in url:
            assert "bbox=1.0,2.0,3.0,4.0" in url
            return json.dumps({"results": [{"_id": "a"}]}).encode()
        assert url.startswith("https://overpass-api.de/api/interpreter") and data
        way = [(0, 0), (0, 0.001), (0.001, 0.001), (0, 0)]
        elements = [
            {"type": "node", "id": 5, "lon": 39.303, "lat": -5.727, "tags": {"natural": "tree"}},
            {"type": "node", "id": 6, "lon": 40.0, "lat": -5.727, "tags": {"natural": "tree"}},  # outside
            {
                "type": "way",
                "id": 9,
                "tags": {"natural": "tree_group"},
                "geometry": [{"lon": 39.301 + x, "lat": -5.729 + y} for x, y in way],
            },
        ]
        return json.dumps({"osm3s": {"timestamp_osm_base": "T"}, "elements": elements}).encode()

    aoi = tm_aoi(7, fetch)
    assert aoi.equals(shapely.box(*AOI_BOX))
    assert oam_images((1.0, 2.0, 3.0, 4.0), fetch) == [{"_id": "a"}]
    trees, groups, stamp = osm_trees(aoi, fetch)
    assert stamp == "T"
    assert trees["osm_id"].tolist() == [5] and json.loads(trees["tags"][0]) == {"natural": "tree"}
    assert groups["osm_id"].tolist() == [9] and groups.geometry[0].geom_type == "Polygon"


def _spec():
    return AreaSpec("fake", "EPSG:32737", (1,), ("img1",), (39.2, -5.8, 39.4, -5.6), None)


def _fake_fetch(extra_trees=()):
    aoi = shapely.box(*AOI_BOX)
    footprint = mapping(shapely.box(39.2, -5.8, 39.4, -5.6))
    tiles = aoi_tiles(aoi)
    missing_x = min(x for x, _, _ in tiles) + 1  # imagery is absent from the second column
    image = rgba_png(256)
    elements = []
    for i, (x, y, z) in enumerate(tiles):
        w, s, e, n = tile_bounds_4326(x, y, z)
        tags = {"natural": "tree", "diameter_crown": "4"}
        elements.append({"type": "node", "id": 100 + i, "lon": (w + e) / 2, "lat": (s + n) / 2, "tags": tags})
    for osm_id, lon, lat in extra_trees:
        elements.append(
            {
                "type": "node",
                "id": osm_id,
                "lon": lon,
                "lat": lat,
                "tags": {"natural": "tree", "diameter_crown": "4"},
            }
        )
    elements.append({"type": "node", "id": 7, "lon": 41.0, "lat": -5.7, "tags": {"natural": "tree"}})

    def fetch(url, data=None):
        if "queries/aoi" in url:
            return json.dumps(mapping(aoi)).encode()
        if "api.openaerialmap.org" in url:
            result = {"_id": "img1", "uuid": UUID, "geojson": footprint, "acquisition_start": "2022-11-02"}
            return json.dumps({"results": [result]}).encode()
        if "tiles.openaerialmap.org" in url:
            assert "/folder1/0/file1/20/" in url
            if int(url.split("/")[-2]) == missing_x:
                raise urllib.error.HTTPError(url, 404, "nope", {}, None)
            return image
        return json.dumps({"osm3s": {"timestamp_osm_base": "T"}, "elements": elements}).encode()

    return fetch, len(tiles), missing_x


def test_package_round_trips_through_read_hot(tmp_path):
    fetch, _, _ = _fake_fetch()
    stats = package_area(_spec(), tmp_path, fetch=fetch)
    data = read_hot(tmp_path / "labels.parquet", tmp_path / "tiles.parquet")
    assert set(data.tiles["split"]) <= {"train", "validation", "test", "drop"}
    assert len(data.trees) == stats["trees"] and data.trees["osm_id"].is_unique
    assert stats["trees_without_imagery"] > 0  # the second column has no imagery
    assert stats["trees"] + stats["trees_without_imagery"] > 300  # every fake tree centre inside the AOI
    assert stats["tiles_skipped_nodata"] > 0
    assert stats["tiles_skipped_nodata"] + len(data.tiles) == len(aoi_tiles(shapely.box(*AOI_BOX)))
    assert stats["image_ids"] == ["img1"] and stats["osm_timestamp"] == "T"
    for split in ("train", "validation", "test", "drop"):
        ids = set(pq.read_table(tmp_path / f"data/{split}.parquet")["tile_id"].to_pylist())
        assert ids == set(data.tiles.query("split == @split")["tile_id"])
        assert stats["tiles"][split] == len(ids)
    assert json.loads((tmp_path / "package.json").read_text())["trees"] == stats["trees"]


def _drop_tile_edge_point(data):
    """A point 0.5 m inside a drop tile, by its east edge when the tile there is train or validation."""
    split = dict(zip(data.tiles["tile_id"], data.tiles["split"], strict=True))
    for tile_id in sorted(t for t, s in split.items() if s == "drop"):
        x, y, z = parse_oam_name(f"{tile_id}.png")
        if split.get(f"OAM-{x + 1}-{y}-{z}") in ("train", "validation"):
            west, south, east, north = tile_bounds_4326(x, y, z)
            return east - 0.5 / 111_320, (south + north) / 2
    raise AssertionError("no drop tile next to a train or validation tile")


def test_package_marks_trees_on_dropped_tiles(tmp_path):
    fetch, _, _ = _fake_fetch()
    package_area(_spec(), tmp_path / "first", fetch=fetch)
    lon, lat = _drop_tile_edge_point(
        read_hot(tmp_path / "first/labels.parquet", tmp_path / "first/tiles.parquet")
    )

    fetch, _, _ = _fake_fetch(extra_trees=[(999_999, lon, lat)])
    package_area(_spec(), tmp_path / "pkg", fetch=fetch)
    data = read_hot(tmp_path / "pkg/labels.parquet", tmp_path / "pkg/tiles.parquet")
    assert data.trees.set_index("osm_id").loc[999_999, "split"] == "drop"
    assert set(data.tiles["split"]) >= {"train", "test", "drop"}
    drop_ids = set(data.tiles.query("split == 'drop'")["tile_id"])
    assert set(pq.read_table(tmp_path / "pkg/data/drop.parquet")["tile_id"].to_pylist()) == drop_ids

    def images(split):
        table = pq.read_table(tmp_path / "pkg/data" / f"{split}.parquet").to_pylist()
        return [(r["tile_id"], r["image"]["bytes"]) for r in table]

    stats = convert(data, images, tmp_path / "regions", splits=SPLITS)
    assert stats["boxes"] == data.trees["split"].isin(["train", "validation"]).sum()
    point = shapely.Point(lon, lat)
    ignored, labelled = [], []
    for region in (tmp_path / "regions").glob("*/"):
        if region.is_dir():
            for name, found in (("ignore", ignored), ("labels", labelled)):
                features = json.loads((region / f"{name}.geojson").read_text())["features"]
                found += [
                    f["properties"] for f in features if shape(f["geometry"]).buffer(1e-9).contains(point)
                ]
    assert {"reason": "other_split"} in ignored
    assert labelled == []  # on no region's labels, not even of the neighbouring tile


def test_package_fails_on_a_server_error_but_skips_missing_tiles(tmp_path):
    fetch, _, _ = _fake_fetch()

    def flaky(url, data=None):
        if "tiles.openaerialmap.org" in url:
            raise urllib.error.HTTPError(url, 500, "boom", {}, None)
        return fetch(url, data)

    with pytest.raises(urllib.error.HTTPError):
        package_area(_spec(), tmp_path / "flaky", fetch=flaky)
    stats = package_area(_spec(), tmp_path / "ok", fetch=fetch)  # 404s in the fake: skipped, not an error
    assert stats["tiles_skipped_nodata"] > 0


def test_areas_match_the_plan():
    assert AREAS["nungwi"].oam_ids == ("5b1023762b6a08001185f393",) and AREAS["nungwi"].tm_projects == (9588,)
    assert AREAS["kakuma"].acquired == "2022-11" and AREAS["kakuma"].oam_ids == ()
    assert AREAS["chattogram"].tm_projects == () and AREAS["chattogram"].utm == "EPSG:32646"
    with pytest.raises(KeyError):
        AREAS["nowhere"]
