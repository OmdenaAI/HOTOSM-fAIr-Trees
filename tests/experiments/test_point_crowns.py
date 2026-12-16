import json

import geopandas as gpd
import numpy as np
import pytest
import shapely

from experiments import point_crowns as pc
from experiments.converters.hot import RelabeledBox, read_relabeled_boxes, read_unmapped
from fair_trees.dataset import load_regions
from fair_trees.decode import Detections
from fair_trees.georef import mosaic_px_to_4326_rings
from fair_trees.params import InferenceParams
from fair_trees.preprocess import mosaic_chips


def test_box_size_is_mean_of_width_and_height():
    assert pc.box_size_m(np.array([[0, 0, 4, 6], [1, 1, 2, 2]], float)).tolist() == [5.0, 1.0]


def test_match_crowns_one_to_one_by_score():
    points = np.array([[5.0, 5.0], [50.0, 50.0]])
    boxes = np.array([[0, 0, 10, 10], [2, 2, 8, 8], [45, 45, 55, 55]], float)
    # both of the first two cover point 0: the higher score wins, the other stays unused
    assert pc.match_crowns(points, boxes, np.array([0.3, 0.9, 0.5])).tolist() == [1, 2]


def test_match_crowns_skips_boxes_over_two_points():
    points = np.array([[2.0, 2.0], [8.0, 8.0]])
    boxes = np.array([[0, 0, 10, 10]], float)
    assert pc.match_crowns(points, boxes, np.array([0.9])).tolist() == [-1, -1]


def test_match_crowns_empty_inputs():
    assert pc.match_crowns(np.zeros((2, 2)), np.zeros((0, 4)), np.zeros(0)).tolist() == [-1, -1]
    assert pc.match_crowns(np.zeros((0, 2)), np.zeros((1, 4)), np.ones(1)).tolist() == []


def test_area_median_clamps():
    assert pc.area_median_m(np.full(30, 12.0)) == (9.0, False)
    assert pc.area_median_m(np.full(30, 2.0)) == (3.0, False)
    assert pc.area_median_m(np.r_[np.full(15, 5.0), np.full(16, 7.0)]) == (7.0, False)


def test_area_median_falls_back_below_min_matches():
    assert pc.area_median_m(np.full(29, 6.0)) == (4.0, True)


def test_crown_boxes_median_and_pertree():
    points = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    boxes = np.array([[17, 16, 25, 24], [28, 28, 40, 40]], float)  # sizes 8.0 and 12.0
    matched = np.array([-1, 0, 1])
    med = pc.crown_boxes(points, matched, boxes, 6.0, "median")
    assert med.tolist() == [[7, 7, 13, 13], [17, 17, 23, 23], [27, 27, 33, 33]]
    per = pc.crown_boxes(points, matched, boxes, 6.0, "pertree")
    # point 1 keeps its 8 m box; point 2's 12 m box is outside 3-9 m, so it gets the median square
    assert per.tolist() == [[7, 7, 13, 13], [17, 16, 25, 24], [27, 27, 33, 33]]
    with pytest.raises(ValueError, match="approach"):
        pc.crown_boxes(points, matched, boxes, 6.0, "other")


def test_unmapped_mask_needs_score_and_no_overlap():
    boxes = np.array([[0, 0, 5, 5], [10, 10, 15, 15], [20, 20, 25, 25], [5, 0, 9, 5]], float)
    labels = np.array([[1, 1, 5, 3]], float)
    # on a label; free; free but below 0.1; touching the label only at an edge (no positive overlap: free)
    got = pc.unmapped_mask(boxes, np.array([0.5, 0.5, 0.05, 0.5]), labels)
    assert got.tolist() == [False, True, False, True]


# --- build_crowns / write_crowns: fixtures in Nungwi's UTM zone, converted to EPSG:4326 as the inputs are


UTM = "EPSG:32737"
X0, Y0 = 500000.0, 9360000.0


def _square(x, y, side):
    return shapely.box(x - side / 2, y - side / 2, x + side / 2, y + side / 2)


def _points(rows):
    """rows: (osm_id, split, x, y) in UTM."""
    return gpd.GeoDataFrame(
        {"osm_id": [r[0] for r in rows], "split": [r[1] for r in rows]},
        geometry=[shapely.Point(r[2], r[3]) for r in rows],
        crs=UTM,
    ).to_crs(4326)


def _dets(rows):
    """rows: (split, x, y, side, score) in UTM."""
    return gpd.GeoDataFrame(
        {"score": [r[4] for r in rows], "split": [r[0] for r in rows]},
        geometry=[_square(r[1], r[2], r[3]) for r in rows],
        crs=UTM,
    ).to_crs(4326)


def _base():
    """30 train points under 6 m detections and 5 val points under 8 m ones."""
    pts = [(i, "train", X0 + 20 * i, Y0) for i in range(30)]
    pts += [(100 + i, "validation", X0 + 20 * i, Y0 + 100) for i in range(5)]
    dets = [("train", X0 + 20 * i, Y0, 6.0, 0.5) for i in range(30)]
    dets += [("val", X0 + 20 * i, Y0 + 100, 8.0, 0.5) for i in range(5)]
    return pts, dets


def _utm_boxes(records):
    geoms = [shapely.box(r.west, r.south, r.east, r.north) for r in records.itertuples()]
    return np.array([g.bounds for g in gpd.GeoSeries(geoms, crs=4326).to_crs(UTM)])


def test_build_crowns_median_from_train_only():
    pts, dets = _base()
    results, stats = pc.build_crowns(_points(pts), _dets(dets), UTM)
    assert stats["median_m"] == pytest.approx(6.0, abs=0.01) and stats["fallback"] is False
    assert stats["matched"] == {"train": 30, "validation": 5}
    records, _ = results["median"]
    assert list(records.columns) == ["osm_id", "status", "west", "south", "east", "north"]
    assert (records["status"] == "box").all() and len(records) == 35
    got = _utm_boxes(records)
    xy = np.array([(p[2], p[3]) for p in pts])
    want = np.concatenate([xy - 3, xy + 3], axis=1)
    np.testing.assert_allclose(got, want, atol=0.01)


def test_build_crowns_ignores_test_points_for_the_median():
    pts, dets = _base()
    pts.append((999, "test", X0 - 200, Y0))
    dets.append(("train", X0 - 200, Y0, 9.0, 0.9))
    results, stats = pc.build_crowns(_points(pts), _dets(dets), UTM)
    assert stats["median_m"] == pytest.approx(6.0, abs=0.01)
    for approach in pc.APPROACHES:
        records, _ = results[approach]
        box = _utm_boxes(records[records["osm_id"] == 999])[0]
        np.testing.assert_allclose(box, [X0 - 203, Y0 - 3, X0 - 197, Y0 + 3], atol=0.01)


def test_build_crowns_pertree_keeps_val_boxes():
    pts, dets = _base()
    det_gdf = _dets(dets)
    results, stats = pc.build_crowns(_points(pts), det_gdf, UTM)
    records, _ = results["pertree"]
    val = records[records["osm_id"] >= 100].reset_index(drop=True)
    want = np.array([g.bounds for g in det_gdf.geometry[30:]])
    np.testing.assert_allclose(val[["west", "south", "east", "north"]].to_numpy(), want, rtol=0, atol=1e-12)
    assert stats["pertree"]["pertree_boxes_kept"] == {"train": 30, "validation": 5}
    assert stats["pertree"]["pertree_rejected_size"] == 0


def test_build_crowns_sizing_uses_score_0_2():
    pts, dets = _base()
    pts.append((50, "train", X0 + 2000, Y0))
    dets.append(("train", X0 + 2000, Y0, 8.0, 0.15))
    results, stats = pc.build_crowns(_points(pts), _dets(dets), UTM)
    assert stats["matched"]["train"] == 30
    records, unmapped = results["pertree"]
    box = _utm_boxes(records[records["osm_id"] == 50])[0]
    np.testing.assert_allclose(box, [X0 + 1997, Y0 - 3, X0 + 2003, Y0 + 3], atol=0.01)
    assert len(unmapped) == 0  # the 0.15 detection overlaps that point's median square


def test_build_crowns_unmapped_skips_detections_on_labels():
    pts, dets = _base()
    pts.append((60, "train", X0 + 3000, Y0))
    dets.append(("train", X0 + 3000, Y0, 12.0, 0.6))  # matched, but outside 3-9 m
    dets.append(("train", X0 + 4000, Y0, 5.0, 0.12))  # free: unmapped
    dets.append(("val", X0 + 5000, Y0, 5.0, 0.08))  # free but below 0.1
    results, stats = pc.build_crowns(_points(pts), _dets(dets), UTM)
    assert stats["pertree"]["pertree_rejected_size"] == 1
    records, _ = results["pertree"]
    box = _utm_boxes(records[records["osm_id"] == 60])[0]
    np.testing.assert_allclose(box, [X0 + 2997, Y0 - 3, X0 + 3003, Y0 + 3], atol=0.01)
    for approach in pc.APPROACHES:
        _, unmapped = results[approach]
        assert len(unmapped) == 1 and stats[approach]["unmapped"] == 1
        centre = gpd.GeoSeries(unmapped.geometry, crs=4326).to_crs(UTM).centroid.iloc[0]
        assert centre.x == pytest.approx(X0 + 4000, abs=0.01)


def test_build_crowns_skips_multi_point_boxes_and_counts_detections():
    pts, dets = _base()
    pts += [(70, "train", X0 + 6000, Y0), (71, "validation", X0 + 6002, Y0)]
    dets.append(("train", X0 + 6001, Y0, 8.0, 0.9))
    _, stats = pc.build_crowns(_points(pts), _dets(dets), UTM)
    assert stats["skipped_multi_point_boxes"] == 1
    assert stats["matched"] == {"train": 30, "validation": 5}
    assert stats["detections"] == 36 and stats["sizing_detections"] == 36
    assert stats["points"] == {"train": 31, "validation": 6}


def test_build_crowns_box_over_a_train_and_a_test_point_sizes_neither():
    pts, dets = _base()
    pts += [(80, "train", X0 + 7000, Y0), (81, "test", X0 + 7002, Y0)]
    dets.append(("train", X0 + 7001, Y0, 8.0, 0.9))
    _, stats = pc.build_crowns(_points(pts), _dets(dets), UTM)
    assert stats["matched"]["train"] == 30
    assert stats["skipped_multi_point_boxes"] == 1


def test_write_crowns_round_trips_through_the_converter_readers(tmp_path):
    pts, dets = _base()
    pts.append((999, "drop", X0 - 500, Y0))
    dets.append(("train", X0 + 4000, Y0, 5.0, 0.3))
    results, stats = pc.build_crowns(_points(pts), _dets(dets), UTM)
    written = pc.write_crowns(tmp_path, results, stats)
    assert sorted(p.name for p in written) == [
        "crowns_median.csv",
        "crowns_median_unmapped.geojson",
        "crowns_pertree.csv",
        "crowns_pertree_unmapped.geojson",
        "crowns_stats.json",
    ]
    boxes = read_relabeled_boxes(tmp_path / "crowns_pertree.csv")
    assert set(boxes) == {p[0] for p in pts}
    assert all(isinstance(b, RelabeledBox) and b.status == "box" for b in boxes.values())
    assert (
        len(read_unmapped(tmp_path / "crowns_pertree_unmapped.geojson")) == stats["pertree"]["unmapped"] == 1
    )
    assert json.loads((tmp_path / "crowns_stats.json").read_text()) == stats
    with pytest.raises(FileExistsError):
        pc.write_crowns(tmp_path, results, stats)


# --- detect_regions / run_point_crowns

PARAMS = InferenceParams(window_m=60.0, confidence_threshold=0.1)
STUB_BOX = (10.0, 20.0, 40.0, 50.0)


def _stub_predictions(monkeypatch):
    det = Detections(np.asarray([STUB_BOX], np.float32), np.asarray([0.7], np.float32))
    monkeypatch.setattr(pc, "predict_mosaic", lambda run_fn, mosaic, params: det)


def test_detect_regions_covers_train_and_val_only(monkeypatch, write_region, tmp_path):
    root = tmp_path / "area"
    write_region("t", tiles=((0, 0),), root=root, split="train")
    write_region("v", tiles=((4, 0),), root=root, split="val")
    write_region("x", tiles=((8, 0),), root=root, split="test")
    _stub_predictions(monkeypatch)

    got = pc.detect_regions(root, run_fn=None, params=PARAMS)

    assert sorted(got["region"]) == ["t", "v"]
    assert set(got["split"]) == {"train", "val"}
    assert got["score"].tolist() == pytest.approx([0.7, 0.7])
    assert got.crs.to_epsg() == 4326
    for region_id, geom in zip(got["region"], got.geometry, strict=True):
        region = next(r for r in load_regions(root) if r.id == region_id)
        mosaic = mosaic_chips(region.chips[20], use_sidecar=False)[0]
        ring = np.array(mosaic_px_to_4326_rings(np.array([STUB_BOX]), mosaic)[0])
        want = (ring[:, 0].min(), ring[:, 1].min(), ring[:, 0].max(), ring[:, 1].max())
        np.testing.assert_allclose(geom.bounds, want, rtol=0, atol=1e-12)


def test_run_point_crowns_writes_all_files(monkeypatch, tmp_path):
    pts, dets = _base()
    trees = _points(pts)

    class _Hot:
        pass

    hot = _Hot()
    hot.trees = trees.assign(diameter_m=np.nan)
    seen = {}

    def fake_read_hot(labels, tiles):
        seen["paths"] = (labels, tiles)
        return hot

    def fake_detect(root, run_fn, params, **kw):
        seen["params"] = params
        return _dets(dets).assign(region="r")

    monkeypatch.setattr(pc, "read_hot", fake_read_hot)
    monkeypatch.setattr(pc, "detect_regions", fake_detect)
    out = tmp_path / "out"

    stats = pc.run_point_crowns("nungwi", tmp_path / "data", tmp_path / "pkg", None, out)

    assert seen["paths"] == (tmp_path / "pkg" / "labels.parquet", tmp_path / "pkg" / "tiles.parquet")
    assert seen["params"] == InferenceParams(window_m=60.0, confidence_threshold=pc.IGNORE_SCORE)
    assert sorted(p.name for p in out.iterdir()) == [
        "crowns_median.csv",
        "crowns_median_unmapped.geojson",
        "crowns_pertree.csv",
        "crowns_pertree_unmapped.geojson",
        "crowns_stats.json",
    ]
    assert json.loads((out / "crowns_stats.json").read_text()) == stats
    assert stats["matched"] == {"train": 30, "validation": 5}
