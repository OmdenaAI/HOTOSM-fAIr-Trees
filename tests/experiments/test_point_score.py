import numpy as np
import pytest

pytest.importorskip("scipy")

from affine import Affine  # noqa: E402

from experiments.point_score import (  # noqa: E402
    compare_point_scores,
    load_test_points,
    match_points,
    points_px,
    score_unit,
)
from fair_trees.decode import Detections  # noqa: E402
from fair_trees.evaluate import EvalUnit  # noqa: E402
from fair_trees.georef import ORIGIN_SHIFT  # noqa: E402
from fair_trees.preprocess import Mosaic  # noqa: E402

RES = 0.1
ORIGIN = (1_000_000.0, 500_000.0)  # mosaic top-left in EPSG:3857


def _lonlat(mx, my):
    lon = mx / ORIGIN_SHIFT * 180
    lat = np.degrees(2 * np.arctan(np.exp(my / ORIGIN_SHIFT * np.pi)) - np.pi / 2)
    return [lon, lat]


def _unit(ignore=None, valid=None):
    valid = np.ones((100, 100), bool) if valid is None else valid
    mosaic = Mosaic(
        np.zeros((100, 100, 3), np.uint8),
        valid,
        Affine(RES, 0, ORIGIN[0], 0, -RES, ORIGIN[1]),
        20,
        RES,
    )
    return EvalUnit("u", mosaic, np.zeros((0, 4), np.float32), ignore)


def _point(col, row):
    return _lonlat(ORIGIN[0] + col * RES, ORIGIN[1] - row * RES)


def _dets(boxes, scores):
    return Detections(np.array(boxes, np.float32).reshape(-1, 4), np.array(scores, np.float32))


def test_points_px_maps_lonlat_to_mosaic_pixels():
    px = points_px(np.array([_point(30.5, 12.25)]), Affine(RES, 0, ORIGIN[0], 0, -RES, ORIGIN[1]))
    np.testing.assert_allclose(px, [[30.5, 12.25]], atol=1e-4)


def test_match_points_is_one_to_one():
    pts = np.array([[10.0, 10.0]])
    assert match_points(np.array([[5, 5, 15, 15], [6, 6, 14, 14]]), np.array([0.9, 0.8]), pts) == (1, 1, 0)
    two = np.array([[10.0, 10.0], [12.0, 12.0]])
    assert match_points(np.array([[5, 5, 15, 15]]), np.array([0.9]), two) == (1, 0, 1)
    assert match_points(np.zeros((0, 4)), np.zeros(0), two) == (0, 0, 2)


def test_score_unit_masked_drops_ignored_detections_and_points():
    ignore = np.zeros((100, 100), bool)
    ignore[50:60, 50:60] = True
    u = _unit(ignore)
    pts = np.array([_point(20, 20), _point(55, 55)])
    dets = _dets([[15, 15, 25, 25], [50, 50, 60, 60]], [0.9, 0.8])
    assert score_unit(dets, u, pts, masked=False) == {"tp": 2, "fp": 0, "fn": 0}
    stray = _dets([[15, 15, 25, 25], [50, 50, 60, 60]], [0.9, 0.8])
    assert score_unit(stray, u, pts[:1], masked=False) == {"tp": 1, "fp": 1, "fn": 0}
    assert score_unit(stray, u, pts[:1], masked=True) == {"tp": 1, "fp": 0, "fn": 0}
    assert score_unit(dets, u, pts, masked=True) == {"tp": 1, "fp": 0, "fn": 0}


def test_score_unit_skips_points_on_nodata():
    valid = np.ones((100, 100), bool)
    valid[:, 50:] = False
    u = _unit(valid=valid)
    pts = np.array([_point(20, 20), _point(70, 20), _point(500, 500)])
    assert score_unit(_dets([], []), u, pts, masked=False) == {"tp": 0, "fp": 0, "fn": 1}


def test_compare_point_scores_pairs_units():
    units = {"a": [8, 2, 2], "b": [5, 5, 5], "c": [9, 1, 1]}
    s = {"before": {"units": units}, "after": {"units": units}}
    out = compare_point_scores(s, s, n_boot=200)
    for stage in ("before", "after"):
        assert out[stage]["delta"] == 0
        lo, hi = out[stage]["ci95"]
        assert lo <= 0 <= hi


def test_test_points_keeps_test_trees_and_relabeled_boxes(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point

    labels = gpd.GeoDataFrame(
        {
            "class": ["tree", "tree", "tree", "tree_group", "tree"],
            "osm_id": [1, 2, 3, 4, 5],
            "split": ["test", "test", "test", "test", "train"],
        },
        geometry=[Point(i, i) for i in range(5)],
        crs="EPSG:4326",
    )
    labels.to_parquet(tmp_path / "labels.parquet")
    csv = tmp_path / "r.csv"
    csv.write_text("osm_id,status,west,south,east,north\n1,box,0,0,1,1\n2,not_a_tree,,,,\n")
    before, after = load_test_points(tmp_path, csv)
    assert before.tolist() == [[0, 0], [1, 1], [2, 2]]
    assert after.tolist() == [[0, 0]]
    assert load_test_points(tmp_path, None)[1] is None
