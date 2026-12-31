import json
import logging

import numpy as np
import pytest
from pyproj import Transformer

from fair_trees import point_crowns as pc
from fair_trees.dataset import load_fair_dataset, load_regions
from fair_trees.decode import Detections
from fair_trees.params import InferenceParams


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
    assert pc.area_median_m(np.full(9, 6.0)) == (4.0, True)
    assert pc.area_median_m(np.full(10, 6.0)) == (6.0, False)


def test_crown_boxes_keep_matched_boxes_in_range():
    points = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    boxes = np.array([[17, 16, 25, 24], [28, 28, 40, 40]], float)  # sizes 8.0 and 12.0
    got = pc.crown_boxes(points, np.array([-1, 0, 1]), boxes, 6.0)
    # point 0 is unmatched and point 2's 12 m box is outside 3-9 m: both get the median square
    assert got.tolist() == [[7, 7, 13, 13], [17, 16, 25, 24], [27, 27, 33, 33]]


def test_unmapped_mask_needs_score_and_no_overlap():
    boxes = np.array([[0, 0, 5, 5], [10, 10, 15, 15], [20, 20, 25, 25], [5, 0, 9, 5]], float)
    labels = np.array([[1, 1, 5, 3]], float)
    # on a label; free; free but below 0.175; touching the label only at an edge (no positive overlap: free)
    scores = np.array([0.5, 0.175, 0.17, 0.5])
    assert pc.unmapped_mask(boxes, scores, labels).tolist() == [False, True, False, True]
    assert pc.unmapped_mask(boxes, scores, labels, 0.17).tolist() == [False, True, True, True]
    assert pc.unmapped_mask(boxes, scores, labels, 0.3).tolist() == [False, False, False, True]


# --- size_point_labels: fixtures laid out in metres in Nungwi's UTM zone, given in longitude and latitude

UTM = "EPSG:32737"
X0, Y0 = 500000.0, 9360000.0
_TO_4326 = Transformer.from_crs(UTM, 4326, always_xy=True)
_TO_UTM = Transformer.from_crs(4326, UTM, always_xy=True)


def _lonlat(x, y):
    lon, lat = _TO_4326.transform(x, y)
    return [float(lon), float(lat)]


def _tree(x, y, **tags):
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": _lonlat(x, y)},
        "properties": {"natural": "tree", **tags},
    }


def _box_4326(x, y, side):
    """The EPSG:4326 bounds of a ``side`` m square centred on (x, y), as the detection pass gives them."""
    h = side / 2
    lon, lat = _TO_4326.transform([x - h, x + h, x + h, x - h], [y - h, y - h, y + h, y + h])
    return np.array([min(lon), min(lat), max(lon), max(lat)])


def _det(x, y, side, score, split="train"):
    return (_box_4326(x, y, side), score, split)


def _fc(features):
    return {"type": "FeatureCollection", "features": features}


def _utm_bounds(feature):
    ring = np.asarray(feature["geometry"]["coordinates"][0])
    x, y = _TO_UTM.transform(ring[:, 0], ring[:, 1])
    return [min(x), min(y), max(x), max(y)]


def _base():
    """30 train points under 6 m detections and 5 val points under 8 m ones."""
    trees = [_tree(X0 + 20 * i, Y0) for i in range(30)] + [_tree(X0 + 20 * i, Y0 + 100) for i in range(5)]
    dets = [_det(X0 + 20 * i, Y0, 6.0, 0.5) for i in range(30)]
    dets += [_det(X0 + 20 * i, Y0 + 100, 8.0, 0.5, "val") for i in range(5)]
    return trees, dets


def test_size_point_labels_no_detections_uses_fallback():
    trees = [_tree(X0, Y0), _tree(X0 + 50, Y0)]
    sized, ignore, stats = pc.size_point_labels(_fc(trees), [])
    assert stats["fallback"] is True and stats["median_m"] == 4.0 and stats["median_raw_m"] is None
    assert ignore == {"type": "FeatureCollection", "features": []}
    for feature, x in zip(sized["features"], (X0, X0 + 50), strict=True):
        assert feature["geometry"]["type"] == "Polygon"
        assert feature["properties"] == {"natural": "tree"}
        np.testing.assert_allclose(_utm_bounds(feature), [x - 2, Y0 - 2, x + 2, Y0 + 2], atol=0.01)


def test_size_point_labels_keeps_sized_points_and_polygons():
    sized_tree = _tree(X0, Y0, diameter_crown="6")
    ring = [_lonlat(X0 + 100, Y0), _lonlat(X0 + 140, Y0), _lonlat(X0 + 140, Y0 + 40), _lonlat(X0 + 100, Y0)]
    group = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {"natural": "tree_group"},
    }
    labels = _fc([sized_tree, group, _tree(X0 + 300, Y0)])
    before = json.loads(json.dumps(labels))
    sized, _, _ = pc.size_point_labels(labels, [_det(X0, Y0, 5.0, 0.9)])
    assert sized["features"][:2] == before["features"][:2]
    assert sized["features"][2]["geometry"]["type"] == "Polygon"
    assert labels == before  # the input is not changed


def test_size_point_labels_pertree_box_in_range():
    det = _det(X0, Y0, 5.0, 0.9)
    sized, _, stats = pc.size_point_labels(
        _fc([_tree(X0, Y0), _tree(X0 + 100, Y0)]), [det, _det(X0 + 100, Y0, 12.0, 0.9)]
    )
    w, s, e, n = det[0]
    assert sized["features"][0]["geometry"]["coordinates"] == [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
    # the 12 m detection is outside 3-9 m: its point gets the median square (the fallback, below 10 matches)
    np.testing.assert_allclose(
        _utm_bounds(sized["features"][1]), [X0 + 98, Y0 - 2, X0 + 102, Y0 + 2], atol=0.01
    )
    assert (
        stats["pertree_boxes_kept"] == {"train": 1, "val": 0, "test": 0}
        and stats["pertree_rejected_size"] == 1
    )


def test_size_point_labels_ignore_zone():
    dets = [_det(X0, Y0, 5.0, 0.9), _det(X0 + 200, Y0, 5.0, 0.18), _det(X0 + 300, Y0, 5.0, 0.15)]
    _, ignore, stats = pc.size_point_labels(_fc([_tree(X0, Y0)]), dets)
    assert stats["unmapped"] == 1
    (zone,) = ignore["features"]
    assert zone["properties"] == {"score": 0.18}
    w, s, e, n = dets[1][0]
    assert zone["geometry"] == {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


def test_size_point_labels_median_from_train_matches_only():
    trees, dets = _base()
    sized, _, stats = pc.size_point_labels(_fc(trees), dets)
    assert stats["median_m"] == pytest.approx(6.0, abs=0.01) and stats["fallback"] is False
    assert stats["matched"] == {"train": 30, "val": 5, "test": 0}
    assert stats["pertree_boxes_kept"] == {"train": 30, "val": 5, "test": 0}
    val = sized["features"][30]
    np.testing.assert_allclose(_utm_bounds(val), [X0 - 4, Y0 + 96, X0 + 4, Y0 + 104], atol=0.01)


def test_size_point_labels_unmatched_point_gets_the_median_square():
    trees, dets = _base()
    trees.append(_tree(X0 + 2000, Y0))
    dets.append(_det(X0 + 2000, Y0, 8.0, 0.18))  # below the sizing score: it sizes nothing
    sized, ignore, stats = pc.size_point_labels(_fc(trees), dets)
    assert stats["matched"]["train"] == 30 and stats["sizing_detections"] == 35
    np.testing.assert_allclose(
        _utm_bounds(sized["features"][-1]), [X0 + 1997, Y0 - 3, X0 + 2003, Y0 + 3], atol=0.01
    )
    assert ignore["features"] == []  # the 0.18 detection overlaps that point's median square


def test_size_point_labels_box_over_two_points_sizes_neither():
    trees, dets = _base()
    # a sized tree vetoes too: the box covers two trees
    trees += [_tree(X0 + 6000, Y0), _tree(X0 + 6002, Y0, diameter_crown="5")]
    dets.append(_det(X0 + 6001, Y0, 8.0, 0.9))
    sized, _, stats = pc.size_point_labels(_fc(trees), dets)
    assert stats["skipped_multi_point_boxes"] == 1
    assert stats["matched"] == {"train": 30, "val": 5, "test": 0} and stats["detections"] == 36
    np.testing.assert_allclose(
        _utm_bounds(sized["features"][-2]), [X0 + 5997, Y0 - 3, X0 + 6003, Y0 + 3], atol=0.01
    )


def test_size_point_labels_stats_keys():
    _, _, stats = pc.size_point_labels(_fc([_tree(X0, Y0)]), [])
    assert set(stats) == {
        "detections",
        "sizing_detections",
        "matched",
        "skipped_multi_point_boxes",
        "median_raw_m",
        "median_m",
        "fallback",
        "pertree_boxes_kept",
        "pertree_rejected_size",
        "unmapped",
    }
    json.dumps(stats)


# --- detect_trees

STUB_BOX = (10.0, 20.0, 40.0, 50.0)


def _stub_predict(monkeypatch, seen):
    def fake_predict(run_fn, mosaic, params):
        seen.append((mosaic, params))
        return Detections(np.asarray([STUB_BOX], np.float32), np.asarray([0.7], np.float32))

    monkeypatch.setattr(pc, "predict_mosaic", fake_predict)


def test_detect_trees_one_mosaic_per_region_with_its_split(monkeypatch, write_oam_chip, geo, tmp_path):
    chips = [write_oam_chip(2**19 + i, 2**19, 20) for i in (0, 4, 8)]
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps(geo.feature_collection([geo.box_polygon((10, 10, 20, 20))])))
    # two separate train tile groups and one val chip
    regions = load_fair_dataset(chips[:2], labels) + load_fair_dataset(chips[2:], labels, split="val")
    seen = []
    _stub_predict(monkeypatch, seen)
    params = InferenceParams(window_m=60.0)
    got = pc.detect_trees(None, regions, params)
    assert len(seen) == 3 and all(p == params for _, p in seen)
    assert len({m.transform_3857.c for m, _ in seen}) == 3  # each mosaic starts at its own chip
    assert [split for _, _, split in got] == ["train", "train", "val"]
    assert [score for _, score, _ in got] == pytest.approx([0.7, 0.7, 0.7])
    wests = [box[0] for box, _, _ in got]
    assert wests == sorted(wests) and all(box[0] < box[2] and box[1] < box[3] for box, _, _ in got)


def test_detect_trees_reads_a_region_at_z20_only(monkeypatch, write_region):
    d = write_region("r", tiles=((0, 0),), z=20)
    write_region("r", tiles=((0, 0),), z=19)
    (region,) = load_regions(d.parent)
    assert sorted(region.chips) == [19, 20]
    seen = []
    _stub_predict(monkeypatch, seen)
    got = pc.detect_trees(None, [region], InferenceParams())
    assert [m.z for m, _ in seen] == [20] and len(got) == 1


def test_detect_trees_reads_a_region_without_z20_at_its_lowest_zoom(monkeypatch, write_region):
    d = write_region("r", tiles=((0, 0),), z=21)
    write_region("r", tiles=((0, 0),), z=19)
    seen = []
    _stub_predict(monkeypatch, seen)
    pc.detect_trees(None, load_regions(d.parent), InferenceParams())
    assert [m.z for m, _ in seen] == [19]


# --- fine_tune


@pytest.fixture(scope="module")
def train_module():
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    import fair_trees.train as T

    return T


@pytest.fixture(scope="module")
def start_weights(train_module, tmp_path_factory):
    import torch

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("weights") / "start.pt"
    torch.save(train_module.build_model(None, trainable_layers=0).state_dict(), path)
    return path


def _fine_tune(T, monkeypatch, chips, labels, weights, out_dir, **kw):
    def forward_loss(model, images, image_sizes, targets):
        w = model.head.classification_head.cls_logits.weight
        return {"classification": (w * 0).sum() + 1.0, "bbox_regression": (w * 0).sum()}

    def validate(model, device, units, params, epoch):
        return {"f1_max": 0.5, "conf_at_max": 0.3, "ap40": 0.5, "aoi_f1": 0.5, "seconds": 0.01}

    monkeypatch.setattr(T, "forward_loss", forward_loss)
    monkeypatch.setattr(T, "_validate", validate)
    return T.fine_tune(
        chips[:3],
        chips[3:],
        labels,
        {"epochs": 1, "batch_size": 2, "amp": False},
        weights=weights,
        out_dir=out_dir,
        num_workers=0,
        tmp_dir=out_dir.parent / "tmp",
        **kw,
    )


@pytest.fixture
def point_dataset(write_oam_chip, geo, tmp_path):
    """Four z20 chips (three train, one val) and unsized tree points on the first train chip."""
    chips = [write_oam_chip(2**19 + i, 2**19, 20) for i in range(4)]
    labels = tmp_path / "labels.geojson"
    trees = [geo.point_feature((40 + 60 * i, 120), tags={"natural": "tree"}) for i in range(3)]
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": trees}))
    return chips, labels


def _stub_detections(monkeypatch, calls):
    """Per mosaic, a 0.7 tree of about 6 m on the first point and a free 0.3 one away from the points."""

    def fake_predict(run_fn, mosaic, params):
        calls.append(params)
        return Detections(
            np.asarray([[20, 100, 60, 140], [200, 20, 240, 60]], np.float32),
            np.asarray([0.7, 0.3], np.float32),
        )

    monkeypatch.setattr(pc, "predict_mosaic", fake_predict)


def test_fine_tune_point_crowns_off_by_default(
    train_module, monkeypatch, point_dataset, start_weights, tmp_path
):
    chips, labels = point_dataset
    calls = []
    _stub_detections(monkeypatch, calls)
    res = _fine_tune(train_module, monkeypatch, chips, labels, start_weights, tmp_path / "ft")
    assert res.point_crowns is None and calls == []
    assert not (tmp_path / "ft" / "point_crowns").exists()


def test_fine_tune_point_crowns_writes_folder(
    train_module, monkeypatch, point_dataset, start_weights, tmp_path, caplog
):
    T = train_module
    chips, labels = point_dataset
    calls, regions = [], []
    _stub_detections(monkeypatch, calls)
    real_train = T.train

    def spy_train(cfg, train_regions, val_regions, **kw):
        regions.extend([*train_regions, *val_regions])
        return real_train(cfg, train_regions, val_regions, **kw)

    monkeypatch.setattr(T, "train", spy_train)
    # the detection pass takes only the windows from the val params: it decodes down to the ignore score
    params = InferenceParams(
        window_m=60.0, group_window_m=100.0, confidence_threshold=0.5, class_thresholds=(0.6, 0.6)
    )
    out = tmp_path / "ft"
    with caplog.at_level(logging.INFO, logger="fair_trees.train"):
        res = _fine_tune(
            T, monkeypatch, chips, labels, start_weights, out, point_crowns=True, val_params=params
        )
    folder = out / "point_crowns"
    assert res.point_crowns == folder
    assert sorted(p.name for p in folder.iterdir()) == [
        "ignore.geojson",
        "key.json",
        "labels.geojson",
        "stats.json",
    ]
    want = InferenceParams(window_m=60.0, group_window_m=100.0, confidence_threshold=pc.IGNORE_SCORE)
    assert len(calls) == 2 and all(p == want for p in calls)  # the train and the val region
    stats = json.loads((folder / "stats.json").read_text())
    assert stats["matched"]["train"] == 1 and stats["unmapped"] >= 1
    sized = json.loads((folder / "labels.geojson").read_text())
    assert [f["geometry"]["type"] for f in sized["features"]] == ["Polygon"] * 3
    assert all(r.labels_path == folder / "labels.geojson" for r in regions)
    assert all(r.ignore_path == folder / "ignore.geojson" for r in regions)
    assert "point crowns" in caplog.text
    # the manifest still covers the original labels file
    state = T.latest_checkpoint(out)[1]
    assert state["manifest_hash"] == T.fair_data_hash(chips[:3], chips[3:], labels)


def test_fine_tune_point_crowns_skipped_when_most_points_have_a_size(
    train_module, monkeypatch, write_oam_chip, geo, start_weights, tmp_path
):
    chips = [write_oam_chip(2**19 + i, 2**19, 20) for i in range(4)]
    labels = tmp_path / "labels.geojson"
    trees = [
        geo.point_feature((40 + 60 * i, 120), tags={"natural": "tree", "diameter_crown": "4"})
        for i in range(3)
    ]
    trees.append(geo.point_feature((40, 200), tags={"natural": "tree"}))
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": trees}))
    calls = []
    _stub_detections(monkeypatch, calls)
    res = _fine_tune(
        train_module, monkeypatch, chips, labels, start_weights, tmp_path / "ft", point_crowns=True
    )
    assert res.point_crowns is None and calls == []


def test_load_fair_dataset_passes_the_ignore_file(write_oam_chip, geo, tmp_path):
    chips = [write_oam_chip(2**19, 2**19, 20)]
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps(geo.feature_collection([geo.box_polygon((10, 10, 20, 20))])))
    ignore = tmp_path / "ignore.geojson"
    assert load_fair_dataset(chips, labels)[0].ignore_path is None
    assert load_fair_dataset(chips, labels, ignore_path=ignore)[0].ignore_path == ignore


def test_fine_tune_point_crowns_reused_on_resume(
    train_module, monkeypatch, point_dataset, start_weights, tmp_path, caplog
):
    T = train_module
    chips, labels = point_dataset
    calls = []
    _stub_detections(monkeypatch, calls)
    out = tmp_path / "ft"
    first = _fine_tune(T, monkeypatch, chips, labels, start_weights, out, point_crowns=True)
    written = {p.name: p.read_text() for p in first.point_crowns.iterdir()}
    calls.clear()
    with caplog.at_level(logging.INFO, logger="fair_trees.train"):
        again = _fine_tune(T, monkeypatch, chips, labels, start_weights, out, point_crowns=True)
    assert calls == [] and again.point_crowns == first.point_crowns
    assert {p.name: p.read_text() for p in again.point_crowns.iterdir()} == written
    assert "reused" in caplog.text
    assert set(_crowns_key(out)) == {
        "manifest_hash",
        "weights_hash",
        "window_m",
        "group_window_m",
        "confidence_threshold",
        "ignore_score",
    }


@pytest.mark.parametrize(("score", "decoded", "zones"), [(0.25, 0.2, 1), (0.5, 0.2, 0), (0.05, 0.05, 1)])
def test_fine_tune_crown_ignore_score(
    train_module, monkeypatch, point_dataset, start_weights, tmp_path, score, decoded, zones
):
    chips, labels = point_dataset
    calls = []
    _stub_detections(monkeypatch, calls)
    res = _fine_tune(
        train_module,
        monkeypatch,
        chips,
        labels,
        start_weights,
        tmp_path / "ft",
        point_crowns=True,
        crown_ignore_score=score,
    )
    # a cut-off above the sizing score still decodes the detections that size a point
    assert {p.confidence_threshold for p in calls} == {decoded}
    ignore = json.loads((res.point_crowns / "ignore.geojson").read_text())["features"]
    assert sum(f["properties"]["score"] == pytest.approx(0.3) for f in ignore) == 2 * zones


def test_fine_tune_test_chips_are_only_sized(
    train_module, monkeypatch, write_oam_chip, geo, start_weights, tmp_path
):
    T = train_module
    # train at tiles 0-2, val at 3, test at 6; the stub finds one tree and one free spot per mosaic
    chips = [write_oam_chip(2**19 + i, 2**19, 20) for i in (0, 1, 2, 3, 6)]
    labels = tmp_path / "labels.geojson"
    points = [(40 + 256 * i, 120) for i in (0, 3, 6)]
    trees = [geo.point_feature(p, tags={"natural": "tree"}) for p in points]
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": trees}))
    calls, trained = [], []
    _stub_detections(monkeypatch, calls)
    real_train = T.train

    def spy_train(cfg, train_regions, val_regions, **kw):
        trained.extend(p for r in [*train_regions, *val_regions] for ps in r.chips.values() for p in ps)
        return real_train(cfg, train_regions, val_regions, **kw)

    monkeypatch.setattr(T, "train", spy_train)

    def run(name, **kw):
        folder = _fine_tune(
            T, monkeypatch, chips[:4], labels, start_weights, tmp_path / name, point_crowns=True, **kw
        ).point_crowns
        return [
            json.loads((folder / f).read_text()) for f in ("labels.geojson", "ignore.geojson", "stats.json")
        ]

    without, _, stats_without = run("without")
    sized, ignore, stats = run("with", test_chips=chips[4:])
    assert chips[4] not in trained
    assert stats["matched"] == {"train": 1, "val": 1, "test": 1} and stats_without["matched"]["test"] == 0
    assert stats["median_m"] == stats_without["median_m"]
    # train and val labels are the same; the test tree takes its detection's box instead of the median square
    assert sized["features"][:2] == without["features"][:2] and sized["features"][2] != without["features"][2]
    east = max(x for f in ignore["features"] for x, _ in f["geometry"]["coordinates"][0])
    assert east > trees[2]["geometry"]["coordinates"][0]  # the free spot on the test chip is an ignore zone


def test_fine_tune_refuses_a_bad_crown_ignore_score(
    train_module, monkeypatch, point_dataset, start_weights, tmp_path
):
    chips, labels = point_dataset
    for score in (0.0, 1.5):
        with pytest.raises(ValueError, match="crown_ignore_score"):
            _fine_tune(
                train_module,
                monkeypatch,
                chips,
                labels,
                start_weights,
                tmp_path / "ft",
                point_crowns=True,
                crown_ignore_score=score,
            )


class _Refused(Exception):
    pass


def _refusing_train(*args, **kwargs):
    raise _Refused("refused before the first checkpoint")


def _crowns_key(out):
    return json.loads((out / "point_crowns" / "key.json").read_text())


def test_fine_tune_point_crowns_redetected_when_labels_change_before_a_checkpoint(
    train_module, monkeypatch, point_dataset, geo, start_weights, tmp_path, caplog
):
    T = train_module
    chips, labels = point_dataset
    calls = []
    _stub_detections(monkeypatch, calls)
    out = tmp_path / "ft"
    real_train = T.train
    monkeypatch.setattr(T, "train", _refusing_train)
    with pytest.raises(_Refused):
        _fine_tune(T, monkeypatch, chips, labels, start_weights, out, point_crowns=True)
    first_key = _crowns_key(out)
    # the labels are fixed (one more tree) and the run is started again in the same out_dir
    fc = json.loads(labels.read_text())
    fc["features"].append(geo.point_feature((220, 120), tags={"natural": "tree"}))
    labels.write_text(json.dumps(fc))
    monkeypatch.setattr(T, "train", real_train)
    calls.clear()
    with caplog.at_level(logging.INFO, logger="fair_trees.train"):
        res = _fine_tune(T, monkeypatch, chips, labels, start_weights, out, point_crowns=True)
    assert calls and "changed" in caplog.text
    assert len(json.loads((res.point_crowns / "labels.geojson").read_text())["features"]) == 4
    assert _crowns_key(out)["manifest_hash"] != first_key["manifest_hash"]
    assert _crowns_key(out)["manifest_hash"] == T.fair_data_hash(chips[:3], chips[3:], labels)


def test_fine_tune_point_crowns_redetected_when_weights_or_ignore_score_change(
    train_module, monkeypatch, point_dataset, start_weights, tmp_path
):
    import torch

    T = train_module
    chips, labels = point_dataset
    calls = []
    _stub_detections(monkeypatch, calls)
    out = tmp_path / "ft"
    monkeypatch.setattr(T, "train", _refusing_train)
    with pytest.raises(_Refused):
        _fine_tune(T, monkeypatch, chips, labels, start_weights, out, point_crowns=True)
    with pytest.raises(_Refused):
        _fine_tune(T, monkeypatch, chips, labels, start_weights, out, point_crowns=True)
    assert len(calls) == 2  # same data, weights and windows: the second run reused the crowns
    torch.manual_seed(1)
    other = tmp_path / "other.pt"
    torch.save(T.build_model(None, trainable_layers=0).state_dict(), other)
    first_key = _crowns_key(out)
    with pytest.raises(_Refused):
        _fine_tune(T, monkeypatch, chips, labels, other, out, point_crowns=True)
    assert len(calls) == 4
    assert _crowns_key(out)["weights_hash"] != first_key["weights_hash"]
    with pytest.raises(_Refused):
        _fine_tune(T, monkeypatch, chips, labels, other, out, point_crowns=True, crown_ignore_score=0.19)
    assert len(calls) == 6  # another ignore score sizes the points again


def test_fine_tune_point_crowns_redetected_when_files_are_missing(
    train_module, monkeypatch, point_dataset, start_weights, tmp_path, caplog
):
    T = train_module
    chips, labels = point_dataset
    calls = []
    _stub_detections(monkeypatch, calls)
    out = tmp_path / "ft"
    monkeypatch.setattr(T, "train", _refusing_train)
    with pytest.raises(_Refused):
        _fine_tune(T, monkeypatch, chips, labels, start_weights, out, point_crowns=True)
    (out / "point_crowns" / "key.json").unlink()  # as a run that stopped while writing
    calls.clear()
    with caplog.at_level(logging.INFO, logger="fair_trees.train"), pytest.raises(_Refused):
        _fine_tune(T, monkeypatch, chips, labels, start_weights, out, point_crowns=True)
    assert calls and "files are missing" in caplog.text
    assert (out / "point_crowns" / "key.json").is_file()
