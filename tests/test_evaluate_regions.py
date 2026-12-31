import json

import numpy as np
import pytest

pytest.importorskip("scipy")

from fair_trees import evaluate  # noqa: E402
from fair_trees.dataset import load_fair_dataset, load_regions  # noqa: E402
from fair_trees.decode import Detections  # noqa: E402
from fair_trees.evaluate import (  # noqa: E402
    ClassScore,
    Counts,
    class_scores,
    evaluate_regions,
    evaluate_units,
    region_units,
)
from fair_trees.params import CLASSES, InferenceParams  # noqa: E402
from fair_trees.serve import ort_run_fn  # noqa: E402

CENTRE_ANCHOR_800 = (50 * 100 + 50) * 9 + 3  # box ~[122.9, 122.9, 133.1, 133.1] in a 256 px mosaic
PARAMS = InferenceParams(confidence_threshold=0.5)


def test_region_units_pick_zoom_and_clip_labels(write_region):
    boxes = [(120, 120, 136, 136), (250, 10, 300, 30)]
    write_region("r", tiles=((0, 0),), z=19, boxes_px=boxes)
    d = write_region("r", tiles=((0, 0),), z=20, boxes_px=boxes)
    [u] = region_units(load_regions(d.parent))
    assert u.unit_id == "r" and u.meta == {"source": "src", "biome": "b1", "zoom": "20"}
    np.testing.assert_allclose(u.gt_boxes, [[120, 120, 136, 136]], atol=1e-3)  # the second box is 12 % inside
    [u19] = region_units(load_regions(d.parent), zooms=(19,))
    assert u19.meta["zoom"] == "19"


def test_falls_back_to_the_regions_lowest_zoom(write_region):
    d = write_region("r", tiles=((0, 0),), z=22)
    [u] = region_units(load_regions(d.parent))
    assert u.meta["zoom"] == "22"


def test_disconnected_chips_become_separate_units(write_region):
    d = write_region("r", tiles=((0, 0), (5, 0)))
    assert [u.unit_id for u in region_units(load_regions(d.parent))] == ["r#0", "r#1"]


def test_evaluate_regions_scores_planted_box(write_region, fake_session):
    d = write_region("r", tiles=((0, 0),), boxes_px=[(123, 123, 133, 133)])
    run = ort_run_fn(fake_session({CENTRE_ANCHOR_800: 5.0}))
    r = evaluate_regions(run, load_regions(d.parent), PARAMS)
    assert (r.precision, r.recall, r.f1) == (1.0, 1.0, 1.0)
    assert r.breakdown["zoom"]["20"]["n_units"] == 1


def test_group_units_score_group_boxes(write_region, fake_session):
    d = write_region("r", boxes_px=[(10, 10, 20, 20)], groups_px=[(123, 123, 133, 133)], classes=CLASSES)
    write_region("s", boxes_px=[(10, 10, 20, 20)])  # labels no groups: not a group unit
    regions = load_regions(d.parent)
    assert [u.unit_id for u in region_units(regions, label=2)] == ["r"]
    run = ort_run_fn(fake_session({(CENTRE_ANCHOR_800, 1): 5.0}, num_classes=2))
    groups = evaluate_regions(run, regions, PARAMS, label=2)
    assert (groups.precision, groups.recall, groups.f1) == (1.0, 1.0, 1.0)
    trees = evaluate_regions(run, regions, PARAMS)
    assert trees.recall == 0.0 and len(trees.units) == 2


def test_group_units_ignore_dropped_groups(write_region, fake_session):
    d = write_region("r", groups_px=[(100, 100, 500, 160)], classes=CLASSES)  # 39 % inside the unit
    [u] = region_units(load_regions(d.parent), label=2)
    assert len(u.gt_boxes) == 0
    run = ort_run_fn(fake_session({(CENTRE_ANCHOR_800, 1): 5.0}, num_classes=2))
    r = evaluate_regions(run, load_regions(d.parent), PARAMS, label=2)
    assert (r.units[0]["fp"], r.units[0]["fn"]) == (0, 0)


def test_tree_units_ignore_group_polygons(write_region, fake_session):
    d = write_region("r", groups_px=[(110, 110, 150, 150)], classes=CLASSES)
    run = ort_run_fn(fake_session({CENTRE_ANCHOR_800: 5.0}))
    assert evaluate_regions(run, load_regions(d.parent), PARAMS).units[0]["fp"] == 0


def test_ignore_polygons_drop_predictions(write_region, fake_session):
    d = write_region("r", tiles=((0, 0),), ignore_px=[(110, 110, 150, 150)])
    run = ort_run_fn(fake_session({CENTRE_ANCHOR_800: 5.0}))
    assert evaluate_regions(run, load_regions(d.parent), PARAMS).units[0]["fp"] == 0
    assert evaluate_regions(run, load_regions(d.parent), PARAMS, ignore=False).units[0]["fp"] == 1


def test_masked_tree_points_drop_predictions(write_oam_chip, tmp_path, geo, fake_session):
    sized = {"natural": "tree", "diameter_crown": "6"}
    features = [
        geo.point_feature((50, 50), tags=sized, label=1),
        geo.point_feature((200, 50), tags=sized, label=1),
        geo.point_feature((128, 128), tags={"natural": "tree"}, label=1),  # no size: masked, as most have one
    ]
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    regions = load_fair_dataset([write_oam_chip(2**19, 2**19)], labels, split="val")
    run = ort_run_fn(fake_session({CENTRE_ANCHOR_800: 5.0}))  # one detection, on the tree without a size
    [unit] = evaluate_regions(run, regions, PARAMS).units
    assert (unit["tp"], unit["fp"], unit["fn"]) == (0, 0, 2)


def test_class_scores_match_evaluate_regions(write_region, fake_session):
    d = write_region("r", boxes_px=[(10, 10, 20, 20)], groups_px=[(123, 123, 133, 133)], classes=CLASSES)
    regions = load_regions(d.parent)
    run = ort_run_fn(fake_session({(CENTRE_ANCHOR_800, 1): 5.0}, num_classes=2))
    scores = class_scores(run, regions, PARAMS)
    assert list(scores) == list(CLASSES)
    for label, name in enumerate(CLASSES, start=1):
        report = evaluate_regions(run, regions, PARAMS, label=label)
        labels = sum(u["tp"] + u["fn"] for u in report.units)
        assert scores[name] == ClassScore(report.precision, report.recall, report.f1, labels)
    assert scores["tree"].labels == 1 and scores["tree_group"] == ClassScore(1.0, 1.0, 1.0, 1)


def test_class_scores_use_the_iou_threshold(write_region, fake_session):
    d = write_region("r", boxes_px=[(123, 123, 133, 138)])  # IoU about 0.67 with the detection
    regions = load_regions(d.parent)
    run = ort_run_fn(fake_session({CENTRE_ANCHOR_800: 5.0}))
    assert class_scores(run, regions, PARAMS)["tree"].f1 == 1.0
    assert class_scores(run, regions, PARAMS, iou_threshold=0.8)["tree"].f1 == 0.0


def test_class_scores_class_without_labels_is_zero(write_region, fake_session):
    d = write_region("r", boxes_px=[(123, 123, 133, 133)])
    run = ort_run_fn(fake_session({CENTRE_ANCHOR_800: 5.0}))
    scores = class_scores(run, load_regions(d.parent), PARAMS)
    assert scores["tree_group"] == ClassScore(0.0, 0.0, 0.0, 0)


def _tree_and_grouped_tree(write_region, classes):
    inside, outside = (120, 120, 136, 136), (10, 10, 20, 20)
    return write_region("r", boxes_px=[inside, outside], groups_px=[(110, 110, 150, 150)], classes=classes)


def test_tree_labels_inside_groups_are_not_scored(write_region):
    d = _tree_and_grouped_tree(write_region, CLASSES)
    [u] = region_units(load_regions(d.parent))
    np.testing.assert_allclose(u.gt_boxes, [[10, 10, 20, 20]], atol=1e-3)
    assert u.ignore_mask[128, 128] and not u.ignore_mask[15, 15]


def test_tree_only_region_keeps_all_tree_labels(write_region):
    d = _tree_and_grouped_tree(write_region, ("tree",))
    [u] = region_units(load_regions(d.parent))
    assert len(u.gt_boxes) == 2


def test_end_to_end_no_fn_for_masked_tree(write_region, monkeypatch):
    d = _tree_and_grouped_tree(write_region, CLASSES)
    [u] = region_units(load_regions(d.parent))
    boxes = np.array([[120, 120, 136, 136], [10, 10, 20, 20]], dtype=np.float32)
    perfect = Detections(boxes, np.full(2, 0.9, np.float32))
    monkeypatch.setattr(evaluate, "predict_mosaic_classes", lambda *_: [perfect])
    [row] = evaluate_units(None, [u], PARAMS).units  # the detection inside the group is ignored too
    assert (row["tp"], row["fp"], row["fn"]) == (1, 0, 0)


def _labels(path, geo, trees, groups=(), masked=()):
    """Tree polygons, tree_group polygons and tree points without a size."""
    features = geo.feature_collection([geo.box_polygon(b) for b in trees], label=1)["features"]
    features += geo.feature_collection([geo.box_polygon(b) for b in groups], label=2)["features"]
    features += [geo.point_feature(p, tags={"natural": "tree"}, label=1) for p in masked]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


def test_point_score_leaves_nothing_out(write_region, monkeypatch, geo, tmp_path):
    # detections: a labelled tree, a spot in an ignore polygon, a spot in a group, a tree inside the group
    boxes = [(10, 10, 20, 20), (60, 60, 70, 70), (115, 115, 120, 120), (130, 130, 140, 140)]
    trees = [boxes[0], boxes[3], (200, 200, 210, 210)]
    d = write_region(
        "r", boxes_px=trees, groups_px=[(110, 110, 150, 150)], ignore_px=[(55, 55, 75, 75)], classes=CLASSES
    )
    calls = []
    dets = Detections(np.array(boxes, np.float32), np.array([0.9, 0.8, 0.7, 0.3], np.float32))
    monkeypatch.setattr(evaluate, "predict_mosaic_classes", lambda *_: calls.append(1) or [dets])
    points = _labels(tmp_path / "points.geojson", geo, trees, groups=[(110, 110, 150, 150)])
    report = evaluate_regions(None, load_regions(d.parent), PARAMS, point_labels=points)
    assert len(calls) == 1  # one pass gives both scores
    assert report.unit_counts() == [Counts(1, 0, 1)]
    assert report.point_counts() == [Counts(1, 2, 2)]
    assert report.point_counts(0.2) == [Counts(2, 2, 1)]
    plain = evaluate_regions(None, load_regions(d.parent), PARAMS)
    assert plain.point_counts() == [] and plain.unit_counts() == report.unit_counts()


def test_point_score_counts_masked_points(write_oam_chip, tmp_path, geo, fake_session):
    sized = {"natural": "tree", "diameter_crown": "6"}
    features = [
        geo.point_feature((50, 50), tags=sized, label=1),
        geo.point_feature((200, 50), tags=sized, label=1),
        geo.point_feature((128, 128), tags={"natural": "tree"}, label=1),  # masked in the box score
        geo.point_feature((900, 50), tags=sized, label=1),  # off the chip
    ]
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    regions = load_fair_dataset([write_oam_chip(2**19, 2**19)], labels, split="val")
    run = ort_run_fn(fake_session({CENTRE_ANCHOR_800: 5.0}))
    report = evaluate_regions(run, regions, PARAMS, point_labels=labels)
    assert report.unit_counts() == [Counts(0, 0, 2)] and report.point_counts() == [Counts(1, 0, 2)]


def test_points_on_no_data_are_not_labels(write_region, geo, tmp_path):
    alpha = np.full((256, 256), 255, np.uint8)
    alpha[:, 128:] = 0
    d = write_region("r", alpha=alpha)
    labels = _labels(tmp_path / "points.geojson", geo, [(10, 10, 20, 20), (190, 10, 200, 20)])
    [u] = region_units(load_regions(d.parent), point_labels=labels)
    np.testing.assert_allclose(u.points, [[15, 15]], atol=1e-3)


def test_point_labels_are_for_trees_only(write_region, geo, tmp_path):
    d = write_region("r", groups_px=[(110, 110, 150, 150)], classes=CLASSES)
    labels = _labels(tmp_path / "points.geojson", geo, [])
    with pytest.raises(ValueError, match="trees only"):
        region_units(load_regions(d.parent), label=2, point_labels=labels)
