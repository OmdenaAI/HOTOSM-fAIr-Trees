import numpy as np
import pytest

pytest.importorskip("scipy")

from fair_trees.evaluate import (  # noqa: E402
    Counts,
    PointMatches,
    aoi_f1,
    assign_pairs,
    average_precision,
    count_matches,
    iou_matrix,
    match_hungarian,
    match_points,
    point_in_box_recall,
    prf,
)


def test_iou_matrix_and_empties():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [0, 0, 0, 0]], np.float32)
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0, 0.0]])
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 4)


def test_hungarian_beats_greedy():
    gt = np.array([[0, 0, 10, 10], [6, 0, 16, 10]], np.float32)
    pred = np.array([[2, 0, 12, 10], [-1, 0, 9, 10]], np.float32)  # greedy by score would match only 1
    assert sorted(match_hungarian(pred, gt)) == [(0, 1), (1, 0)]
    assert count_matches(pred, gt) == Counts(tp=2, fp=0, fn=0)


def test_iou_exactly_threshold_does_not_match():
    gt = np.array([[0, 0, 10, 10]], np.float32)
    pred = np.array([[0, 0, 10, 4]], np.float32)  # IoU = 0.4 exactly
    assert match_hungarian(pred, gt) == []
    assert count_matches(pred, gt) == Counts(tp=0, fp=1, fn=1)


def test_empty_sides():
    gt = np.array([[0, 0, 10, 10]], np.float32)
    assert count_matches(np.zeros((0, 4), np.float32), gt) == Counts(0, 0, 1)
    assert count_matches(gt, np.zeros((0, 4), np.float32)) == Counts(0, 1, 0)


def test_prf_zero_conventions():
    assert prf(Counts(0, 0, 0)) == (0.0, 0.0, 0.0)
    assert prf(Counts(0, 3, 0)) == (0.0, 0.0, 0.0)
    p, r, f = prf(Counts(10, 10, 20))
    assert (p, r) == (0.5, pytest.approx(1 / 3)) and f == pytest.approx(0.4)
    assert Counts(1, 2, 3) + Counts(1, 1, 1) == Counts(2, 3, 4)


def test_average_precision_envelope():
    assert average_precision([0.5, 1.0], [1.0, 0.5]) == pytest.approx(0.75)
    assert average_precision([1.0, 0.25, 0.5], [0.5, 0.4, 1.0]) == pytest.approx(0.75)
    assert average_precision([0.0], [0.0]) == 0.0


def test_aoi_f1_weights_by_gt_count():
    assert aoi_f1([Counts(10, 0, 0), Counts(10, 10, 20)]) == pytest.approx((10 * 1.0 + 30 * 0.4) / 40)
    assert aoi_f1([Counts(0, 5, 0)]) == 0.0
    assert aoi_f1([]) == 0.0


def test_point_in_box_recall():
    boxes = np.array([[0, 0, 10, 10]], np.float32)
    assert point_in_box_recall(np.array([[5, 5], [50, 50], [10, 10]]), boxes) == pytest.approx(2 / 3)
    assert point_in_box_recall(np.zeros((0, 2)), boxes) == 0.0


def test_valid_match_matrix_beats_raw_iou():
    assert assign_pairs(np.array([[0.99, 0.5], [0.45, 0.0]]), 0.4) == [(0, 1), (1, 0)]


def test_tie_break_by_iou():
    assert assign_pairs(np.array([[0.9, 0.5], [0.5, 0.9]]), 0.4) == [(0, 0), (1, 1)]


def test_never_pairs_below_threshold():
    assert assign_pairs(np.array([[0.3]]), 0.4) == []
    assert assign_pairs(np.zeros((0, 3)), 0.4) == []
    assert assign_pairs(np.zeros((3, 0)), 0.4) == []


def _old_rule_tp(pred, gt, threshold=0.4):
    from scipy.optimize import linear_sum_assignment

    iou = iou_matrix(pred, gt)
    rows, cols = linear_sum_assignment(iou, maximize=True)
    return sum(1 for r, c in zip(rows, cols, strict=True) if iou[r, c] > threshold)


def test_count_matches_never_lower():
    rng = np.random.default_rng(0)

    def boxes(n):
        xy = rng.uniform(0, 40, (n, 2))
        wh = rng.uniform(5, 20, (n, 2))
        return np.concatenate([xy, xy + wh], axis=1)

    for _ in range(200):
        pred, gt = boxes(rng.integers(1, 12)), boxes(rng.integers(1, 12))
        assert count_matches(pred, gt).tp >= _old_rule_tp(pred, gt)


def test_match_points_is_one_to_one():
    point, two = np.array([[10.0, 10.0]]), np.array([[10.0, 10.0], [12.0, 12.0]])
    boxes = np.array([[5, 5, 15, 15], [6, 6, 14, 14]], float)
    assert match_points(boxes, np.array([0.8, 0.9]), point).tolist() == [-1, 0]  # the higher score goes first
    # one box over two points claims the one nearest its centre
    assert match_points(np.array([[7, 7, 16, 16]], float), np.array([0.9]), two).tolist() == [1]
    # the next box takes the point that is left
    assert match_points(np.array([[7, 7, 16, 16]] * 2, float), np.array([0.9, 0.8]), two).tolist() == [1, 0]


def test_match_points_edges_and_empty_sides():
    box = np.array([[5, 5, 15, 15]], float)
    assert match_points(box, np.array([0.9]), np.array([[15.0, 5.0]])).tolist() == [0]
    assert match_points(box, np.array([0.9]), np.array([[15.1, 5.0]])).tolist() == [-1]
    assert match_points(box, np.array([0.9]), np.zeros((0, 2))).tolist() == [-1]
    assert match_points(np.zeros((0, 4)), np.zeros(0), np.array([[1.0, 1.0]])).tolist() == []


def test_point_matches_at_equals_matching_again():
    rng = np.random.default_rng(0)
    corners = rng.uniform(0, 90, (60, 2))
    boxes = np.concatenate([corners, corners + rng.uniform(5, 20, (60, 2))], axis=1)
    scores, points = rng.uniform(0, 1, 60).round(1), rng.uniform(0, 100, (40, 2))
    matches = PointMatches(scores, match_points(boxes, scores, points) >= 0, len(points))
    for t in (0.0, 0.1, 0.35, 0.5, 0.9, 1.0):
        kept = scores > t
        tp = int((match_points(boxes[kept], scores[kept], points) >= 0).sum())
        assert matches.at(t) == Counts(tp=tp, fp=int(kept.sum()) - tp, fn=len(points) - tp)
    assert matches.at(0.0).tp > matches.at(0.5).tp > 0
