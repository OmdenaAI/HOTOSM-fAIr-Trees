import numpy as np
import pytest

from experiments import point_crowns as pc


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
