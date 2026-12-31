import numpy as np
import pytest

from fair_trees.decode import DETECTIONS_PER_IMG, nms_xyxy, select_detections


def _candidates(boxes, scores, labels=None):
    scores = np.array(scores, np.float32)
    labels = np.ones(len(scores), np.int64) if labels is None else np.array(labels, np.int64)
    return np.array(boxes, np.float32), scores, labels


def test_select_picks_the_class():
    candidates = _candidates([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]], [0.9, 0.8, 0.7], [1, 2, 2])
    tree, group = (select_detections(*candidates, 0.1, 0.05, class_index=c) for c in (0, 1))
    np.testing.assert_array_equal(tree.boxes, [[0, 0, 10, 10]])
    np.testing.assert_array_equal(group.scores, np.float32([0.8, 0.7]))
    assert tree.boxes.dtype == np.float32 and tree.scores.dtype == np.float32
    with pytest.raises(ValueError, match="class_index 2"):
        select_detections(*candidates, 0.1, 0.05, class_index=2)


def test_threshold_is_strict():
    candidates = _candidates([[0, 0, 10, 10]], [0.5])
    assert len(select_detections(*candidates, 0.5, 0.05).scores) == 0
    assert len(select_detections(*candidates, 0.49, 0.05).scores) == 1


def test_empty_output_shapes():
    d = select_detections(*_candidates([[0, 0, 10, 10]], [0.01]), 0.1, 0.05)
    assert d.boxes.shape == (0, 4) and d.scores.shape == (0,)


def test_cap_300_keeps_highest():
    boxes = [[20 * i, 0, 20 * i + 10, 10] for i in range(400)]  # none overlap
    scores = np.linspace(0.2, 0.9, 400, dtype=np.float32)
    d = select_detections(*_candidates(boxes, scores), 0.1, 0.05)
    np.testing.assert_array_equal(d.scores, np.sort(scores)[::-1][:DETECTIONS_PER_IMG])


def test_equal_scores_keep_the_earlier_candidate():
    d = select_detections(*_candidates([[0, 0, 10, 10], [0, 0, 10, 9]], [0.9, 0.9]), 0.1, 0.05)
    np.testing.assert_array_equal(d.boxes, [[0, 0, 10, 10]])


def test_nms_ties_and_strict_threshold():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]], np.float32)
    assert nms_xyxy(boxes, np.array([0.9, 0.9, 0.8], np.float32), 0.5).tolist() == [0, 2]
    b = np.array([[0, 0, 10, 10], [0, 0, 10, 5]], np.float32)  # IoU exactly 0.5
    s = np.array([0.9, 0.8], np.float32)
    assert nms_xyxy(b, s, 0.5).tolist() == [0, 1]
    assert nms_xyxy(b, s, 0.49).tolist() == [0]
    assert nms_xyxy(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), 0.5).tolist() == []


def test_nan_box_is_dropped():
    d = select_detections(*_candidates([[np.nan, 0, 10, 10], [0, 0, 10, 10]], [0.9, 0.8]), 0.1, 0.05)
    np.testing.assert_array_equal(d.boxes, [[0, 0, 10, 10]])
