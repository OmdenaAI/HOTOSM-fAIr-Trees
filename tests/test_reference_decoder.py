"""Fixed values of the reference decoder; ``integration/test_parity.py`` compares it with torchvision."""

import numpy as np
import pytest
from reference_decoder import ANCHOR_SIZES, decode_retinanet_output, make_anchors


def test_anchor_count_and_levels():
    levels = make_anchors(800, 800)
    assert [len(a) for a in levels] == [90000, 22500, 5625, 1521, 441]
    assert sum(len(a) for a in levels) == 120087
    assert all(a.dtype == np.float32 for a in levels)


def test_anchor_sizes_truncated():
    assert ANCHOR_SIZES == ((32, 40, 50), (64, 80, 101), (128, 161, 203), (256, 322, 406), (512, 645, 812))


def test_cell_anchor_layout():
    np.testing.assert_array_equal(
        make_anchors(800, 800)[0][:9],
        [
            [-23, -11, 23, 11],
            [-28, -14, 28, 14],
            [-35, -18, 35, 18],
            [-16, -16, 16, 16],
            [-20, -20, 20, 20],
            [-25, -25, 25, 25],
            [-11, -23, 11, 23],
            [-14, -28, 14, 28],
            [-18, -35, 18, 35],
        ],
    )


def test_p6_stride_61():
    p6 = make_anchors(800, 800)[3]
    assert p6[9, 0] - p6[0, 0] == 61  # next location along x
    assert p6[13 * 9, 1] - p6[0, 1] == 61  # next row (13 columns)


def test_anchor_count_mismatch_raises():
    n = sum(len(a) for a in make_anchors(800, 800))
    cls, box = np.zeros((1, n, 1), np.float32), np.zeros((1, n, 4), np.float32)
    with pytest.raises(ValueError):
        decode_retinanet_output(cls, box, (800, 832), (800, 800), 0.1, 0.05)
