"""A numpy RetinaNet decoder written independently of torchvision, to check the serving graph against.

It takes the raw head outputs (class logits and box regression) and reproduces torchvision's AnchorGenerator
and RetinaNet.postprocess_detections one class at a time, in model-input pixels.
"""

import math

import numpy as np

from fair_trees.decode import Detections, nms_xyxy

TOPK_CANDIDATES = 1000
DETECTIONS_PER_IMG = 300
SIZE_DIVISIBLE = 32
ANCHOR_SIZES = tuple((s, int(s * 2 ** (1 / 3)), int(s * 2 ** (2 / 3))) for s in (32, 64, 128, 256, 512))
ASPECT_RATIOS = (0.5, 1.0, 2.0)
BBOX_XFORM_CLIP = math.log(1000 / 16)

_FIRST_LEVEL_HALVINGS = 3  # P3 is the input halved three times


def padded_hw(height: int, width: int) -> tuple[int, int]:
    """The network input size of an unpadded image."""
    return tuple(math.ceil(n / SIZE_DIVISIBLE) * SIZE_DIVISIBLE for n in (height, width))


def _grid_size(n: int, halvings: int) -> int:
    for _ in range(halvings):
        n = (n - 1) // 2 + 1
    return n


def _cell_anchors(sizes: tuple[int, ...]) -> np.ndarray:
    scales = np.array(sizes, np.float32)
    h_ratios = np.sqrt(np.array(ASPECT_RATIOS, np.float32))
    w_ratios = np.float32(1.0) / h_ratios
    ws = (w_ratios[:, None] * scales[None, :]).reshape(-1)
    hs = (h_ratios[:, None] * scales[None, :]).reshape(-1)
    return np.round(np.stack([-ws, -hs, ws, hs], axis=1) / np.float32(2.0)).astype(np.float32)


def make_anchors(input_h: int, input_w: int) -> list[np.ndarray]:
    """Anchors (L, 4) float32 per level P3-P7, location-major and anchor-minor."""
    levels = []
    for i, sizes in enumerate(ANCHOR_SIZES):
        gh = _grid_size(input_h, _FIRST_LEVEL_HALVINGS + i)
        gw = _grid_size(input_w, _FIRST_LEVEL_HALVINGS + i)
        sx = np.arange(gw, dtype=np.float32) * np.float32(input_w // gw)
        sy = np.arange(gh, dtype=np.float32) * np.float32(input_h // gh)
        shift_y, shift_x = np.meshgrid(sy, sx, indexing="ij")
        shift_x, shift_y = shift_x.reshape(-1), shift_y.reshape(-1)
        shifts = np.stack([shift_x, shift_y, shift_x, shift_y], axis=1)
        levels.append((shifts[:, None, :] + _cell_anchors(sizes)[None]).reshape(-1, 4).astype(np.float32))
    return levels


def _decode_boxes(reg: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    w = anchors[:, 2] - anchors[:, 0]
    h = anchors[:, 3] - anchors[:, 1]
    cx = anchors[:, 0] + np.float32(0.5) * w
    cy = anchors[:, 1] + np.float32(0.5) * h
    dx, dy = reg[:, 0], reg[:, 1]
    dw = np.minimum(reg[:, 2], np.float32(BBOX_XFORM_CLIP))
    dh = np.minimum(reg[:, 3], np.float32(BBOX_XFORM_CLIP))
    pcx = dx * w + cx
    pcy = dy * h + cy
    pw = np.exp(dw) * w
    ph = np.exp(dh) * h
    half = np.float32(0.5)
    return np.stack([pcx - half * pw, pcy - half * ph, pcx + half * pw, pcy + half * ph], axis=1).astype(
        np.float32
    )


def _squeeze_batch(a: np.ndarray, last: int | None, name: str) -> np.ndarray:
    """(A, last) from (1, A, last) or (A, last); `last` None accepts any width."""
    a = np.asarray(a, np.float32)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2 or (last is not None and a.shape[1] != last):
        want = "K" if last is None else last
        raise ValueError(f"{name} must have shape (1, A, {want}) or (A, {want}), got {a.shape}")
    return a


def decode_retinanet_output(
    cls_logits: np.ndarray,
    bbox_regression: np.ndarray,
    input_hw: tuple[int, int],
    image_hw: tuple[int, int],
    confidence_threshold: float,
    nms_threshold: float,
    class_index: int = 0,
) -> Detections:
    """Decode one class of raw RetinaNet outputs into clipped, NMS-filtered detections.

    `cls_logits` holds one column per class; `input_hw` is the padded network input; `image_hw` the
    resized, unpadded size boxes are clipped to.
    """
    all_logits = _squeeze_batch(cls_logits, None, "cls_logits")
    if not 0 <= class_index < all_logits.shape[1]:
        raise ValueError(f"class_index {class_index} out of range for {all_logits.shape[1]} classes")
    logits = all_logits[:, class_index]
    reg = _squeeze_batch(bbox_regression, 4, "bbox_regression")
    levels = make_anchors(*input_hw)
    total = sum(len(a) for a in levels)
    if len(logits) != total or len(reg) != total:
        raise ValueError(
            f"expected {total} anchors for input {tuple(input_hw)}, got {len(logits)} and {len(reg)}"
        )

    boxes_out, scores_out = [], []
    start = 0
    for anchors in levels:
        stop = start + len(anchors)
        with np.errstate(over="ignore"):
            scores = (np.float32(1.0) / (np.float32(1.0) + np.exp(-logits[start:stop]))).astype(np.float32)
        idx = np.flatnonzero(scores > confidence_threshold)
        idx = idx[np.lexsort((idx, -scores[idx]))][:TOPK_CANDIDATES]
        boxes_out.append(_decode_boxes(reg[start:stop][idx], anchors[idx]))
        scores_out.append(scores[idx])
        start = stop

    boxes = np.concatenate(boxes_out)
    scores = np.concatenate(scores_out)
    if len(scores) == 0:
        return Detections.empty()
    image_h, image_w = image_hw
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, image_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, image_h)
    finite = np.isfinite(boxes).all(axis=1)
    boxes, scores = boxes[finite], scores[finite]
    keep = nms_xyxy(boxes, scores, nms_threshold)[:DETECTIONS_PER_IMG]
    return Detections(boxes[keep].astype(np.float32), scores[keep].astype(np.float32))


def graph_outputs(
    cls_logits: np.ndarray, bbox_regression: np.ndarray, image_hw: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the serving graph returns for one image with these raw head outputs, (1, A, K) and (1, A, 4)."""
    boxes, scores, labels = [], [], []
    start = 0
    for anchors in make_anchors(*padded_hw(*image_hw)):
        stop = start + len(anchors)
        for k in range(cls_logits.shape[2]):
            level = 1.0 / (1.0 + np.exp(-cls_logits[0, start:stop, k]))
            idx = np.argsort(-level, kind="stable")[:TOPK_CANDIDATES]
            boxes.append(_decode_boxes(bbox_regression[0, start:stop][idx], anchors[idx]))
            scores.append(level[idx])
            labels.append(np.full(len(idx), k + 1, np.int64))
        start = stop
    height, width = image_hw
    clipped = np.clip(np.concatenate(boxes), 0, np.array([width, height, width, height], np.float32))
    return clipped[None], np.concatenate(scores)[None], np.concatenate(labels)[None]


def assert_same_candidates(got, want, *, min_boxes: int = 100, atol: float = 1e-4, atol_px: float = 0.05):
    """Two runs of the serving graph agree: (boxes, scores, labels), each with a batch dimension.

    Boxes are compared where the score stands clear of its neighbours, at least ``min_boxes`` of them: closer
    candidates may swap places or drop out of the top-k by kernel rounding alone.
    """
    np.testing.assert_array_equal(got[2], want[2])
    np.testing.assert_allclose(got[1], want[1], atol=atol)
    gap = want[1][:, :-1] - want[1][:, 1:]
    clear = np.pad(gap > atol, ((0, 0), (0, 1))) & np.pad(
        np.abs(gap) > atol, ((0, 0), (1, 0)), constant_values=True
    )
    assert clear.sum() >= min_boxes
    np.testing.assert_allclose(got[0][clear], want[0][clear], atol=atol_px)
