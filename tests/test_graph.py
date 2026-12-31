"""The serving graph against the independent numpy decoder, in torch with planted head outputs and as ONNX."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from reference_decoder import (  # noqa: E402
    TOPK_CANDIDATES,
    assert_same_candidates,
    decode_retinanet_output,
    graph_outputs,
    make_anchors,
    padded_hw,
)

from fair_trees.decode import select_detections  # noqa: E402
from fair_trees.export import OPSET, export_onnx_bytes  # noqa: E402
from fair_trees.graph import ServingGraph  # noqa: E402
from fair_trees.params import INPUT_NAME  # noqa: E402
from fair_trees.preprocess import preprocess_window, resize_window  # noqa: E402
from fair_trees.train import build_model  # noqa: E402

SIZES = [(800, 800), (800, 1333), (1333, 800), (800, 937)]  # the last three need padding
# P3 row 50, col 50, aspect 1.0, size 32 at an 800 x 800 input -> box [384, 384, 416, 416]
CENTRE_ANCHOR_800 = (50 * 100 + 50) * 9 + 3


class PlantedModel(torch.nn.Module):
    """The parts of a RetinaNet the graph reads, with given head outputs for one image size."""

    def __init__(self, cls_logits, bbox_regression):
        super().__init__()
        real = build_model(None, trainable_layers=0)
        self.anchor_generator, self.box_coder = real.anchor_generator, real.box_coder
        self.inputs = []
        self.backbone, self.head = torch.nn.Module(), torch.nn.Module()
        self.backbone.forward = self._features
        self.head.forward = lambda features: {
            "cls_logits": torch.from_numpy(cls_logits),
            "bbox_regression": torch.from_numpy(bbox_regression),
        }
        self.head.classification_head = SimpleNamespace(num_classes=cls_logits.shape[2])

    def _features(self, x):
        self.inputs.append(x)
        grid = [-(-n // 8) for n in x.shape[2:]]
        features = {}
        for level in range(5):
            features[str(level)] = torch.zeros(len(x), 1, *grid)
            grid = [-(-n // 2) for n in grid]
        return features


def _planted(hw, num_classes=1, planted=None, reg=None):
    n = sum(len(a) for a in make_anchors(*padded_hw(*hw)))
    cls = np.full((1, n, num_classes), -10.0, np.float32)
    box = np.zeros((1, n, 4), np.float32)
    for i, v in (planted or {}).items():
        cls[0, i] = v
    for i, v in (reg or {}).items():
        box[0, i] = v
    return cls, box


def _run(cls, box, hw):
    out = ServingGraph(PlantedModel(cls, box))(torch.zeros(1, 3, *hw))
    return [a[0].numpy() for a in out]


def test_planted_logit_decodes_to_its_anchor():
    boxes, scores, labels = _run(*_planted((800, 800), planted={CENTRE_ANCHOR_800: 5.0}), (800, 800))
    np.testing.assert_allclose(boxes[scores.argmax()], [384, 384, 416, 416], atol=1e-4)
    assert scores.max() == pytest.approx(1 / (1 + np.exp(-5.0)), abs=1e-6)
    assert boxes.dtype == scores.dtype == np.float32 and labels.dtype == np.int64


def test_dw_is_clamped_before_exp():
    idx = (50 * 200 + 50) * 9 + 3  # P3 row 50, col 50, aspect 1, size 32 at 800 x 1600
    cls, box = _planted((800, 1600), planted={idx: 5.0}, reg={idx: [0.0, 0.0, 5.0, 0.0]})
    boxes, scores, _ = _run(cls, box, (800, 1600))
    # clamp: w = 32 * 1000/16 = 2000 -> [-600, 1400] -> clipped x1 = 0; unclamped exp(5) would reach 1600
    np.testing.assert_allclose(boxes[scores.argmax()], [0, 384, 1400, 416], atol=1e-3)


def test_boxes_are_clipped_to_the_unpadded_image():
    idx = (50 * 120 + 119) * 9 + 3  # P3 row 50, last column at 800 x 960
    boxes, scores, _ = _run(*_planted((800, 937), planted={idx: 5.0}), (800, 937))
    np.testing.assert_allclose(boxes[scores.argmax()], [936, 384, 937, 416], atol=1e-4)


@pytest.mark.parametrize("hw", SIZES)
def test_candidates_equal_the_reference_in_the_same_order(hw):
    """Level by level, class by class, best first, 1000 per class and level: NMS breaks ties by this order."""
    n = sum(len(a) for a in make_anchors(*padded_hw(*hw)))
    rng = np.random.default_rng(0)
    cls = rng.permutation(np.linspace(-8, 3, 2 * n)).astype(np.float32).reshape(1, n, 2)
    box = rng.normal(0, 0.5, (1, n, 4)).astype(np.float32)
    model = PlantedModel(cls, box)
    got = [a.numpy() for a in ServingGraph(model)(torch.zeros(1, 3, *hw))]
    assert_same_candidates(got, graph_outputs(cls, box, hw), min_boxes=5000, atol=1e-6, atol_px=0.01)


def test_anchors_ignore_the_models_rounded_cell_anchors():
    """Training under bfloat16 autocast leaves the model's own cell anchors rounded."""
    n = sum(len(a) for a in make_anchors(800, 800))
    planted = {i: 5.0 for i in range(n - 9, n)}  # the largest anchors, at the last P7 location
    model = PlantedModel(*_planted((800, 800), planted=planted))
    exact = [c.clone() for c in model.anchor_generator.cell_anchors]
    model.anchor_generator.set_cell_anchors(torch.bfloat16, torch.device("cpu"))
    assert any((a != b).any() for a, b in zip(exact, model.anchor_generator.cell_anchors, strict=True))
    boxes, scores, _ = ServingGraph(model)(torch.zeros(1, 3, 800, 800))
    got = boxes[0][scores[0] > 0.9].numpy()
    want = np.clip(make_anchors(800, 800)[4][-9:], 0, 800)
    assert {tuple(b) for b in got} == {tuple(b) for b in want}


@pytest.mark.parametrize("shape", [(256, 256), (300, 351), (100, 1000)])
def test_input_stage_equals_preprocess_window(shape):
    rgb = np.random.default_rng(0).integers(0, 256, (*shape, 3), dtype=np.uint8)
    want, scale = preprocess_window(rgb)
    window, _ = resize_window(rgb)
    model = PlantedModel(*_planted((scale.resized_height, scale.resized_width)))
    ServingGraph(model)(torch.from_numpy(window))
    [seen] = model.inputs
    assert seen.shape == want.shape
    np.testing.assert_allclose(seen.numpy(), want, atol=1e-6)


@pytest.fixture(scope="module", params=[1, 2], ids=["tree", "tree+group"])
def exported(request):
    """A seeded model whose class head spreads its scores over the thresholds: (classes, ONNX bytes)."""
    torch.manual_seed(0)
    model = build_model(None, trainable_layers=0, num_classes=request.param).eval()
    with torch.no_grad():  # the default head prior (0.01) puts every score far below any threshold
        model.head.classification_head.cls_logits.weight.normal_(0, 0.05)
        model.head.classification_head.cls_logits.bias.fill_(-3.0)
    return request.param, export_onnx_bytes(model)


def _session_with_raw_head(data):
    """The exported file with the head's raw outputs, which the decoding reads, as two more outputs."""
    m = onnx.load_from_string(data)
    producer = {name: node for node in m.graph.node for name in node.output}
    [cls_logits] = [node.input[0] for node in m.graph.node if node.op_type == "Sigmoid"]
    gather = next(node for node in m.graph.node if node.op_type == "GatherElements")
    bbox_regression = producer[gather.input[0]].input[0]  # a level's slice of the regression output
    for name in (cls_logits, bbox_regression):
        m.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])


def _assert_same_detections(got, want):
    """The same boxes and scores, paired by box: equal scores within rounding may swap places."""
    assert len(got.scores) == len(want.scores) > 0
    gaps = np.abs(got.boxes[:, None] - want.boxes[None]).max(axis=2)
    pair = gaps.argmin(axis=1)
    assert sorted(pair) == list(range(len(pair)))
    np.testing.assert_allclose(got.boxes, want.boxes[pair], atol=0.01)
    np.testing.assert_allclose(got.scores, want.scores[pair], atol=1e-5)


@pytest.mark.parametrize("hw", SIZES)
def test_onnx_detections_equal_the_reference_decoder(exported, hw):
    num_classes, data = exported
    session = _session_with_raw_head(data)
    input_hw = padded_hw(*hw)
    per_level = [min(TOPK_CANDIDATES, len(a)) for a in make_anchors(*input_hw)]
    images = np.random.default_rng(1).random((2, 3, *hw), np.float32)
    for batch in (1, 2):
        boxes, scores, labels, cls, reg = session.run(None, {INPUT_NAME: images[:batch]})
        assert scores.shape == labels.shape == (batch, num_classes * sum(per_level))
        assert boxes.shape == (*scores.shape, 4)
        for i, class_index, threshold in product(range(batch), range(num_classes), (0.0, 0.01, 0.175)):
            _assert_same_detections(
                select_detections(boxes[i], scores[i], labels[i], threshold, 0.05, class_index),
                decode_retinanet_output(cls[i], reg[i], input_hw, hw, threshold, 0.05, class_index),
            )


def test_graph_contract(exported):
    _, data = exported
    m = onnx.load_from_string(data)
    onnx.checker.check_model(m, full_check=True)
    assert next(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")) == OPSET == 17

    def signature(value):
        tensor = value.type.tensor_type
        return value.name, tensor.elem_type, [d.dim_param or d.dim_value for d in tensor.shape.dim]

    float32, int64 = onnx.TensorProto.FLOAT, onnx.TensorProto.INT64
    assert [signature(v) for v in m.graph.input] == [("image", float32, ["batch", 3, "height", "width"])]
    assert [signature(v) for v in m.graph.output] == [
        ("boxes", float32, ["batch", "candidates", 4]),
        ("scores", float32, ["batch", "candidates"]),
        ("labels", int64, ["batch", "candidates"]),
    ]
    ops = {node.op_type for node in m.graph.node}
    assert "TopK" in ops and "NonMaxSuppression" not in ops
