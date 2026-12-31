from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
torch = pytest.importorskip("torch")

from reference_decoder import assert_same_candidates  # noqa: E402

from fair_trees.preprocess import resize_window  # noqa: E402
from fair_trees.train import build_model, torch_run_fn  # noqa: E402

WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "NEON.pt"  # as conftest's neon_model loads


def test_release_weights_grow_a_group_class_with_tree_outputs_unchanged(neon_model, sample_rgb):
    batch, _ = resize_window(sample_rgb)
    two = build_model(WEIGHTS, trainable_layers=0, num_classes=2)
    assert two.head.classification_head.num_classes == 2
    one_class = torch_run_fn(neon_model, torch.device("cpu"))(batch)
    boxes, scores, labels = torch_run_fn(two, torch.device("cpu"))(batch)
    tree = labels[0] == 1
    assert_same_candidates((boxes[:, tree], scores[:, tree], labels[:, tree]), one_class, atol=1e-5)
    assert scores[labels == 2].max() < 0.1  # the new group class starts near its 0.01 prior
