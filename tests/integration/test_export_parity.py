"""Opt-in parity: ONNX vs torch candidates on NEON.pt."""

import numpy as np
import pytest

pytestmark = pytest.mark.integration
torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")

from reference_decoder import assert_same_candidates  # noqa: E402

from fair_trees.export import export_onnx_bytes  # noqa: E402
from fair_trees.preprocess import resize_window  # noqa: E402
from fair_trees.serve import ort_run_fn  # noqa: E402
from fair_trees.train import torch_run_fn  # noqa: E402


@pytest.fixture(scope="module")
def session(neon_model):
    return ort.InferenceSession(export_onnx_bytes(neon_model), providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("hw", [(400, 400), (256, 256), (300, 420), (800, 800), (800, 1088)])
def test_onnx_equals_torch(neon_model, session, sample_rgb, hw):
    reps = (-(-hw[0] // 400), -(-hw[1] // 400), 1)
    rgb = np.ascontiguousarray(np.tile(sample_rgb, reps)[: hw[0], : hw[1]])
    batch, _ = resize_window(rgb)
    want = torch_run_fn(neon_model, torch.device("cpu"))(batch)
    assert_same_candidates(ort_run_fn(session)(batch), want)
