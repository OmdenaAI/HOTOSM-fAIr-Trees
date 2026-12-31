import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from reference_decoder import assert_same_candidates  # noqa: E402

from fair_trees.export import export_onnx_bytes  # noqa: E402
from fair_trees.params import THRESHOLDS_KEY, WINDOWS_KEY  # noqa: E402
from fair_trees.preprocess import resize_window  # noqa: E402
from fair_trees.serve import ort_run_fn  # noqa: E402
from fair_trees.train import build_model, torch_run_fn  # noqa: E402


def _spread_model(num_classes=1):
    torch.manual_seed(0)
    model = build_model(None, trainable_layers=0, num_classes=num_classes).eval()
    with torch.no_grad():  # the default head gives nearly equal scores
        model.head.classification_head.cls_logits.weight.normal_(0, 0.05)
    return model


@pytest.fixture(scope="module")
def exported():
    model = _spread_model()
    return model, export_onnx_bytes(model)


@pytest.mark.parametrize("hw", [(256, 256), (300, 420)])
def test_ort_matches_torch(exported, hw):
    model, data = exported
    rgb = np.random.default_rng(1).integers(0, 256, (*hw, 3), dtype=np.uint8)
    batch, _ = resize_window(rgb)
    got = ort_run_fn(ort.InferenceSession(data, providers=["CPUExecutionProvider"]))(batch)
    assert_same_candidates(got, torch_run_fn(model, torch.device("cpu"))(batch))


def test_a_file_with_raw_head_outputs_is_refused():
    """What exports before 0.3.0 look like; their outputs still need decoding."""
    names = ("cls_logits", "bbox_regression")
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="images")],
        get_outputs=lambda: [SimpleNamespace(name=n) for n in names],
    )
    with pytest.raises(ValueError, match="before 0.3.0; export it again from its checkpoint"):
        ort_run_fn(session)


def test_thresholds_travel_in_the_model_metadata(tmp_path):
    torch.manual_seed(0)
    ckpt = tmp_path / "best.pt"
    torch.save(build_model(None, trainable_layers=0).state_dict(), ckpt)
    out = tmp_path / "plain.onnx"
    subprocess.run([sys.executable, "-m", "fair_trees.export", str(ckpt), str(out)], check=True)
    meta = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).get_modelmeta()
    assert THRESHOLDS_KEY not in meta.custom_metadata_map

    (tmp_path / "thresholds.json").write_text(json.dumps({"tree": 0.175}))
    out = tmp_path / "picked.onnx"
    subprocess.run([sys.executable, "-m", "fair_trees.export", str(ckpt), str(out)], check=True)
    meta = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).get_modelmeta()
    assert json.loads(meta.custom_metadata_map[THRESHOLDS_KEY]) == {"tree": 0.175}
    assert WINDOWS_KEY not in meta.custom_metadata_map

    # the windows the thresholds were picked at travel with them
    (tmp_path / "windows.json").write_text(json.dumps({"window_m": 60.0, "group_window_m": 120.0}))
    out = tmp_path / "windows.onnx"
    subprocess.run([sys.executable, "-m", "fair_trees.export", str(ckpt), str(out)], check=True)
    meta = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).get_modelmeta()
    assert json.loads(meta.custom_metadata_map[WINDOWS_KEY]) == {"window_m": 60.0, "group_window_m": 120.0}


def test_export_k2_gives_candidates_of_both_classes(tmp_path):
    ckpt = tmp_path / "k2.pt"
    torch.save(_spread_model(num_classes=2).state_dict(), ckpt)
    out = tmp_path / "k2.onnx"
    subprocess.run([sys.executable, "-m", "fair_trees.export", str(ckpt), str(out)], check=True)
    batch, _ = resize_window(np.random.default_rng(2).integers(0, 256, (256, 256, 3), dtype=np.uint8))
    got = ort_run_fn(ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]))(batch)
    assert set(np.unique(got[2])) == {1, 2}
    assert_same_candidates(
        got, torch_run_fn(build_model(ckpt, trainable_layers=0), torch.device("cpu"))(batch)
    )


def test_cli_writes_onnx(tmp_path):
    torch.manual_seed(0)
    ckpt = tmp_path / "w.pt"
    torch.save(build_model(None, trainable_layers=0).state_dict(), ckpt)
    out = tmp_path / "m.onnx"
    subprocess.run([sys.executable, "-m", "fair_trees.export", str(ckpt), str(out)], check=True)
    onnx.checker.check_model(onnx.load(str(out)))
