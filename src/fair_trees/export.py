"""ONNX export of the serving graph: a window in, candidate boxes, scores and labels out."""

import argparse
import io
import json
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import onnx
import torch
from torchvision.models.detection import RetinaNet

from fair_trees.graph import ServingGraph
from fair_trees.params import INPUT_NAME, OUTPUT_NAMES, THRESHOLDS_KEY, WINDOWS_KEY
from fair_trees.train import build_model

OPSET = 17


def export_onnx_bytes(
    model: RetinaNet,
    *,
    opset: int = OPSET,
    thresholds: Mapping[str, float] | None = None,
    windows: Mapping[str, float] | None = None,
) -> bytes:
    """Export ``ServingGraph`` with dynamic batch, H, W and candidate count; returns the ONNX file bytes.

    ``thresholds`` (class name -> val-picked threshold, as train writes ``thresholds.json``) travel in the
    model's metadata under ``THRESHOLDS_KEY``, and ``windows`` (the val windows they were picked at, as
    ``windows.json``) under ``WINDOWS_KEY``; ``predict_session`` reads both."""
    graph = ServingGraph(model).eval().cpu()
    dummy = torch.zeros(1, 3, 800, 800)
    buf = io.BytesIO()
    with warnings.catch_warnings():
        # The legacy TorchScript exporter is chosen on purpose (dynamo=False); silence only its own
        # deprecation notices and torchvision's box code wrapping constants and traced sizes in tensors.
        warnings.filterwarnings("ignore", message="You are using the legacy TorchScript-based ONNX")
        warnings.filterwarnings("ignore", message="The feature will be removed")
        warnings.filterwarnings("ignore", message="torch.tensor results are registered as constants")
        warnings.filterwarnings("ignore", message="To copy construct from a tensor")
        torch.onnx.export(
            graph,
            (dummy,),
            buf,
            input_names=[INPUT_NAME],
            output_names=list(OUTPUT_NAMES),
            dynamic_axes={
                INPUT_NAME: {0: "batch", 2: "height", 3: "width"},
                **{name: {0: "batch", 1: "candidates"} for name in OUTPUT_NAMES},
            },
            opset_version=opset,
            dynamo=False,
        )
    proto = onnx.load_from_string(buf.getvalue())
    for key, values in ((THRESHOLDS_KEY, thresholds), (WINDOWS_KEY, windows)):
        if values:
            entry = proto.metadata_props.add()
            entry.key, entry.value = key, json.dumps({k: float(v) for k, v in values.items()})
    onnx.checker.check_model(proto)
    return proto.SerializeToString()


def checkpoint_thresholds(checkpoint: Path) -> dict[str, float] | None:
    """The ``thresholds.json`` training wrote beside a checkpoint, or None."""
    path = Path(checkpoint).with_name("thresholds.json")
    return json.loads(path.read_text()) if path.exists() else None


def checkpoint_windows(checkpoint: Path) -> dict[str, float] | None:
    """The ``windows.json`` (val windows the thresholds were picked at) beside a checkpoint, or None."""
    path = Path(checkpoint).with_name("windows.json")
    return json.loads(path.read_text()) if path.exists() else None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export a frozen-BN RetinaNet checkpoint to ONNX.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    model = build_model(args.checkpoint, trainable_layers=0)
    data = export_onnx_bytes(
        model,
        thresholds=checkpoint_thresholds(args.checkpoint),
        windows=checkpoint_windows(args.checkpoint),
    )
    args.out.write_bytes(data)
    print(f"{args.out} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
