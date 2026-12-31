# fair_trees

Tree and tree-group detection in RGB aerial imagery for HOT's [fAIr](https://github.com/hotosm/fAIr) platform. The
model is a torchvision RetinaNet (ResNet-50 FPN) that starts from DeepForest's tree-crown model
(`weecology/deepforest-tree`). This library holds what a fAIr model pack calls: chip preprocessing, sliding-window
prediction with ONNX Runtime (no torch), fine-tuning, evaluation and ONNX export. Predictions are a GeoJSON
FeatureCollection of box polygons, class 1 tree and class 2 tree_group.

## Install

The library is installed from GitHub, not PyPI. Replace `<ref>` with a release tag or a commit SHA.

```bash
pip install "fair-trees @ git+https://github.com/OmdenaAI/HOTOSM-fAIr-Trees@<ref>"         # serving only, no torch
pip install "fair-trees[train] @ git+https://github.com/OmdenaAI/HOTOSM-fAIr-Trees@<ref>"  # adds training and export
```

The serving core does not install ONNX Runtime: install `onnxruntime` next to it to build the session that
`predict_session` takes (the `test` extra includes it). The `train` extra pins `torch==2.11.0` and
`torchvision==0.26.0`. In a clone:

```bash
uv sync                          # serving core only
uv sync --extra train --extra test   # everything, CPU torch wheels
```

## Changes in 0.3.0

- The exported ONNX file takes an RGB window in [0, 1] (`image`, from `preprocess.resize_window`) and returns
  `boxes`, `scores` and `labels`: normalisation, padding, anchors, sigmoid, top 1,000 per class and level and
  box decoding are in the graph. The confidence threshold, NMS and window merging stay outside.
- A file exported by an earlier version is refused with an error: export it again from its checkpoint with
  `python -m fair_trees.export best.pt model.onnx`, `thresholds.json` and `windows.json` beside `best.pt`.
- A `RunFn` (`serve.ort_run_fn`, `train.torch_run_fn`) returns `(boxes, scores, labels)`;
  `decode.select_detections` replaces `decode.decode_retinanet_output` and `decode.make_anchors` is gone.

## Changes in 0.2.1

- `train.build_model` takes the checkpoint as bytes as well as a file path.
- `evaluate.class_scores` gives the precision, recall, F1 and label count of each class (tree, tree_group).
- The split, inference and training parameter parsers read the keys they know and skip the rest without a
  warning, so a fAIr payload can carry extra keys. A mistyped key is now ignored silently too, and its
  default is used.
- `fine_tune(..., point_crowns=True)` sizes bare OSM tree points with the start model's own detections (see
  [Per-tree crowns for tree points](#per-tree-crowns-for-tree-points)).

## Weights

The trained two-class model is on Hugging Face:
[`OmarHelmy/retinanet-tree-groups`](https://huggingface.co/OmarHelmy/retinanet-tree-groups), tag `v0.2.0`, with
`best.pt`, `model.onnx`, `thresholds.json`, `windows.json` and `config.json`. That `model.onnx` needs
fair_trees 0.2; for later versions export it again from `best.pt`. `experiments/DATA_SOURCES.md` lists their sha256 values.

## Licence

- Code: MIT (see `LICENSE`).
- Weights: CC-BY-NC-4.0, non-commercial use only, because part of their training data (the `restor/tcd-nc` tiles of
  OAM-TCD) is CC-BY-NC-4.0. The HOT labels they were fine-tuned on are (c) OpenStreetMap contributors, ODbL-1.0.

## Tests

```bash
uv run pytest -q                 # offline, CPU, no network
uv run pytest -m integration     # opt-in parity; needs weights/NEON.pt and tests/data_local/OSBS_029.tif
```

## Fine-tuning (what the fAIr pack calls)

```python
from pathlib import Path
from fair_trees.dataset import spatial_split
from fair_trees.train import fine_tune

chips = sorted(Path("chips").glob("OAM-*.tif"))
train_chips, val_chips = spatial_split(chips, val_ratio=0.2, seed=42)
result = fine_tune(
    train_chips,
    val_chips,
    Path("labels.geojson"),
    {"epochs": 10},
    weights=Path("base.pt"),
    out_dir=Path("run"),
)
print(result.best_checkpoint, result.best_metrics)
```

Calling `fine_tune` again on the same `out_dir` resumes an interrupted run, or returns the finished result.

### Per-tree crowns for tree points

Mappers usually give OSM tree points with no `diameter_crown`. By default each such point is a 4 m square and
any tree without a point is learned as background. With `fine_tune(..., point_crowns=True)` the start model
first detects trees over each train and val region, on the same `device` as training, with the windows of
`val_params` and the library's other inference defaults, decoding down to a score of 0.1. Each point then
takes the detection box that covers it (score at least 0.2, one detection per point, 3 to 9 m). A point
without one gets a square of the area's median detected crown, which falls back to 4 m below 30 matches.
Detections scoring at least 0.1 that overlap no label become ignore zones. They are not learned as
background. The sized labels, the ignore zones and the counts are written to `out_dir/point_crowns/`, and
`result.point_crowns` points there; a resumed run reuses them when the data, start weights and windows are
the same. This turns on only when some tree points lack a usable diameter and the file labels them rather
than masks them, i.e. when fewer than half of its tree points have a diameter. In Nungwi, a fine-tune on
these crowns gained +0.215 point F1 over the start model (unmapped crowns masked), level on point score with
a fine-tune on crown boxes drawn by an agentic annotation tool; in Kakuma, whose crowns vary more in size, it
gained +0.07.

## Integration tests

The opt-in parity tests need two local downloads (`weights/NEON.pt` and `tests/data_local/OSBS_029.tif`).
`experiments/DATA_SOURCES.md` lists the URLs, sha256 values and the download commands.

The DeepForest parity test needs `deepforest==2.1.0` (see `experiments/requirements.txt`) in its own
environment, `.venv-df`, and is run from there:
`.venv-df/bin/python -m pytest -m integration tests/integration/test_deepforest_parity.py`
(`.venv-df/Scripts/python.exe` on Windows).

See theory.md for the model facts and CLAUDE.md for the repository rules.
