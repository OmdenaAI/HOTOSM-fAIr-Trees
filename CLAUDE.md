# CLAUDE.md

Rules for agents working in this repo.

- The serving path (`fair_trees.{params,georef,preprocess,decode,postprocess,serve}`) imports numpy,
  Pillow, rasterio, pyproj and the stdlib only. `tests/test_imports.py` enforces it.
- Model space never uses CRS: `decode.py` works in pixels; `georef.py` knows nothing about tensors.
- Preprocessing order is scale to [0, 1] -> resize (PIL bilinear, short side 800, max 1333) -> normalise -> pad
  to 32 with 0. `resize_window` is the only resize; training and serving both call it. The last two steps run
  inside `ServingGraph` when serving and in `preprocess_window` when training; `tests/test_graph.py` ties them.
- Anchors, sigmoid, top-k and box decoding live only in `graph.py` (`ServingGraph`): the ONNX file is exported
  from it and `torch_run_fn` runs it. Threshold, NMS and merging stay outside. `tests/reference_decoder.py` is
  an independent copy to test against; never import it from `src/`.
- Matching is Hungarian with IoU > 0.4 (strict).
- torch/torchvision are pinned with `==`; rerun `pytest -m integration` on any bump.
- Anything a mapper's fine-tune or serving needs lives in `src/fair_trees/`; one-off base-training code
  lives in `experiments/` (not installed).
- Tag claims in theory.md and docs as [V] verified, [P] proposed, [?] unknown.
- `docs/` is local only: never `git add` it. Commit messages carry no Co-Authored-By/Claude-Session lines.
- td-hot (no LICENSE) is a reference for structure only; never copy its code.
- `fair_trees.dataset` and `fair_trees.augment` are torch-free; only `train.py`, `graph.py` and
  `export.py` import torch.
- `src/` never imports mlflow, yaml, shapely, geopandas or huggingface_hub; those are experiments-only.
- `plan_epoch` must stay a pure function of (regions, cfg, seed, epoch); never store RNG state for resume.
- Never delete a checkpoint before the next one exists on disk with the right size.

Commands: `uv sync --extra train --extra test`, `uv run pytest -q`, `uv run pytest -m integration`,
`uv run ruff check . && uv run ruff format --check .`.
