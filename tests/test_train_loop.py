import csv
import dataclasses
import json
import logging
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

import fair_trees.train as T  # noqa: E402
from fair_trees.dataset import load_regions, plan_epoch  # noqa: E402
from fair_trees.params import AugmentParams, InferenceParams, TrainParams  # noqa: E402

X0 = Y0 = 2**19
CFG = TrainParams(
    epochs=3,
    batch_size=2,
    samples_per_epoch=6,
    patience=2,
    ckpt_every_min=1e3,
    amp=False,
    augment=AugmentParams(downscale=False),
)
KEYS = ("epoch", "sampler/plan_sha256", "sampler/sample_ids_sha256", "val/f1_max", "improved")


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("weights") / "start.pt"
    torch.save(T.build_model(None, trainable_layers=0).state_dict(), path)
    return path


@pytest.fixture(scope="module")
def weights_k2(tmp_path_factory):
    """Two-class start weights with the thresholds and windows a fine-tune writes beside its best.pt."""
    d = tmp_path_factory.mktemp("weights_k2")
    torch.manual_seed(0)
    torch.save(T.build_model(None, trainable_layers=0, num_classes=2).state_dict(), d / "best.pt")
    (d / "thresholds.json").write_text(json.dumps({"tree": 0.2, "tree_group": 0.15}))
    (d / "windows.json").write_text(json.dumps({"window_m": 60.0, "group_window_m": 100.0}))
    return d / "best.pt"


@pytest.fixture
def regions(write_region):
    d = write_region("t", tiles=((0, 0), (1, 0)), boxes_px=[(30, 30, 60, 70)])
    write_region("v", tiles=((4, 0),), boxes_px=[(30, 30, 60, 70)], split="val")
    rs = load_regions(d.parent)
    return [r for r in rs if r.split == "train"], [r for r in rs if r.split == "val"]


class Script:
    """A cheap loss and scripted val metrics per epoch; optionally 'kills' the runtime at a training forward
    call (the no-grad forward calls of the val loss are not counted)."""

    def __init__(self, f1s, kill_at=None):
        self.f1s, self.kill_at, self.calls = list(f1s), kill_at, 0

    def forward_loss(self, model, images, image_sizes, targets):
        w = model.head.classification_head.cls_logits.weight
        losses = {"classification": (w * 0).sum() + 1.0, "bbox_regression": (w * 0).sum()}
        if not torch.is_grad_enabled():  # the val loss pass
            return losses
        self.calls += 1
        if self.kill_at is not None and self.calls == self.kill_at:
            raise KeyboardInterrupt("runtime killed")
        return losses

    def validate(self, model, device, units, params, epoch):
        f1 = self.f1s[min(epoch, len(self.f1s) - 1)]
        return {"f1_max": f1, "conf_at_max": 0.3, "ap40": f1, "aoi_f1": f1, "seconds": 0.01}


def _run(monkeypatch, script, regions, weights, out, cfg=CFG, **kw):
    monkeypatch.setattr(T, "forward_loss", script.forward_loss)
    monkeypatch.setattr(T, "_validate", script.validate)
    return T.train(
        cfg, *regions, weights=weights, out_dir=out, num_workers=0, tmp_dir=out.parent / "tmp", **kw
    )


def _view(history):
    return [{k: h[k] for k in KEYS} for h in history]


def test_validation_uses_the_given_params_and_defaults_to_40_m(monkeypatch, regions, weights, tmp_path):
    seen = []
    script = Script([0.5])
    validate = script.validate
    script.validate = lambda model, device, units, params, epoch: (
        seen.append(params) or validate(model, device, units, params, epoch)
    )
    cfg = dataclasses.replace(CFG, epochs=1)
    _run(monkeypatch, script, regions, weights, tmp_path / "default", cfg=cfg)
    given = InferenceParams(window_m=60.0)
    _run(monkeypatch, script, regions, weights, tmp_path / "given", cfg=cfg, val_params=given)
    assert seen == [InferenceParams(), given] and seen[0].window_m == 40.0


def test_early_stopping_best_and_logs(monkeypatch, regions, weights, tmp_path):
    seen = []
    cfg = dataclasses.replace(CFG, epochs=5, patience=1)
    script = Script([0.50, 0.60, 0.603, 0.603, 0.70])
    res = _run(
        monkeypatch,
        script,
        regions,
        weights,
        tmp_path / "run",
        cfg=cfg,
        on_epoch_end=lambda m, e: seen.append((e, m)),
    )
    # epoch 2 is within min_delta of 0.60 but has a higher AP, so it improves; epoch 3 does not, and stops
    assert [h["improved"] for h in res.history] == [True, True, True, False]
    assert res.best_metrics["val/f1_max"] == 0.603 and res.best_checkpoint.name == "best.pt"
    assert len(torch.load(res.best_checkpoint, weights_only=True)) == 301  # weights only
    assert [e for e, _ in seen] == [0, 1, 2, 3]
    assert all(isinstance(v, float) for _, m in seen for v in m.values())
    expected = {
        "train/loss_cls",
        "train/loss_reg",
        "train/l2sp",
        "train/lr",
        "train/samples_per_s",
        "val/f1_max",
        "val/ap40",
        "val/seconds",
        "sampler/region_repeat_max",
    }
    assert expected <= set(seen[0][1])
    lrs = [m["train/lr"] for _, m in seen]
    assert all(a > b for a, b in zip(lrs, lrs[1:], strict=False))  # cosine over the planned total steps
    with (tmp_path / "run" / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and rows[2]["improved"] == "True"


class SteepScript(Script):
    """A loss whose gradient on the class logits' weight is 1000 everywhere."""

    def forward_loss(self, model, images, image_sizes, targets):
        w = model.head.classification_head.cls_logits.weight
        return {"classification": (w * 1000).sum(), "bbox_regression": (w * 0).sum()}


def _weight_change(weights, best):
    start, end = torch.load(weights, weights_only=True), torch.load(best, weights_only=True)
    return max((end[k].float() - start[k].float()).norm().item() for k in start)


def test_max_grad_norm_clips_the_step(monkeypatch, regions, weights, tmp_path):
    cfg = dataclasses.replace(CFG, epochs=1, weight_decay=0.0, learning_rate=1e-3)
    free = _run(monkeypatch, SteepScript([0.5]), regions, weights, tmp_path / "free", cfg=cfg)
    clipped_cfg = dataclasses.replace(cfg, max_grad_norm=1e-3)
    clipped = _run(monkeypatch, SteepScript([0.5]), regions, weights, tmp_path / "clip", cfg=clipped_cfg)
    # 3 SGD steps with momentum 0.9 move a weight at most lr * max_grad_norm * (1 + 1.9 + 2.71)
    assert _weight_change(weights, clipped.best_checkpoint) < 1e-3 * 1e-3 * 5.61 * 1.01
    assert _weight_change(weights, free.best_checkpoint) > 1.0


@pytest.mark.parametrize("ckpt_every_min", [1e-9, 1e3])  # mid-epoch checkpoints vs epoch-end only
def test_resume_replays_the_same_samples(monkeypatch, regions, weights, tmp_path, ckpt_every_min):
    cfg = dataclasses.replace(CFG, ckpt_every_min=ckpt_every_min)
    ref = _run(monkeypatch, Script([0.1, 0.2, 0.3]), regions, weights, tmp_path / "ref", cfg=cfg)
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, Script([0.1, 0.2, 0.3], kill_at=5), regions, weights, tmp_path / "res", cfg=cfg)
    res = _run(monkeypatch, Script([0.1, 0.2, 0.3]), regions, weights, tmp_path / "res", cfg=cfg)
    assert _view(res.history) == _view(ref.history)


def test_changed_config_is_refused(monkeypatch, regions, weights, tmp_path):
    out = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, Script([0.1] * 3, kill_at=4), regions, weights, out)
    other = dataclasses.replace(CFG, learning_rate=5e-3)
    with pytest.raises(ValueError, match="config"):
        _run(monkeypatch, Script([0.1] * 3), regions, weights, out, cfg=other)
    assert (
        len(_run(monkeypatch, Script([0.1] * 3), regions, weights, out, cfg=other, force=True).history) == 3
    )


def test_fresh_start_refuses_a_used_run_dir(monkeypatch, regions, weights, tmp_path):
    out = tmp_path / "run"
    _run(monkeypatch, Script([0.1, 0.2, 0.3]), regions, weights, out)
    with pytest.raises(ValueError, match="resume"):
        _run(monkeypatch, Script([0.1] * 3), regions, weights, out, resume=False)


def test_finished_run_returns_without_training(monkeypatch, regions, weights, tmp_path):
    out = tmp_path / "run"
    first = _run(monkeypatch, Script([0.1, 0.2, 0.3]), regions, weights, out)
    best_bytes = first.best_checkpoint.read_bytes()
    again = Script([0.9] * 3)
    second = _run(monkeypatch, again, regions, weights, out)
    assert again.calls == 0 and _view(second.history) == _view(first.history)
    assert second.best_checkpoint.read_bytes() == best_bytes


def test_no_val_regions_keeps_last(monkeypatch, regions, weights, tmp_path, caplog):
    script = Script([0.0])
    monkeypatch.setattr(T, "forward_loss", script.forward_loss)
    with caplog.at_level(logging.WARNING, logger="fair_trees.train"):
        res = T.train(
            CFG,
            regions[0],
            [],
            weights=weights,
            out_dir=tmp_path / "run",
            num_workers=0,
            tmp_dir=tmp_path / "tmp",
        )
    assert len(res.history) == 3 and all(h["improved"] for h in res.history)
    assert "val" in caplog.text


def test_no_train_regions_is_an_error(weights, tmp_path):
    with pytest.raises(ValueError, match="train"):
        T.train(CFG, [], [], weights=weights, out_dir=tmp_path / "run")


def test_fine_tune_on_fair_chips(monkeypatch, write_oam_chip, geo, weights, tmp_path):
    chips = [
        write_oam_chip(4 * X0 + i, 4 * Y0, 22) for i in range(4)
    ]  # z22: outside the default zoom weights
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps(geo.feature_collection([geo.box_polygon((5, 5, 15, 15))])))  # no "label"
    script = Script([0.2, 0.3])
    monkeypatch.setattr(T, "forward_loss", script.forward_loss)
    monkeypatch.setattr(T, "_validate", script.validate)
    res = T.fine_tune(
        chips[:3],
        chips[3:],
        labels,
        {"epochs": 2, "batch_size": 2, "amp": False},
        weights=weights,
        out_dir=tmp_path / "ft",
        num_workers=0,
        tmp_dir=tmp_path / "tmp",
    )
    assert len(res.history) == 2 and script.calls == 4  # 3 train chips per epoch at batch 2: 2 steps
    assert res.history[0]["sampler/draws/zoom/22"] == 3.0


def test_fine_tune_keeps_k1_unless_asked(monkeypatch, write_oam_chip, geo, weights, tmp_path):
    chips = [write_oam_chip(4 * X0 + i, 4 * Y0, 22) for i in range(3)]
    labels = tmp_path / "labels.geojson"
    fc = geo.feature_collection([geo.box_polygon((5, 5, 15, 15))])
    fc["features"] += geo.feature_collection([geo.box_polygon((40, 40, 90, 90))], label=2)["features"]
    labels.write_text(json.dumps(fc))
    monkeypatch.setattr(T, "_validate", Script([0.2]).validate)
    hp = {"epochs": 1, "batch_size": 2, "samples_per_epoch": 2, "amp": False}
    for name, extra, k in (("k1", {}, 1), ("k2", {"num_classes": 2}, 2)):
        res = T.fine_tune(
            chips[:2],
            chips[2:],
            labels,
            hp | extra,
            weights=weights,
            out_dir=tmp_path / name,
            num_workers=0,
            tmp_dir=tmp_path / "tmp",
        )
        state = torch.load(res.best_checkpoint, weights_only=True)
        assert T.checkpoint_num_classes(state) == k


def test_fine_tune_crops_up_to_80_m_for_one_or_two_classes(
    monkeypatch, write_oam_chip, geo, weights, tmp_path
):
    # 120 m crops for a two-class model cost 0.017 tree F1 on held-out HOT test against 80 m
    # (paired [+0.008, +0.026]) for -0.01 to -0.02 group F1, so both class counts keep the 80 m default.
    chips = [write_oam_chip(4 * X0 + i, 4 * Y0, 22) for i in range(2)]
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps(geo.feature_collection([geo.box_polygon((5, 5, 15, 15))])))
    seen = []
    monkeypatch.setattr(T, "train", lambda cfg, *a, **k: seen.append(cfg.augment.crop_m))
    k2 = tmp_path / "k2.pt"
    torch.save(T.build_model(None, trainable_layers=0, num_classes=2).state_dict(), k2)
    for hp, start in (
        ({}, weights),
        ({"num_classes": 2}, weights),
        ({}, k2),
        ({"num_classes": 2, "augment": {"crop_m": [30, 60]}}, weights),
    ):
        T.fine_tune(chips[:1], chips[1:], labels, hp, weights=start, out_dir=tmp_path / "ft")
    assert seen == [(30.0, 80.0), (30.0, 80.0), (30.0, 80.0), (30.0, 60.0)]


def test_new_group_class_without_group_labels_is_refused(monkeypatch, regions, weights, tmp_path):
    script = Script([0.1])
    cfg = dataclasses.replace(CFG, num_classes=2)  # tree-only start weights: the group rows would be new
    with pytest.raises(ValueError, match="tree_group"):
        _run(monkeypatch, script, regions, weights, tmp_path / "run", cfg=cfg)
    assert script.calls == 0 and not (tmp_path / "run").exists()


def _with(script, seen=None, **extra):
    """`script.validate` that also records how many units each class got and adds `extra` metrics."""
    validate = script.validate

    def wrapped(model, device, units, params, epoch):
        if seen is not None:
            seen.append({name: len(us) for name, us in units.items()})
        return validate(model, device, units, params, epoch) | extra

    script.validate = wrapped
    return script


ONE_EPOCH = dataclasses.replace(CFG, epochs=1)


def test_trained_group_class_is_kept_on_tree_only_data(monkeypatch, regions, weights_k2, tmp_path, caplog):
    seen = []
    script = _with(Script([0.5]), seen)
    with caplog.at_level(logging.WARNING, logger="fair_trees.train"):
        res = _run(monkeypatch, script, regions, weights_k2, tmp_path / "run", cfg=ONE_EPOCH)
    assert T.checkpoint_num_classes(torch.load(res.best_checkpoint, weights_only=True)) == 2
    assert "tree_group" in caplog.text  # the log says the group class is kept, not trained
    assert seen == [{"tree": 1, "tree_group": 0}]  # val scores trees only


def test_unlabelled_class_keeps_the_start_weights_threshold_and_window(
    monkeypatch, regions, weights_k2, tmp_path
):
    out = tmp_path / "run"
    script = _with(Script([0.5]), threshold_tree=0.25)
    res = _run(monkeypatch, script, regions, weights_k2, out, cfg=ONE_EPOCH)
    expected = {"tree": pytest.approx(0.25), "tree_group": pytest.approx(0.15)}
    assert res.thresholds == expected
    assert json.loads((out / "thresholds.json").read_text()) == expected
    # trees were picked at the val window (40 m); the group threshold holds at the start weights' window
    assert json.loads((out / "windows.json").read_text()) == {"window_m": 40.0, "group_window_m": 100.0}
    again = _run(monkeypatch, Script([0.9]), regions, weights_k2, out, cfg=ONE_EPOCH)  # the finished run
    assert again.thresholds == expected


def test_tree_only_val_of_a_two_class_model_uses_the_two_class_prior(
    monkeypatch, regions, weights_k2, tmp_path
):
    _stub_reports(monkeypatch, {"src": (0.4, 0.3)})  # too few val boxes to pick from: the prior
    monkeypatch.setattr(T, "forward_loss", Script([]).forward_loss)
    res = T.train(
        ONE_EPOCH,
        *regions,
        weights=weights_k2,
        out_dir=tmp_path / "run",
        num_workers=0,
        tmp_dir=tmp_path / "t",
    )
    assert res.thresholds == {"tree": 0.2, "tree_group": 0.15}


def _group_only_dataset(write_oam_chip, geo, tmp_path):
    """Three z22 chips and the labels of a dataset whose one class is tree_group, as fAIr stamps them."""
    chips = [write_oam_chip(4 * X0 + i, 4 * Y0, 22) for i in range(3)]
    labels = tmp_path / "labels.geojson"
    group = geo.feature_collection([geo.box_polygon((5, 5, 60, 60))], tags={"natural": "tree_group"}, label=1)
    labels.write_text(json.dumps(group))
    return chips, labels


def test_group_only_dataset_trains_groups_and_keeps_trees(
    monkeypatch, write_oam_chip, geo, weights_k2, tmp_path
):
    chips, labels = _group_only_dataset(write_oam_chip, geo, tmp_path)
    seen = []
    script = _with(Script([0.5]), seen, threshold_tree_group=0.25)
    monkeypatch.setattr(T, "forward_loss", script.forward_loss)
    monkeypatch.setattr(T, "_validate", script.validate)
    res = T.fine_tune(
        chips[:2],
        chips[2:],
        labels,
        {"epochs": 1, "batch_size": 2, "amp": False},
        weights=weights_k2,
        out_dir=tmp_path / "ft",
        num_workers=0,
        tmp_dir=tmp_path / "tmp",
    )
    assert seen == [{"tree": 0, "tree_group": 1}]
    assert res.thresholds == {"tree": pytest.approx(0.2), "tree_group": pytest.approx(0.25)}
    windows = {"window_m": 60.0, "group_window_m": 120.0}  # the start weights' tree window, val's for groups
    assert json.loads((tmp_path / "ft" / "windows.json").read_text()) == windows


def test_data_that_labels_no_class_of_the_model_is_refused(
    monkeypatch, write_oam_chip, geo, weights, tmp_path
):
    chips, labels = _group_only_dataset(write_oam_chip, geo, tmp_path)
    script = Script([0.5])
    monkeypatch.setattr(T, "forward_loss", script.forward_loss)
    with pytest.raises(ValueError, match="labels"):  # tree-only weights, tree_group-only labels
        T.fine_tune(chips[:2], chips[2:], labels, {"epochs": 1}, weights=weights, out_dir=tmp_path / "ft")
    assert script.calls == 0 and not (tmp_path / "ft").exists()


def _box(geo, box_px, **properties):
    return geo.feature_collection([geo.box_polygon(box_px)], **properties)["features"][0]


def _sized_tree(geo, xy_px):
    return geo.point_feature(xy_px, tags={"natural": "tree", "diameter_crown": "6"})


FAR_PX = (2000, 2000, 2010, 2010)  # z20 pixels: tiles south-east of every chip below


def _ring_feature(ring, **properties):
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": properties,
    }


def _square(x, y, side):
    return [[x, y], [x + side, y], [x + side, y + side], [x, y + side], [x, y]]


# pyproj maps coordinates outside longitude and latitude range to inf
IN_METRES = _ring_feature(_square(500_000.0, 930_000.0, 10.0))  # a UTM polygon written as if lon/lat
POINT_IN_METRES = {
    "type": "Feature",
    "geometry": {"type": "Point", "coordinates": [500_000.0, 930_000.0]},
    "properties": {"natural": "tree"},
}
LATITUDE_95 = _ring_feature(_square(10.0, 95.0, 0.1))
# affine warns as it turns those inf coordinates into NaN pixel boxes
OUT_OF_RANGE_WARNING = pytest.mark.filterwarnings(
    "ignore:invalid value encountered in multiply:RuntimeWarning"
)


@pytest.mark.parametrize(
    "features",
    [
        pytest.param(lambda geo: [_box(geo, FAR_PX)], id="outside-every-chip"),
        pytest.param(lambda geo: [_box(geo, (200, 20, 210, 30))], id="on-the-val-chip-only"),
        pytest.param(
            # three of four trees have a size, so the unsized one on the train chips is masked, not labelled
            lambda geo: (
                [_sized_tree(geo, (2000 + 20 * i, 2000)) for i in range(3)]
                + [geo.point_feature((20, 20), tags={"natural": "tree"})]
            ),
            id="only-a-masked-point-on-the-chips",
        ),
        pytest.param(
            # a tree-only model trains no tree_group: the group on the chips is no label for it
            lambda geo: [_box(geo, FAR_PX), _box(geo, (5, 5, 60, 60), label=2)],
            id="only-a-group-on-the-chips-of-a-tree-only-model",
        ),
        pytest.param(lambda geo: [IN_METRES], id="a-polygon-in-projected-metres", marks=OUT_OF_RANGE_WARNING),
        pytest.param(
            lambda geo: [POINT_IN_METRES], id="a-point-in-projected-metres", marks=OUT_OF_RANGE_WARNING
        ),
    ],
)
def test_labels_on_no_train_chip_are_refused(monkeypatch, write_oam_chip, geo, weights, tmp_path, features):
    chips = [write_oam_chip(4 * X0 + i, 4 * Y0, 22) for i in range(4)]  # z20 pixels x 0..256, y 0..64
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": features(geo)}))
    script = Script([0.5])
    monkeypatch.setattr(T, "forward_loss", script.forward_loss)
    monkeypatch.setattr(T, "_validate", script.validate)
    with pytest.raises(
        ValueError, match="no label of the model's classes .* falls on any train chip.*Check that the labels"
    ):
        T.fine_tune(chips[:3], chips[3:], labels, {"epochs": 1}, weights=weights, out_dir=tmp_path / "ft")
    assert script.calls == 0 and not (tmp_path / "ft").exists()


@pytest.mark.parametrize(
    "features",
    [
        pytest.param(lambda geo: [_box(geo, (330, 10, 340, 20))], id="a-polygon"),
        pytest.param(lambda geo: [geo.point_feature((335, 15), tags={"natural": "tree"})], id="a-tree-point"),
        pytest.param(
            lambda geo: [_box(geo, (330, 10, 340, 20)), LATITUDE_95],
            id="and-one-out-of-range",
            marks=OUT_OF_RANGE_WARNING,
        ),
    ],
)
def test_one_labelled_train_chip_among_empty_ones_trains(
    monkeypatch, write_oam_chip, geo, weights, tmp_path, features
):
    # two separate train mosaics (two regions) and a val chip; only the second mosaic has a label
    chips = [write_oam_chip(4 * X0 + i, 4 * Y0, 22) for i in (0, 1, 5, 6, 10)]
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": features(geo)}))
    script = Script([0.5])
    monkeypatch.setattr(T, "forward_loss", script.forward_loss)
    monkeypatch.setattr(T, "_validate", script.validate)
    res = T.fine_tune(
        chips[:4],
        chips[4:],
        labels,
        {"epochs": 1, "batch_size": 2, "amp": False},
        weights=weights,
        out_dir=tmp_path / "ft",
        num_workers=0,
        tmp_dir=tmp_path / "tmp",
    )
    assert len(res.history) == 1 and script.calls == 2


def test_fine_tune_refuses_to_resume_on_changed_data(monkeypatch, write_oam_chip, geo, weights, tmp_path):
    chips = [write_oam_chip(4 * X0 + i, 4 * Y0, 22) for i in range(4)]
    labels = tmp_path / "labels.geojson"
    labels.write_text(json.dumps(geo.feature_collection([geo.box_polygon((5, 5, 15, 15))])))
    script = Script([0.2, 0.3])
    monkeypatch.setattr(T, "forward_loss", script.forward_loss)
    monkeypatch.setattr(T, "_validate", script.validate)

    def run(train_chips, val_chips):
        return T.fine_tune(
            train_chips,
            val_chips,
            labels,
            {"epochs": 2, "batch_size": 2, "amp": False},
            weights=weights,
            out_dir=tmp_path / "ft",
            num_workers=0,
            tmp_dir=tmp_path / "tmp",
        )

    first = run(chips[:3], chips[3:])
    assert run(chips[:3], chips[3:]).history == first.history and script.calls == 4  # same data: finished run
    with pytest.raises(ValueError, match="manifest hash changed"):
        run(chips[:2], chips[2:])  # a chip moved from train to val
    labels.write_text(json.dumps(geo.feature_collection([geo.box_polygon((5, 5, 25, 25))])))
    with pytest.raises(ValueError, match="manifest hash changed"):
        run(chips[:3], chips[3:])


@pytest.mark.parametrize("saved_enabled", [False, True])
def test_scaler_state_crosses_amp_modes(saved_enabled):
    # a run saved on CPU or with bf16 (disabled scaler) resumes under fp16 (enabled), and the reverse
    saved = torch.amp.GradScaler("cpu", enabled=saved_enabled).state_dict()
    target = torch.amp.GradScaler("cpu", enabled=not saved_enabled)
    T._load_scaler_state(target, saved)
    assert target.is_enabled() is not saved_enabled


def test_forced_fresh_start_supersedes_the_old_run(monkeypatch, regions, weights, tmp_path, caplog):
    out = tmp_path / "run"
    first = _run(monkeypatch, Script([0.1, 0.2, 0.3]), regions, weights, out)
    old_names = sorted(p.name for p in out.iterdir() if p.is_file())
    with caplog.at_level(logging.WARNING, logger="fair_trees.train"):
        second = _run(monkeypatch, Script([0.4, 0.5, 0.6]), regions, weights, out, resume=False, force=True)
    assert sorted(p.name for p in (out / "superseded-0").iterdir()) == old_names
    assert "superseded-0" in caplog.text
    assert first.last_checkpoint.name in {p.name for p in out.glob("ckpt-*.pt")}  # the new run's own
    assert [h["val/f1_max"] for h in second.history] == [0.4, 0.5, 0.6]


def test_resume_without_a_readable_checkpoint_is_refused(monkeypatch, regions, weights, tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    for name in (T.checkpoint_name(0, 2), T.checkpoint_name(1, 0)):
        (out / name).write_bytes(b"not a checkpoint")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    script = Script([0.1] * 3)
    with pytest.raises(RuntimeError, match="no readable checkpoint"):
        _run(monkeypatch, script, regions, weights, out)
    assert script.calls == 0 and {p.name: p.read_bytes() for p in out.iterdir()} == before


def _stub_reports(monkeypatch, by_source):
    """``by_source`` maps a source, or ``(source, class_index)``, to the (f1_max, ap40) it reports."""
    calls = []

    def fake_evaluate_units(run_fn, units, params, *, class_index=0):
        calls.append([u.meta["source"] for u in units])
        source = units[0].meta["source"]
        f1, ap = by_source.get((source, class_index)) or by_source[source]
        picks = {"big": 0.25, "big2": 0.25, "mid": 0.225}  # sources with enough boxes to pick
        pick_sweep = [{"threshold": picks[source], "f1": f1}] if source in picks else []
        rows = [{"tp": 300, "fn": 0}] if source in picks else []
        return SimpleNamespace(
            f1_max=f1, conf_at_max=0.3, ap40=ap, aoi_f1=f1, units=rows, pick_sweep=pick_sweep
        )

    monkeypatch.setattr(T, "evaluate_units", fake_evaluate_units)
    monkeypatch.setattr(T, "torch_run_fn", lambda model, device: None)
    return calls


def _units(*sources):
    return [SimpleNamespace(meta={"source": s}) for s in sources]


def test_validate_balances_sources(monkeypatch):
    calls = _stub_reports(monkeypatch, {"a": (0.8, 0.6), "b": (0.2, 0.4)})

    units = {"tree": _units("a", "b", "a", "b")}
    v = T._validate(torch.nn.Identity(), torch.device("cpu"), units, InferenceParams(), 0)

    assert v["f1_max"] == pytest.approx(0.5) and v["ap40"] == pytest.approx(0.5)
    assert v["f1_max_a"] == 0.8 and v["f1_max_b"] == 0.2 and v["ap40_a"] == 0.6
    # MLflow's file store keeps a metric as a file, so no key may also be the folder of another
    assert not any(k2.startswith(f"{k1}/") for k1 in v for k2 in v)
    assert sorted(calls) == [["a", "a"], ["b", "b"]]


def test_validate_single_source_unchanged(monkeypatch):
    calls = _stub_reports(monkeypatch, {"a": (0.7, 0.5)})

    v = T._validate(
        torch.nn.Identity(), torch.device("cpu"), {"tree": _units("a", "a")}, InferenceParams(), 0
    )

    assert calls == [["a", "a"]]
    assert set(v) == {"f1_max", "conf_at_max", "ap40", "aoi_f1", "seconds", "threshold_tree"}
    assert v["f1_max"] == 0.7
    assert v["threshold_tree"] == 0.15  # no ground truth to pick from: the one-class prior


def test_validate_means_over_source_and_class(monkeypatch):
    calls = _stub_reports(monkeypatch, {("hot", 0): (0.6, 0.5), ("hot", 1): (0.2, 0.1)})
    units = {"tree": _units("hot", "hot"), "tree_group": _units("hot")}

    v = T._validate(torch.nn.Identity(), torch.device("cpu"), units, InferenceParams(), 0)

    assert v["f1_max"] == pytest.approx(0.4) and v["ap40"] == pytest.approx(0.3)
    assert v["f1_max_hot"] == 0.6 and v["f1_max_hot_tree_group"] == 0.2 and v["ap40_hot_tree_group"] == 0.1
    assert sorted(calls) == [["hot"], ["hot", "hot"]]


def test_validate_picks_a_threshold_per_class(monkeypatch):
    _stub_reports(monkeypatch, {"big": (0.6, 0.5), "small": (0.4, 0.3)})
    units = {"tree": _units("big", "small"), "tree_group": _units("small")}

    v = T._validate(torch.nn.Identity(), torch.device("cpu"), units, InferenceParams(), 0)

    # trees: a pick (0.25) from the large source and the two-class prior (0.2) from the small one, averaged
    assert v["threshold_tree"] == pytest.approx(0.225) and v["threshold_tree_group"] == 0.2


def test_validate_snaps_the_mean_pick_to_the_grid(monkeypatch):
    _stub_reports(monkeypatch, {"big": (0.6, 0.5), "big2": (0.6, 0.5), "mid": (0.6, 0.5)})
    units = {"tree": _units("big", "big2", "mid")}

    v = T._validate(torch.nn.Identity(), torch.device("cpu"), units, InferenceParams(), 0)

    # mean(0.25, 0.25, 0.225) = 0.2417: served, exported and reported at the nearest grid point
    assert v["threshold_tree"] == 0.25


def test_best_epoch_thresholds_are_saved(monkeypatch, regions, weights, tmp_path):
    script = Script([0.5, 0.6, 0.55])
    validate = script.validate
    script.validate = lambda model, device, units, params, epoch: (
        validate(model, device, units, params, epoch) | {"threshold_tree": 0.1 + 0.05 * epoch}
    )
    res = _run(monkeypatch, script, regions, weights, tmp_path / "run")
    assert res.thresholds == {"tree": pytest.approx(0.15)}
    assert json.loads((tmp_path / "run" / "thresholds.json").read_text()) == {"tree": pytest.approx(0.15)}
    windows = {"window_m": 40.0, "group_window_m": 120.0}  # the val windows the thresholds were picked at
    assert json.loads((tmp_path / "run" / "windows.json").read_text()) == windows


def _val_loss_args(val_regions, cfg=CFG, num_classes=1):
    """The val plan `train` builds, for calling `_val_loss` directly."""
    val_cfg = dataclasses.replace(
        cfg,
        samples_per_epoch=None,
        region_repeat_cap=None,
        empty_crop_cap=None,
        zoom_weights={z: 1.0 for r in val_regions for z in r.chips},
        augment=AugmentParams(crop_m=cfg.augment.crop_m, downscale=False),
    )
    specs = plan_epoch(val_regions, val_cfg, cfg.seed, 0)
    return torch.device("cpu"), specs, val_regions, val_cfg, num_classes, None


def test_history_has_val_loss(monkeypatch, regions, weights, tmp_path):
    seen = []
    cfg = dataclasses.replace(CFG, epochs=2)
    res = _run(
        monkeypatch,
        Script([0.1, 0.2]),
        regions,
        weights,
        tmp_path / "run",
        cfg=cfg,
        on_epoch_end=lambda m, e: seen.append(m),
    )
    for row in res.history:
        assert math.isfinite(row["val/loss_cls"]) and row["val/loss_cls"] >= 0
        assert math.isfinite(row["val/loss_reg"]) and row["val/loss_reg"] >= 0
    assert all({"val/loss_cls", "val/loss_reg"} <= set(m) for m in seen)
    with (tmp_path / "run" / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert all(r["val/loss_cls"] != "" and r["val/loss_reg"] != "" for r in rows)


def test_val_loss_is_deterministic(regions, weights):
    model = T.build_model(weights, trainable_layers=0)
    args = _val_loss_args(regions[1])
    first = T._val_loss(model, *args)
    assert set(first) == {"loss_cls", "loss_reg"}
    assert T._val_loss(model, *args) == first


def test_no_val_loss_without_val_labels(monkeypatch, write_region, regions, weights, tmp_path):
    d = write_region("g", tiles=((4, 0),), groups_px=[(30, 30, 60, 70)], split="val", classes=("tree_group",))
    group_only = [r for r in load_regions(d.parent) if r.id == "g"]
    res = _run(monkeypatch, Script([0.1]), (regions[0], group_only), weights, tmp_path / "run")
    assert all("val/loss_cls" not in row and "val/loss_reg" not in row for row in res.history)


def test_val_loss_leaves_weights_and_mode(regions, weights):
    model = T.build_model(weights, trainable_layers=0).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    T._val_loss(model, *_val_loss_args(regions[1]))
    after = model.state_dict()
    assert model.training and all(torch.equal(before[k], after[k]) for k in before)


def test_metrics_csv_mixed_rows(tmp_path):
    path = tmp_path / "metrics.csv"
    T._write_metrics_csv(
        path,
        [
            {"epoch": 0, "improved": True, "train/loss_cls": 1.0},
            {"epoch": 1, "improved": False, "train/loss_cls": 0.5, "val/loss_cls": 0.7, "val/loss_reg": 0.2},
        ],
    )
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["val/loss_cls"] for r in rows] == ["", "0.7"] and [r["val/loss_reg"] for r in rows] == [
        "",
        "0.2",
    ]


class StartScript(Script):
    """Scripted val F1 (and AP) for the start weights, scored as epoch -1, and then for each epoch."""

    def __init__(self, start, f1s, aps=None, **kw):
        super().__init__(f1s, **kw)
        self.start, self.aps, self.scored = start, aps or [0.9] * (len(f1s) + 1), []

    def validate(self, model, device, units, params, epoch):
        self.scored.append(epoch)
        f1 = self.start if epoch < 0 else self.f1s[epoch]
        return {
            "f1_max": f1,
            "conf_at_max": 0.3,
            "ap40": self.aps[epoch + 1],
            "aoi_f1": f1,
            "seconds": 0.01,
            "threshold_tree": 0.1 + 0.025 * (epoch + 1),
        }

    def forward_loss(self, model, images, image_sizes, targets):
        """A loss with a gradient, so every epoch's weights differ."""
        super().forward_loss(model, images, image_sizes, targets)
        w = model.head.classification_head.cls_logits.weight
        return {"classification": (w * w).sum(), "bbox_regression": (w * 0).sum()}


def _same_weights(a, b):
    a, b = (torch.load(p, weights_only=True) for p in (a, b))
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize(
    ("start", "f1s", "aps", "kept"),
    [
        (0.1, [0.2, 0.3, 0.25], None, 1),
        (0.4, [0.2, 0.3, 0.25], None, None),
        (0.3, [0.2, 0.3, 0.25], None, None),  # a tie keeps the start weights
        (0.3, [0.2, 0.3, 0.25], [0.1, 0.5, 0.9, 0.9], None),  # also when the epoch has the higher AP
        (0.302, [0.300, 0.304, 0.1], [0.5, 0.5, 0.4, 0.4], 1),  # above it, within min_delta of epoch 0
        (0.0, [0.0, 0.0, 0.0], [0.0] * 4, None),
    ],
)
def test_keep_start_returns_the_start_weights_unless_an_epoch_beats_them(
    monkeypatch, regions, weights, tmp_path, start, f1s, aps, kept
):
    script, seen = StartScript(start, f1s, aps), []
    cfg, out = dataclasses.replace(CFG, patience=3), tmp_path / "run"
    res = _run(
        monkeypatch,
        script,
        regions,
        weights,
        out,
        cfg=cfg,
        keep_start=True,
        on_epoch_end=lambda m, e: seen.append(e),
    )
    assert script.scored == [-1, 0, 1, 2] and seen == [0, 1, 2]
    assert res.best_epoch == kept
    assert _same_weights(res.best_checkpoint, weights) is (kept is None)
    assert res.start_metrics["val/f1_max"] == start
    assert res.best_metrics["val/f1_max"] == (start if kept is None else f1s[kept])
    # the thresholds file describes the weights in best.pt
    want = {"tree": pytest.approx(0.1 + 0.025 * (0 if kept is None else kept + 1))}
    assert json.loads((out / "thresholds.json").read_text()) == want == res.thresholds
    assert [h["epoch"] for h in res.history] == [0, 1, 2]
    # a finished run gives the same answer without scoring again
    again = _run(monkeypatch, script, regions, weights, out, cfg=cfg, keep_start=True)
    assert (again.best_epoch, again.start_metrics) == (kept, res.start_metrics)
    assert len(script.scored) == 4


def test_keep_start_changes_neither_training_nor_early_stopping(monkeypatch, regions, weights, tmp_path):
    f1s = [0.2, 0.3, 0.35]
    ref = _run(monkeypatch, StartScript(0.9, f1s), regions, weights, tmp_path / "ref")
    res = _run(monkeypatch, StartScript(0.9, f1s), regions, weights, tmp_path / "res", keep_start=True)
    assert _view(res.history) == _view(ref.history)
    a, b = (torch.load(r.last_checkpoint, weights_only=True)["model"] for r in (ref, res))
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert (ref.best_epoch, ref.start_metrics) == (2, {}) and res.best_epoch is None


def test_keep_start_survives_a_resume(monkeypatch, regions, weights, tmp_path):
    f1s, out = [0.2, 0.3, 0.35], tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, StartScript(0.4, f1s, kill_at=5), regions, weights, out, keep_start=True)
    script = StartScript(0.0, f1s)
    res = _run(monkeypatch, script, regions, weights, out, keep_start=True)
    assert -1 not in script.scored and res.start_metrics["val/f1_max"] == 0.4
    assert res.best_epoch is None and _same_weights(res.best_checkpoint, weights)


def test_resume_reads_a_checkpoint_without_the_start_score(monkeypatch, regions, weights, tmp_path):
    out = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, StartScript(0.0, [0.2, 0.3, 0.35], kill_at=5), regions, weights, out)
    path, state = T.latest_checkpoint(out)
    del state["best_epoch"], state["start_metrics"]
    torch.save(state, path)
    res = _run(monkeypatch, StartScript(0.0, [0.2, 0.3, 0.35]), regions, weights, out)
    assert res.best_epoch == 2 and len(res.history) == 3


def test_keep_start_needs_val_regions(monkeypatch, regions, weights, tmp_path):
    script = StartScript(0.4, [0.0] * 3)
    res = _run(monkeypatch, script, (regions[0], []), weights, tmp_path / "run", keep_start=True)
    assert (res.best_epoch, res.start_metrics, script.scored) == (2, {}, [])


def test_keep_start_warns_when_no_val_label_lies_on_the_chips(
    monkeypatch, write_region, regions, weights, tmp_path, caplog
):
    empty = write_region("empty", tiles=((8, 0),), boxes_px=[], split="val")
    val = [r for r in load_regions(empty.parent) if r.id == "empty"]
    with caplog.at_level(logging.WARNING, logger="fair_trees.train"):
        res = _run(
            monkeypatch,
            StartScript(0.0, [0.0] * 3),
            (regions[0], val),
            weights,
            tmp_path / "run",
            keep_start=True,
        )
    assert res.best_epoch is None and "no label on the val chips" in caplog.text


def test_keep_start_skips_start_weights_without_the_models_classes(
    monkeypatch, write_region, weights, tmp_path
):
    d = write_region(
        "g",
        tiles=((0, 0), (1, 0)),
        boxes_px=[(30, 30, 60, 70)],
        groups_px=[(100, 100, 200, 200)],
        classes=["tree", "tree_group"],
    )
    both = load_regions(d.parent)
    script = StartScript(0.9, [0.1, 0.2, 0.3])
    cfg = dataclasses.replace(CFG, num_classes=2)
    res = _run(monkeypatch, script, (both, both), weights, tmp_path / "run", cfg=cfg, keep_start=True)
    assert (res.best_epoch, res.start_metrics) == (2, {}) and -1 not in script.scored
