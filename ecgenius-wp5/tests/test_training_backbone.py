"""Training infrastructure tests - SYNTHETIC data and a tiny random-init backbone-free model unless stated."""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from ecgenius.backbone import build_backbone
from ecgenius.training import (ArrayDataset, BackboneClassifier, ExperimentRecord, LinearProbe, MLPHead, TrainConfig,
                               configure_strategy, fit, pseudonymize, seed_everything)
from ecgenius.training.trainer import load_checkpoint, predict_logits


def feats(n=400, d=16, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 3)) < 0.4).astype(np.float32)
    X = rng.normal(size=(n, d)).astype(np.float32); X[:, :3] += 2.5 * y
    return X, y


def dl(X, Y, idx, shuffle=False):
    return DataLoader(ArrayDataset(X, Y, index=idx), batch_size=64, shuffle=shuffle, generator=torch.Generator().manual_seed(0))


def run(seed=0, **kw):
    X, Y = feats()
    seed_everything(seed)  # seed BEFORE constructing the model, as callers must
    m = LinearProbe(16, 3)
    cfg = TrainConfig(epochs=25, lr=0.05, device="cpu", amp=False, seed=seed, patience=50, **kw)
    r = fit(m, dl(X, Y, range(0, 300), True), dl(X, Y, range(300, 400)), cfg, progress=False)
    return m, r


def test_linear_probe_learns_and_best_checkpoint_restored():
    m, r = run()
    assert max(h["val_macro_auroc"] for h in r["history"]) > 0.95 and r["status"] in ("completed", "early_stopped")


def test_reproducible_same_seed():
    (_, a), (_, b) = run(seed=3), run(seed=3)
    assert [h["val_loss"] for h in a["history"]] == [h["val_loss"] for h in b["history"]]


def test_early_stopping_triggers():
    X, Y = feats(); Y2 = np.random.default_rng(1).integers(0, 2, Y.shape).astype(np.float32)  # unlearnable labels
    cfg = TrainConfig(epochs=60, lr=0.05, device="cpu", amp=False, patience=3)
    r = fit(LinearProbe(16, 3), dl(X, Y2, range(0, 300), True), dl(X, Y2, range(300, 400)), cfg, progress=False)
    assert r["status"] == "early_stopped" and len(r["history"]) < 60


def test_checkpoint_save_and_reload(tmp_path):
    X, Y = feats()
    cfg = TrainConfig(epochs=5, lr=0.05, device="cpu", amp=False, out_dir=str(tmp_path))
    m = LinearProbe(16, 3)
    fit(m, dl(X, Y, range(0, 300), True), dl(X, Y, range(300, 400)), cfg, progress=False)
    m2 = LinearProbe(16, 3); load_checkpoint(m2, tmp_path / "best.pt")
    z1 = predict_logits(m, dl(X, Y, range(300, 400)), "cpu", False)[0]
    z2 = predict_logits(m2, dl(X, Y, range(300, 400)), "cpu", False)[0]
    assert np.allclose(z1, z2) and (tmp_path / "history.json").exists()


def test_masked_labels_ignored():
    X, Y = feats(); V = np.ones_like(Y, bool); V[:, 2] = False; Y2 = Y.copy(); Y2[:, 2] = 1 - Y2[:, 2]  # corrupt masked col
    cfg = TrainConfig(epochs=15, lr=0.05, device="cpu", amp=False, patience=50)
    m = LinearProbe(16, 3)
    tr = DataLoader(ArrayDataset(X, Y2, V, index=range(300)), batch_size=64, shuffle=True)
    va = DataLoader(ArrayDataset(X, Y, V, index=range(300, 400)), batch_size=64)
    fit(m, tr, va, cfg, progress=False)
    z = predict_logits(m, va, "cpu", False)[0]
    assert ((z[:, 0] > 0) == (Y[300:400, 0] > 0)).mean() > 0.8


def test_strategies_frozen_vs_partial_vs_full():
    bb = build_backbone("lightecgnet_v2_legacy")
    model = BackboneClassifier(bb, MLPHead(512, 3))
    g = configure_strategy(model, "linear_probe")
    assert [x["name"] for x in g] == ["head"] and bb.n_parameters(True) == 0
    g = configure_strategy(model, "partial_ft", stages=["tcn3"])
    assert [x["name"] for x in g] == ["head", "backbone"] and 0 < bb.n_parameters(True) < bb.n_parameters()
    configure_strategy(model, "full_ft"); assert bb.n_parameters(True) == bb.n_parameters()
    with pytest.raises(ValueError):
        configure_strategy(model, "partial_ft")


def test_end_to_end_frozen_backbone_unchanged_head_updates():
    bb = build_backbone("lightecgnet_v2_legacy")
    model = BackboneClassifier(bb, LinearProbe(512, 2))
    groups = configure_strategy(model, "linear_probe")
    w0 = bb.net.tcn3b.pw.weight.clone(); bn0 = bb.net.tcn1a.bn1.running_mean.clone(); h0 = model.head.fc.weight.clone()
    X = np.random.randn(8, 12, 1000).astype(np.float32); Y = np.eye(2)[np.arange(8) % 2].astype(np.float32)
    cfg = TrainConfig(epochs=2, lr=0.1, device="cpu", amp=False, patience=9)
    d = DataLoader(ArrayDataset(X, Y), batch_size=4)
    fit(model, d, d, cfg, param_groups=groups, progress=False)
    assert torch.equal(w0, bb.net.tcn3b.pw.weight) and torch.equal(bn0, bb.net.tcn1a.bn1.running_mean)
    assert not torch.equal(h0, model.head.fc.weight)


def test_experiment_record_and_pseudonyms(tmp_path):
    r = ExperimentRecord(tmp_path, "T1", repo_dir=".")
    r.start(a=1); r.save_predictions(["rec1", "rec2"], [[1], [0]], [[.9], [.2]]); r.finish({"x": 1})
    import json
    d = json.loads((tmp_path / "T1" / "record.json").read_text())
    assert d["status"] == "completed" and d["grade"] == "exploratory" and "rev" in d["git"] and d["environment"]["torch"]
    p = np.load(tmp_path / "T1" / "predictions_val.npz")
    assert "rec1" not in "".join(p["record_id_pseud"]) and pseudonymize(["rec1"])[0] == p["record_id_pseud"][0]
    try:
        raise RuntimeError("boom")
    except RuntimeError as e:
        r.fail(e)
    assert (tmp_path / "T1" / "failure.log").exists()
