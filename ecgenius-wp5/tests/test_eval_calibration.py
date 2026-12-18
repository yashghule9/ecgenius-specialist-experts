"""Metric / efficiency / calibration tests on SYNTHETIC data."""
import numpy as np
import pytest
import torch

from ecgenius.calibration import TemperatureScaler, brier_score, expected_calibration_error
from ecgenius.evaluation import measure_efficiency, multilabel_metrics
from ecgenius.evaluation.metrics import bootstrap_ci


def test_perfect_and_masked_metrics():
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]]); p = y * 0.9 + 0.05
    m = multilabel_metrics(p, y)
    assert m["macro"]["auroc"] == 1 and m["micro"]["f1"] == 1 and m["per_class"]["0"]["mcc"] == 1
    valid = np.ones_like(y, bool); valid[:, 1] = False  # class 1 has no valid labels -> not estimable
    m2 = multilabel_metrics(p, y, valid=valid)
    assert m2["not_estimable"] == ["1"] and m2["n_estimable_classes"] == 1


def test_confusion_matrix_values():
    y = np.array([1, 1, 0, 0, 0]); p = np.array([.9, .2, .8, .1, .1])
    cm = multilabel_metrics(p, y)["per_class"]["0"]["confusion_matrix"]
    assert cm == [[2, 1], [1, 1]]


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0); y = rng.integers(0, 2, 300); p = y * .5 + rng.random(300) * .6
    from sklearn.metrics import roc_auc_score
    lo, hi, n = bootstrap_ci(lambda pp, yy: roc_auc_score(yy, pp), p, y, n_boot=200)
    assert lo < roc_auc_score(y, p) < hi and n > 150


def test_temperature_recovers_and_refuses_test():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 20000); y = (rng.random(20000) < 1 / (1 + np.exp(-z / 2.0))).astype(float)  # true T=2
    ts = TemperatureScaler().fit(z, y, split="val")
    assert ts.T == pytest.approx(2.0, rel=0.1)
    assert expected_calibration_error(ts.predict_proba(z), y) < expected_calibration_error(1 / (1 + np.exp(-z)), y)
    assert brier_score(ts.predict_proba(z), y) < brier_score(1 / (1 + np.exp(-z)), y)
    with pytest.raises(ValueError):
        TemperatureScaler().fit(z, y, split="test")


def test_calibration_save_load(tmp_path):
    t = TemperatureScaler(1.7); t.save(tmp_path / "t.json")
    assert TemperatureScaler.load(tmp_path / "t.json").T == 1.7


def test_efficiency_runs_cpu():
    net = torch.nn.Sequential(torch.nn.Conv1d(12, 8, 3), torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten())
    r = measure_efficiency(net, (1, 12, 500), warmup=1, runs=3)
    assert r["params"] == 12 * 8 * 3 + 8 and r["flops_per_call"] > 0 and r["latency_ms_median"] > 0
