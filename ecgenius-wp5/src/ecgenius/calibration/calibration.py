"""Calibration utilities, separate from feature extraction.

Protocol enforced in code: `TemperatureScaler.fit` must be told which split the data come from and refuses 'test'.
Train -> model; val -> temperature (and thresholds); test -> evaluation with frozen parameters only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


class TemperatureScaler:
    """Single scalar T for sigmoid (multi-label/binary) logits: p = sigmoid(z / T)."""

    def __init__(self, T: float = 1.0):
        self.T, self.meta = float(T), {}

    def fit(self, logits, labels, split: str, valid=None):
        if split.lower() in ("test", "testing", "heldout_test"):
            raise ValueError("calibration must be fitted on validation data, never on test data")
        z = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
        y = torch.as_tensor(np.asarray(labels), dtype=torch.float64)
        m = torch.ones_like(y, dtype=torch.bool) if valid is None else torch.as_tensor(np.asarray(valid), dtype=torch.bool)
        logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

        def nll():
            opt.zero_grad()
            l = torch.nn.functional.binary_cross_entropy_with_logits((z / logT.exp())[m], y[m])
            l.backward()
            return l
        before = float(torch.nn.functional.binary_cross_entropy_with_logits(z[m], y[m]))
        opt.step(nll)
        self.T = float(logT.exp())
        after = float(torch.nn.functional.binary_cross_entropy_with_logits((z / self.T)[m], y[m]))
        self.meta = {"fitted_on": split, "n": int(m.sum()), "nll_before": before, "nll_after": after}
        return self

    def transform_logits(self, logits):
        return np.asarray(logits) / self.T

    def predict_proba(self, logits):
        return _sigmoid(self.transform_logits(logits))

    def save(self, path):
        Path(path).write_text(json.dumps({"type": "temperature", "T": self.T, "meta": self.meta}, indent=1))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        o = cls(d["T"]); o.meta = d.get("meta", {})
        return o


def reliability_curve(probs, y, n_bins=10, valid=None):
    """Equal-width bins on pooled (flattened, valid-only) probabilities. Returns dict of per-bin arrays."""
    p, t = np.asarray(probs, float).ravel(), np.asarray(y, float).ravel()
    if valid is not None:
        m = np.asarray(valid, bool).ravel(); p, t = p[m], t[m]
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    cnt = np.bincount(b, minlength=n_bins)
    conf = np.bincount(b, p, n_bins) / np.maximum(cnt, 1)
    acc = np.bincount(b, t, n_bins) / np.maximum(cnt, 1)
    return {"count": cnt, "confidence": conf, "accuracy": acc, "edges": np.linspace(0, 1, n_bins + 1)}


def expected_calibration_error(probs, y, n_bins=10, valid=None) -> float:
    r = reliability_curve(probs, y, n_bins, valid)
    n = r["count"].sum()
    return float((r["count"] / n * np.abs(r["accuracy"] - r["confidence"])).sum()) if n else float("nan")


def brier_score(probs, y, valid=None) -> float:
    p, t = np.asarray(probs, float), np.asarray(y, float)
    if valid is not None:
        m = np.asarray(valid, bool); p, t = p[m], t[m]
    return float(((p - t) ** 2).mean())


def plot_reliability(curves: dict, path, title="Reliability diagram"):
    """curves: {label: reliability_curve(...)}. Only call with real predictions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for lab, r in curves.items():
        k = r["count"] > 0
        ax.plot(r["confidence"][k], r["accuracy"][k], "o-", label=lab)
    ax.set(xlabel="mean predicted probability", ylabel="observed frequency", title=title, xlim=(0, 1), ylim=(0, 1))
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
