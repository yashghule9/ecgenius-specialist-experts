"""Multi-label / binary classification metrics with explicit valid-label masks.

probs, y: (N, K) (or (N,) for binary). `valid`: optional (N, K) bool, False = label unknown (excluded, NOT treated as 0).
Classes without both a positive and a negative among valid labels get NaN AUROC/AUPRC and are listed in `not_estimable`;
macro averages are over estimable classes only, and the count is reported.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score)


def _prf(y, p):
    tp, fp, fn = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 1)).sum()), int(((y == 1) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return prec, rec


def multilabel_metrics(probs, y, threshold=0.5, valid=None, class_names=None) -> dict:
    probs, y = np.atleast_2d(np.asarray(probs, float).T).T, np.atleast_2d(np.asarray(y).T).T
    if probs.shape != y.shape:
        raise ValueError(f"shape mismatch {probs.shape} vs {y.shape}")
    N, K = y.shape
    valid = np.ones_like(y, bool) if valid is None else np.atleast_2d(np.asarray(valid, bool).T).T
    thr = np.broadcast_to(np.asarray(threshold, float), (K,))
    names = class_names or [str(k) for k in range(K)]
    per, not_est = {}, []
    TP = FP = FN = TN = 0
    for k in range(K):
        m = valid[:, k]
        yk, pk = y[m, k].astype(int), probs[m, k]
        hard = (pk >= thr[k]).astype(int)
        tp, fp = int(((yk == 1) & (hard == 1)).sum()), int(((yk == 0) & (hard == 1)).sum())
        fn, tn = int(((yk == 1) & (hard == 0)).sum()), int(((yk == 0) & (hard == 0)).sum())
        TP, FP, FN, TN = TP + tp, FP + fp, FN + fn, TN + tn
        est = 0 < yk.sum() < len(yk)
        prec, rec = _prf(yk, hard)
        d = {"n_valid": int(m.sum()), "n_pos": int(yk.sum()), "threshold": float(thr[k]),
             "auroc": float(roc_auc_score(yk, pk)) if est else float("nan"),
             "auprc": float(average_precision_score(yk, pk)) if est else float("nan"),
             "accuracy": float((hard == yk).mean()) if len(yk) else float("nan"),
             "precision": prec, "recall": rec,
             "f1": float(f1_score(yk, hard, zero_division=0)) if len(yk) else float("nan"),
             "balanced_accuracy": float(balanced_accuracy_score(yk, hard)) if est else float("nan"),
             "mcc": float(matthews_corrcoef(yk, hard)) if est else float("nan"),
             "confusion_matrix": [[tn, fp], [fn, tp]]}
        per[names[k]] = d
        if not est:
            not_est.append(names[k])
    est_d = [d for d in per.values() if not np.isnan(d["auroc"])]
    mean = lambda key, ds=est_d: float(np.mean([d[key] for d in ds])) if ds else float("nan")  # noqa: E731
    mi_p = TP / (TP + FP) if TP + FP else float("nan")
    mi_r = TP / (TP + FN) if TP + FN else float("nan")
    return {
        "n_samples": N, "n_classes": K, "n_estimable_classes": len(est_d), "not_estimable": not_est,
        "macro": {k: mean(k) for k in ("auroc", "auprc", "accuracy", "precision", "recall", "f1", "balanced_accuracy", "mcc")},
        "micro": {"precision": mi_p, "recall": mi_r, "f1": 2 * mi_p * mi_r / (mi_p + mi_r) if mi_p + mi_r else float("nan"),
                  "accuracy": (TP + TN) / (TP + TN + FP + FN)},
        "per_class": per,
        "note": "accuracy is per-label (dominated by true negatives); macro = mean over estimable classes",
    }


def bootstrap_ci(metric_fn, probs, y, n_boot=1000, seed=0, groups=None, alpha=0.05):
    """Percentile CI of scalar `metric_fn(probs, y)`. `groups`: resample whole groups (use patient/duplicate groups)."""
    rng = np.random.default_rng(seed)
    probs, y = np.asarray(probs), np.asarray(y)
    if groups is None:
        idx_pool = [np.array([i]) for i in range(len(y))]
    else:
        g = np.asarray(groups)
        idx_pool = [np.where(g == u)[0] for u in np.unique(g)]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx_pool), len(idx_pool))
        ii = np.concatenate([idx_pool[j] for j in pick])
        try:
            v = metric_fn(probs[ii], y[ii])
        except ValueError:
            continue
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        raise ValueError('no valid bootstrap replicates (metric undefined on every resample)')
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2))), len(vals)
