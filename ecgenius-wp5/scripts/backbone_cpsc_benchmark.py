"""EXPLORATORY backbone benchmark on CPSC-2018 (9 labels): B1/B2/B4/B5 probes, B3/B6 partial fine-tuning, efficiency.

Grade of every result produced here: EXPLORATORY. Reasons: (1) LightECGNet checkpoints are LEGACY (old split, not the
improved model); (2) CPSC-2018 has no patient IDs, so the split is record-level; (3) overlap of CPSC-2018 with ECGFounder's
HEEDB pretraining and with LightECGNet's training corpus is not verified (no filename overlap with LightECGNet's corpus was found).
Test data are used once per experiment, after model selection on validation, with calibration/thresholds fitted on validation.

Usage: python scripts/backbone_cpsc_benchmark.py <stage> [--device cuda]   stages: prep features probes finetune efficiency
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CPSC = Path(r"E:\LightECGNet\dataset\CPSC\cpsc_2018")  # read-only
CACHE = ROOT / "data" / "cache" / "cpsc2018"
OUT = ROOT / "results" / "backbone"
CKPT = {"lightecgnet": r"E:\LightECGNet\research\baseline_frozen\lightv2_ft_fold0.pt",
        "ecgfounder": r"E:\external\ecgfounder_weights\12_lead_ECGFounder.pth"}
BB = {"lightecgnet": "lightecgnet_v2_legacy", "ecgfounder": "ecgfounder_12lead"}
SPLIT_SEED = 2026


def pcfg(name):
    from ecgenius.preprocessing import PreprocConfig
    return PreprocConfig.ecgfounder() if name == "ecgfounder" else PreprocConfig(filter="legacy_v2", norm="record_zscore")


def _prep_one(args):
    path, name = args
    from ecgenius.datasets import cpsc2018 as C
    from ecgenius.preprocessing import preprocess_ecg
    x, fs = C.load_signal_mv(Path(path))
    r = preprocess_ecg(x, fs, pcfg(name))
    return r.signal, r.lead_mask, int(r.time_mask.sum()), r.scale


def records_and_labels():
    from ecgenius.datasets import cpsc2018 as C
    recs = C.list_records(CPSC)
    return recs, np.stack([C.read_labels(r) for r in recs])


def make_split(n):
    rng = np.random.default_rng(SPLIT_SEED)
    p = rng.permutation(n)
    a, b = int(.7 * n), int(.85 * n)
    return {"train": np.sort(p[:a]), "val": np.sort(p[a:b]), "test": np.sort(p[b:])}


def stage_prep(args):
    recs, Y = records_and_labels()
    CACHE.mkdir(parents=True, exist_ok=True)
    sp = make_split(len(recs))
    cfgp = ROOT / "configs" / "splits" / "cpsc2018_backbone_v1.json"
    cfgp.parent.mkdir(parents=True, exist_ok=True)
    cfgp.write_text(json.dumps({"seed": SPLIT_SEED, "type": "record-level random 70/15/15 (CPSC-2018 has no patient IDs)",
                                "records": [r.stem for r in recs], **{k: v.tolist() for k, v in sp.items()},
                                "positives_per_class": {k: Y[v].sum(0).astype(int).tolist() for k, v in sp.items()}}))
    np.save(CACHE / "labels.npy", Y)
    for name in ("lightecgnet", "ecgfounder"):
        f = CACHE / f"X_{name}.npy"
        if (CACHE / f"done_{name}").exists():
            continue
        X = np.lib.format.open_memmap(f, mode="w+", dtype=np.float32, shape=(len(recs), 12, 5000))
        LM, VL, SC = np.zeros((len(recs), 12), bool), np.zeros(len(recs), int), np.zeros((len(recs), 12, 2), np.float32)
        t0 = time.time()
        with ProcessPoolExecutor(8) as ex:
            for i, (s, lm, vl, sc) in enumerate(ex.map(_prep_one, [(str(r), name) for r in recs], chunksize=16)):
                X[i], LM[i], VL[i], SC[i] = s, lm, vl, sc
                if i % 500 == 0:
                    print(f"[prep {name}] {i}/{len(recs)} {100 * i / len(recs):.0f}% ETA {(time.time() - t0) / (i + 1) * (len(recs) - i):.0f}s", flush=True)
        X.flush()
        np.savez(CACHE / f"meta_{name}.npz", lead_mask=LM, valid_len=VL, scale=SC)
        (CACHE / f"done_{name}").write_text(pcfg(name).hash())


def _loader(name, idx, bs=64, shuffle=False):
    import torch
    from torch.utils.data import DataLoader

    from ecgenius.training import ArrayDataset
    X = np.load(CACHE / f"X_{name}.npy", mmap_mode="r")
    return DataLoader(ArrayDataset(X, np.load(CACHE / "labels.npy"), index=idx), batch_size=bs, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(0))


def stage_features(args):
    from ecgenius.backbone import build_backbone
    from ecgenius.training import extract_features
    sp = make_split(len(np.load(CACHE / "labels.npy")))
    for name in ("lightecgnet", "ecgfounder"):
        bb = build_backbone(BB[name], checkpoint=CKPT[name])
        t0 = time.time()
        F = extract_features(bb, _loader(name, np.arange(sum(len(v) for v in sp.values()))), args.device)
        np.save(CACHE / f"feat_{name}.npy", F)
        print(f"[features {name}] {F.shape} in {time.time() - t0:.0f}s", flush=True)


def _evaluate(logits_val, logits_test, Y, sp, rec_ids, rec, tag):
    """Calibration + thresholds from VAL only; TEST evaluated once with frozen parameters."""
    from ecgenius.calibration import TemperatureScaler, brier_score, expected_calibration_error
    from ecgenius.datasets.cpsc2018 import CLASSES
    from ecgenius.evaluation import multilabel_metrics
    yv, yt = Y[sp["val"]], Y[sp["test"]]
    ts = TemperatureScaler().fit(logits_val, yv, split="val")
    ts.save(rec.dir / "temperature.json")
    pv, pt = ts.predict_proba(logits_val), ts.predict_proba(logits_test)
    thr = np.array([max(np.linspace(.05, .95, 19), key=lambda t: _f1(yv[:, k], pv[:, k] >= t)) for k in range(Y.shape[1])])
    m = multilabel_metrics(pt, yt, threshold=thr, class_names=list(CLASSES))
    m["calibration_test"] = {"ece": expected_calibration_error(pt, yt), "brier": brier_score(pt, yt), "T": ts.T,
                             "ece_uncalibrated": expected_calibration_error(1 / (1 + np.exp(-logits_test)), yt)}
    m["thresholds_fitted_on"] = "val"
    rec.save_predictions([rec_ids[i] for i in sp["test"]], yt, pt, preds=(pt >= thr).astype(int), split="test")
    return m


def _f1(y, p):
    tp, fp, fn = ((y == 1) & p).sum(), ((y == 0) & p).sum(), ((y == 1) & ~p).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def stage_probes(args):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from ecgenius.training import ExperimentRecord, LinearProbe, MLPHead, TrainConfig, fit, seed_everything
    from ecgenius.training.trainer import ArrayDataset, predict_logits
    recs, Y = records_and_labels()
    ids = [r.stem for r in recs]
    sp = make_split(len(Y))
    plan = [("B1", "lightecgnet", "linear"), ("B2", "lightecgnet", "mlp"), ("B4", "ecgfounder", "linear"), ("B5", "ecgfounder", "mlp")]
    if args.only:
        plan = [p for p in plan if p[0] in args.only.split(",")]
    for eid, name, kind in plan:
        rec = ExperimentRecord(OUT / "experiments", f"{eid}_{name}_{kind}_probe_cpsc2018", "exploratory", ROOT)
        try:
            F = np.load(CACHE / f"feat_{name}.npy")
            mu, sd = F[sp["train"]].mean(0), F[sp["train"]].std(0) + 1e-6  # TRAIN-only feature standardisation
            Fz = ((F - mu) / sd).astype(np.float32)
            rec.start(backbone=name, head=kind, checkpoint=CKPT[name], dataset="CPSC-2018 (E:/LightECGNet/dataset/CPSC)",
                      split="configs/splits/cpsc2018_backbone_v1.json", preprocessing=pcfg(name).to_dict(),
                      preproc_hash=pcfg(name).hash(), feature_standardisation="train-only mean/std", seed=0,
                      caveats=["legacy LightECGNet checkpoint" if name == "lightecgnet" else "HEEDB pretraining overlap unverified",
                               "record-level split, no patient IDs"])
            seed_everything(0)
            head = LinearProbe(F.shape[1], 9) if kind == "linear" else MLPHead(F.shape[1], 9)
            # v2 (2026-12-16): v1 linear probes (lr 3e-3, 60 ep, AUROC early stop) were under-trained and badly calibrated;
            # v1 records kept in results/backbone/experiments_superseded/. Linear probes now: lr 1e-2, 300 ep, val-loss stop.
            cfg = (TrainConfig(epochs=60, lr=1e-3, weight_decay=1e-3, device=args.device, amp=False, patience=10, out_dir=str(rec.dir))
                   if kind == "mlp" else
                   TrainConfig(epochs=300, lr=1e-2, weight_decay=1e-4, monitor="val_loss", device=args.device, amp=False, patience=20, out_dir=str(rec.dir)))
            mk = lambda ix, sh: DataLoader(ArrayDataset(Fz, Y, index=ix), batch_size=256, shuffle=sh, generator=torch.Generator().manual_seed(0))  # noqa: E731
            res = fit(head, mk(sp["train"], True), mk(sp["val"], False), cfg, progress=False)
            lv = predict_logits(head, mk(sp["val"], False), args.device, False)[0]
            lt = predict_logits(head, mk(sp["test"], False), args.device, False)[0]
            m = _evaluate(lv, lt, Y, sp, ids, rec, eid)
            rec.finish({"test": m, "best_epoch": res["best_epoch"], "train_status": res["status"],
                        "val_macro_auroc_best": max(h["val_macro_auroc"] for h in res["history"])})
            print(f"[{eid}] test macro AUROC {m['macro']['auroc']:.4f} AUPRC {m['macro']['auprc']:.4f} microF1 {m['micro']['f1']:.4f}", flush=True)
        except BaseException as e:  # noqa: BLE001
            rec.fail(e); print(f"[{eid}] FAILED {e!r}", flush=True)


def stage_finetune(args):
    import torch
    from torch.utils.data import DataLoader

    from ecgenius.backbone import build_backbone
    from ecgenius.training import (ArrayDataset, BackboneClassifier, ExperimentRecord, MLPHead, TrainConfig, configure_strategy,
                                   fit, seed_everything)
    from ecgenius.training.trainer import predict_logits
    recs, Y = records_and_labels()
    ids = [r.stem for r in recs]
    sp = make_split(len(Y))
    plan = [("B3", "lightecgnet", ["tcn3", "head"], 512, 20, 64), ("B6", "ecgfounder", ["stage6"], 1024, 10, 32)]
    for eid, name, stages, d, epochs, bs in plan:
        rec = ExperimentRecord(OUT / "experiments", f"{eid}_{name}_partial_ft_cpsc2018", "exploratory", ROOT)
        try:
            seed_everything(0)
            bb = build_backbone(BB[name], checkpoint=CKPT[name])
            model = BackboneClassifier(bb, MLPHead(d, 9))
            groups = configure_strategy(model, "partial_ft", stages=[s for s in stages if s != "head"], lr=1e-3, backbone_lr=1e-4)
            rec.start(backbone=name, strategy="partial_ft", tuned_stages=stages, checkpoint=CKPT[name], dataset="CPSC-2018",
                      split="configs/splits/cpsc2018_backbone_v1.json", preproc_hash=pcfg(name).hash(), seed=0, batch_size=bs,
                      trainable_params=bb.n_parameters(True), caveats=["legacy LightECGNet checkpoint" if name == "lightecgnet" else "HEEDB overlap unverified", "record-level split"])
            cfg = TrainConfig(epochs=epochs, device=args.device, amp=True, patience=5, out_dir=str(rec.dir))
            mk = lambda ix, sh: _loader(name, ix, bs, sh)  # noqa: E731
            res = fit(model, mk(sp["train"], True), mk(sp["val"], False), cfg, param_groups=groups, progress=True)
            lv = predict_logits(model, mk(sp["val"], False), args.device)[0]
            lt = predict_logits(model, mk(sp["test"], False), args.device)[0]
            m = _evaluate(lv, lt, Y, sp, ids, rec, eid)
            rec.finish({"test": m, "best_epoch": res["best_epoch"], "train_status": res["status"], "train_seconds": res["train_seconds"]})
            print(f"[{eid}] test macro AUROC {m['macro']['auroc']:.4f} AUPRC {m['macro']['auprc']:.4f}", flush=True)
        except BaseException as e:  # noqa: BLE001
            rec.fail(e); print(f"[{eid}] FAILED {e!r}", flush=True)
        finally:
            torch.cuda.empty_cache()


def stage_efficiency(args):
    from ecgenius.backbone import build_backbone
    from ecgenius.evaluation import measure_efficiency
    res = {}
    for name in ("lightecgnet", "ecgfounder"):
        bb = build_backbone(BB[name], checkpoint=CKPT[name])
        res[name] = {"gpu_b1": measure_efficiency(bb, (1, 12, 5000), "cuda"), "gpu_b32": measure_efficiency(bb, (32, 12, 5000), "cuda", runs=30),
                     "cpu_1thread_b1": measure_efficiency(bb, (1, 12, 5000), "cpu", threads=1, warmup=5, runs=30),
                     "cpu_all_b1": measure_efficiency(bb, (1, 12, 5000), "cpu", threads=16, warmup=5, runs=30)}
        print(name, {k: round(v["latency_ms_median"], 2) for k, v in res[name].items()}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "efficiency.json").write_text(json.dumps({"hardware": "RTX 4060 Laptop 8GB / i7-13650HX", "backbone_only_forward": True, "results": res}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "features", "probes", "finetune", "efficiency"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    globals()[f"stage_{a.stage}"](a)
