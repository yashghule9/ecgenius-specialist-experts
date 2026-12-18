# Experiment Log (chronological) — all entries EXPLORATORY

Grade rule: see `EXPERIMENT_PROTOCOL.md`. Nothing below is a publication-grade claim. Raw records: `results/backbone/experiments/<ID>/`; tables/figures regenerate with `python scripts/backbone_report.py`.

## 2026-12-16 — Technical checks (not predictive results)
- ECGFounder 12-lead weights (369,942,585 B, MIT per GitHub LICENSE + HF card) downloaded to `E:\external\ecgfounder_weights`; `load_state_dict(strict=True)` OK; 30,819,014 params; 150-class head.
- Sanity check (ad hoc, not saved as an experiment): ECGFounder's built-in "ATRIAL FIBRILLATION" output on 100 AF-only vs 100 Normal-only CPSC records gave AUROC 0.9989 → confirms weights, preprocessing profile and class index are wired correctly.
- Preprocessing of 6,877 CPSC records for both profiles; split frozen (`configs/splits/cpsc2018_backbone_v1.json`, seed 2026: 4813/1032/1032).

## 2026-12-16 — Runs B1–B6 (seed 0, CPSC-2018, all `completed`)
Observation 1 (**failure/redo, recorded for honesty**): the first B1/B4 linear probes (lr 3e-3, AUROC early-stopping, stopped after 3–10 epochs) were under-trained and badly calibrated (ECE 0.15 / 0.22 after temperature scaling; reliability curve strongly over-confident). Cause: training budget/stopping rule, not the backbone. Fix applied to both backbones before looking at any new test number: lr 1e-2, ≤300 epochs, validation-loss early stopping. The v1 records are preserved in `results/backbone/experiments_superseded/` (v1 test AUROC 0.9463 / 0.9502). The change was motivated by val-/test-set calibration diagnostics, so strictly the test split informed a protocol fix; this is one more reason the results are exploratory.

## Results
## Performance (test split, calibration+thresholds from val)

| ID | Backbone | Strategy | Status | Macro AUROC | Macro AUPRC | Micro F1 | Macro F1 | MCC (macro) | ECE (cal.) | ECE (uncal.) | Brier | Train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | lightecgnet | linear probe | completed | 0.9483 | 0.7951 | 0.8319 | 0.7734 | 0.7522 | 0.0175 | 0.0210 | 0.0322 | 7 |
| B2 | lightecgnet | mlp probe | completed | 0.9609 | 0.8239 | 0.8362 | 0.7794 | 0.7584 | 0.0083 | 0.0062 | 0.0287 | 2 |
| B3 | lightecgnet | partial_ft | completed | 0.9642 | 0.8266 | 0.8525 | 0.8024 | 0.7836 | 0.0044 | 0.0043 | 0.0273 | 67 |
| B4 | ecgfounder | linear probe | completed | 0.9457 | 0.8128 | 0.8221 | 0.7694 | 0.7459 | 0.0437 | 0.0363 | 0.0362 | 5 |
| B5 | ecgfounder | mlp probe | completed | 0.9660 | 0.8493 | 0.8512 | 0.7960 | 0.7775 | 0.0051 | 0.0104 | 0.0251 | 3 |
| B6 | ecgfounder | partial_ft | completed | 0.9706 | 0.8580 | 0.8624 | 0.8113 | 0.7933 | 0.0074 | 0.0086 | 0.0258 | 61 |

## Computational efficiency (backbone forward only; RTX 4060 Laptop / i7-13650HX)

| Backbone | Params | fp32 size MB | GFLOPs (b=1) | GPU b1 ms | GPU b32 ms (per batch) | CPU 1-thread b1 ms | CPU all-threads b1 ms | Peak GPU MB (b32) |
|---|---|---|---|---|---|---|---|---|
| lightecgnet | 376,108 | 1.50 | 0.36 | 3.67 | 12.03 | 16.31 | 15.76 | 206 |
| ecgfounder | 30,819,014 | 123.28 | 2.34 | 12.79 | 25.38 | 44.76 | 59.82 | 227 |

Figures: `results/backbone/figures/{performance_comparison,efficiency_comparison,roc_af_and_calibration,training_validation_curves}.png` (each carries an "EXPLORATORY" banner).

## Observations (descriptive, single seed, no confidence intervals — differences of ~0.005 AUROC are within what we would expect from seed/split noise and must not be interpreted)
- Frozen representations are already informative for both backbones (linear AUROC ≈ 0.95); an MLP head or partial FT improves both.
- ECGFounder is ahead in macro AUROC/AUPRC under MLP and partial FT (0.966→0.971 AUROC, 0.849→0.858 AUPRC) but LightECGNet-legacy partial FT (0.964) is close, with ~82× fewer parameters and 3.5× lower GPU latency. Whether the gap is real needs ≥3 seeds and the retrained LightECGNet.
- Linear-probe ordering is not consistent between metrics (LightECGNet higher AUROC and micro F1; ECGFounder higher AUPRC on the final run).
- CPSC-2018 classes are mostly easy, rhythm/conduction-weighted: this benchmark does not test structural (5E) usefulness.

## Not run / planned
Full fine-tuning; adapter fine-tuning (not implemented); multi-seed repeats; PTB-XL (not available locally); new-split retrained LightECGNet (blocked on `E:\LightECGNet` Phase 3/4); EchoNext (not credentialed).
