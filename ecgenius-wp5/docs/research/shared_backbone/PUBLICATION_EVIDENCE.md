# Publication Evidence Checklist (status as of 2026-12-16)

| # | Artifact | Status |
|---|---|---|
| 1 | Backbone architecture diagram | **todo** (no diagram generated yet; `ARCHITECTURE.md` has the text spec) |
| 2 | Representation-extraction workflow figure | **todo** |
| 3 | Training/validation curves | exploratory version exists (`figures/training_validation_curves.png`); publication version needs multi-seed + retrained LightECGNet |
| 4 | LightECGNet vs ECGFounder comparison | exploratory (`performance_comparison.png`, legacy ckpt) |
| 5 | Parameter/size comparison | **done, real** (`efficiency_comparison.png`, `efficiency.json`) |
| 6 | Embedding dimension comparison | done (in `efficiency_comparison.png`; dims from metadata) |
| 7 | Inference latency comparison | done on RTX 4060 Laptop / i7-13650HX; no edge-device measurement (do not use the word "edge") |
| 8 | ROC / PR curves | ROC (AF) exploratory; PR curves not yet drawn |
| 9 | Calibration plots | exploratory (`roc_af_and_calibration.png`) |
| T1 | Backbone architecture table | `ARCHITECTURE.md §2` |
| T2 | Params / size | `RESULTS_TABLES.md` |
| T3 | Embedding dims | `ARCHITECTURE.md §2` |
| T4 | Training configuration | `EXPERIMENT_PROTOCOL.md` + each `record.json` |
| T5 | Performance comparison | `RESULTS_TABLES.md` (exploratory) |
| T6 | Calibration comparison | `RESULTS_TABLES.md` (ECE/Brier cols) |
| T7 | Computational efficiency | `RESULTS_TABLES.md` |
| T8 | Experiment completion status | B1–B6 completed (exploratory); planned: multi-seed, new-split LightECGNet, PTB-XL, full FT |

## Blocking items before any paper-grade claim
1. Improved LightECGNet trained on `split_v1` (E:\LightECGNet Phase 3/4) registered as a new backbone.
2. ≥3 seeds, bootstrap CIs (group-aware), paired comparisons.
3. Verified-disjoint external data (CPSC-2018 overlap checks; PTB-XL) and patient-level splits where IDs exist.
4. Pre-registered protocol; ECGFounder HEEDB-overlap statement; weight-licence reading by a human (HF card says MIT).
5. Architecture and workflow figures; PR curves.
6. Reproduce-from-scratch run on a clean checkout (pinned environment file; none exists yet — `ecg_gpu` is the de-facto environment: Python 3.11.9, torch 2.5.1+cu121, numpy 1.26.4, scipy 1.13.1, sklearn 1.5.1).
