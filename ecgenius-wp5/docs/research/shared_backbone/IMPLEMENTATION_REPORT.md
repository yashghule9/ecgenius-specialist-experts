# Implementation Report — Shared ECG Backbone (2026-12-16)

## Delivered (all under `ecgenius-wp5/`)
| Path | Content |
|---|---|
| `src/ecgenius/backbone/` | `base.py` (interface, freeze/partial-FT), `registry.py`, `lightecgnet.py` + `_lightecgnet_v2_legacy.py` (vendored verbatim), `ecgfounder.py` + `_net1d_ecgfounder.py` (vendored verbatim, MIT) |
| `src/ecgenius/preprocessing/` | standardisation pipeline, filter/norm profiles, masks, amplitude-preserving `scale`, train-only global stats |
| `src/ecgenius/training/` | heads, strategies, trainer, feature cache, experiment records |
| `src/ecgenius/evaluation/`, `calibration/` | metrics, bootstrap, efficiency; temperature scaling, ECE, Brier, reliability |
| `src/ecgenius/datasets/cpsc2018.py` | loader (header-asserted gain and lead order) |
| `scripts/backbone_cpsc_benchmark.py`, `backbone_report.py` | reproducible exploratory benchmark + tables/figures |
| `tests/test_backbone_*.py`, `test_preprocessing_backbone.py`, `test_eval_calibration.py`, `test_training_backbone.py` | 37 tests |
| `docs/research/shared_backbone/` | this folder |

## What was reused
LightECGNet v2 model classes and frozen legacy checkpoints (copied/read-only from `E:\LightECGNet`; SHA-256 recorded); ECGFounder official Net1D + weights; CPSC-2018 data in `E:\LightECGNet\dataset`; ecg_gpu environment. Not reused: WP5G code (deliberately independent; resampling re-implemented in a few lines).

## LightECGNet integration
Wrapper around the unmodified legacy model; `classify()` reproduces original logits exactly (tested); exposes 512/256-d embedding, (256,625) temporal map, 4 intermediates; `lead_features=None` and no attention maps (justified in `ARCHITECTURE.md`). **It is the legacy v2 model, not the improved one** (which does not exist yet).
## ECGFounder
**Integrated and tested with real weights**: strict state-dict load, forward shapes, partial fine-tuning, AF sanity check (AUROC 0.9989 on a 200-record subset), full B4–B6 runs. Licence: MIT (GitHub LICENSE, HF card); pretraining on HEEDB, whose own restrictions for derived weights were flagged in `docs/licences.md` and have not been legally reviewed.
## Representations exposed — see `ARCHITECTURE.md §2`.
## Preprocessing — see `ARCHITECTURE.md §3`. Two backbone-specific profiles are required; they differ in notch, band, baseline removal and normalisation.
## Training infrastructure — linear/MLP probes, partial and full fine-tuning, AMP, clipping, schedulers, early stopping, checkpoints, seeds, masked loss. Adapter fine-tuning **not implemented**.
## WP5G integration — contract and provisional `MeasurementBundle` in `INTEGRATION_CONTRACT.md`; no code dependency either way. Person 1's measurement schema must be agreed (the measurement engine does not exist yet).

## Tests
`pytest tests`: 82 passed, 10 skipped, 2 failed. The 2 failures are existing WP5G classical-delineator tests that need `neurokit2`, which is not installed in `ecg_gpu` (unrelated to this work; `pip install neurokit2` was not done to avoid changing the environment). Synthetic-input tests are labelled in module docstrings; real-checkpoint tests skip if files are absent.
Covered: init, checkpoint load + SHA, shape validation, embedding/temporal/intermediate extraction, frozen behaviour (no grads, BN stats unchanged), partial/full fine-tuning gradients, missing-lead and time-mask handling, resampling (250→500 Hz), preprocessing determinism/config hash, training loop, early stopping, checkpoint save/reload, reproducibility, masked labels, calibration (refuses test split), metrics/CI, efficiency, experiment records.

## Experiments that actually ran
B1–B6 on CPSC-2018, seed 0, **exploratory** (see `EXPERIMENT_LOG.md`, `results/backbone/RESULTS_TABLES.md`). One protocol fix (linear probes) is documented with superseded records kept.
## Where things are saved
Records/predictions/checkpoints: `results/backbone/experiments/` (`best.pt` files are git-ignored by the repo's `*.pt` rule; ECGFounder fine-tune is ~123 MB); superseded: `experiments_superseded/`; figures: `results/backbone/figures/`; caches: `data/cache/cpsc2018/` (≈3.3 GB + features, git-ignored); split: `configs/splits/cpsc2018_backbone_v1.json`.

## Incomplete / limitations
Improved LightECGNet, multi-seed, CIs, external-disjointness verification, PTB-XL, EchoNext/5E-relevant evaluation, adapters, architecture/workflow diagrams, pinned environment file; CPSC records may contain duplicates (not audited). The preprocessing deviates slightly from the notebook (documented), so legacy-checkpoint numbers are not identical to what the notebook would give.
Not done by choice: no git commit/push; `PROJECT_TRACKER.md` not edited (shared with Person 1; suggested update: T7 "unblocked — LightECGNet v2 code/checkpoints located; backbone wrapper in `ecgenius.backbone`").

## For Person 1
1. Nothing in your modules changed; nothing imports them.
2. Agree the `MeasurementBundle` fields (names, units, validity, confidence) and the working sampling rate for WP5G sample indices.
3. Backbone input is 500 Hz/10 s/standard lead order; WP5G's `(n_samples, n_leads)` layout must be transposed.
4. Your two `neurokit2` tests fail only because that package is missing in `ecg_gpu`.
