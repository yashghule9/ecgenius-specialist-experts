# Shared Backbone — Project Inspection (Phase 2 report)

Author: Person 2 (with Claude Code) · Date: 2026-12-15 · Status: **inspection only, no backbone code written, awaiting approval**

Location note: the repo root `e:\ecgenius-specialist-experts` has no `docs/`; the Python package, `pyproject.toml` and `docs/` live in `ecgenius-wp5/`, so this report sits in `ecgenius-wp5/docs/research/shared_backbone/`.

---

## 1. Repository overview

| Area | Finding |
|---|---|
| Repo | `e:\ecgenius-specialist-experts` (git, branch `main`, 5 commits). Package in `ecgenius-wp5/src/ecgenius/`. Only untracked files: two pipeline PNGs. |
| Packages present | `datasets/` (LUDB only), `splits/` (LUDB only), `measure/` (WP5G), `eval/` (delineation metrics only), `experts/` and `uncertainty/` (empty `.gitkeep`). |
| **No `backbone/`, no training loop, no generic metrics, no calibration, no experiment tracker** exist yet. |
| Tests | 11 pytest files, all WP5G / LUDB. `pyproject` sets `pythonpath=["src"]`, `testpaths=["tests"]`, ruff line length 100. |
| Dependencies declared | numpy, scipy, scikit-learn, torch (unpinned), wfdb, pyyaml, matplotlib, neurokit2. |
| Docs | `docs/00–04` plan docs, `licences.md`, `verification_log.md`, `novelty_memo.md`, 5G explainer/dev-log. `PROJECT_TRACKER.md`, `OPEN_QUESTIONS.md` at package root. Root `ECGenius_docs/` duplicates `docs/00–04`. |
| Plan PDF | Two-person plan (read via pdftotext): §4.2, §6.3, §7.2, §8 define the backbone role and API. |

### Environment (important)
- **No PyTorch is installed in any Python on PATH** (3.11, 3.12, 3.13 checked; `torch` import fails). LightECGNet's own reports record Python 3.11.9 + torch 2.5.1+cu121 on the same RTX 4060 Laptop (8 GB), but I could not find that environment. Needs your decision (see §D).
- GPU: RTX 4060 Laptop, 8188 MiB, 0 MiB used. Disk: **21 GB free on E:** (90% used).
- LightECGNet measured peak 4.4 GB VRAM at batch 256 for training → a shared GPU budget is fine for the 376K model; ECGFounder fine-tuning will be tight.

## 2. Existing architecture (project level)
Plan: raw ECG → preprocessing/quality → **shared backbone** → expert branches 5G/5B/5C/5E. Plan §4.2 says the backbone is **optional per expert at first**, so standalone vs shared-representation can be compared; candidates are ECGFounder and LightECGNet v2, "evaluated experimentally rather than assuming one is superior". Paper 1 RQ1 and baselines (`03_paper_strategy.md`) need: (a) single multi-label head on backbone, (b) specialist head (+5G), (c) LightECGNet v2, (e) a second foundation model with linear probe.

Plan API (PDF §7.2): `shared_backbone(ecg, lead_mask)` → `global_embedding`, `temporal_embeddings`, `lead_embeddings`, `feature_mask`. Plan repo layout: `backbone/{ecgfounder.py, lightecgnet.py, feature_extractor.py}`, `preprocessing/{filters,resampling,signal_quality}.py`.

**Conflicts / things to reconcile**
1. Plan lists `lead_embeddings` as a backbone output. For LightECGNet this is **not genuinely available** (see §4). Per your instruction, I will expose it as `None` + mask, not fabricate it.
2. `PROJECT_TRACKER` T7 / `OPEN_QUESTIONS` #1 say LightECGNet v2 code is "blocked / not handed over" — now stale; the code and checkpoints exist in `E:\LightECGNet`. Tracker should be updated when we proceed.
3. `licences.md` says ECGFounder is MIT but also flags that models pretrained on restricted HEEDB may need legal review for weight redistribution. Not resolved.

## 3. Existing preprocessing pipelines (two incompatible conventions)

| | LightECGNet (`research/scripts/common.py`) | WP5G (`measure/preprocessing.py`) |
|---|---|---|
| Layout | `(12, T)` channels-first | `(n_samples, n_leads)` |
| Rate | 500 Hz, 10 s, `(12, 5000)`; zero-pad / crop | any `fs`; polyphase `resample_poly` |
| Filter | Butterworth order 3, 0.5–40 Hz, `filtfilt`, **cast back to int16 in-place (finding F13)** | order 4, `sosfiltfilt`, same band |
| Norm | per-lead z-score (per record) | per-lead z-score (optional) |
| Lead order | WFDB header order of Chapman/Ningbo `.mat` | LUDB `LEADS` |

Consequences:
- **Per-lead z-scoring removes absolute amplitude.** Checkpoints require it, but your brief (and 5E voltage/LVH, WP5G ST in µV) needs amplitude preserved. Design: preprocessing returns model input *and* keeps per-lead `mean/std` (and raw-amplitude flag/units) as metadata for downstream use.
- Reusable from WP5G: `resample_signal` (proper polyphase), `bandpass_filter`/`notch_filter` structure. LightECGNet-checkpoint inference must replicate its order-3 filter to be faithful; I'll support both via config and record which was used.
- Lead order of each dataset (Chapman, PTB-XL, EchoNext, LUDB) must be checked against `[I, II, III, aVR, aVL, aVF, V1–V6]` before use; not yet verified for EchoNext/PTB-XL (no data local).

## 4. LightECGNet — actual current state

**Key finding: the "improved" LightECGNet does not exist yet.** `LightECGNet_Revised_Plan.md` shows Phases 0–2 done (freeze, audit, new split); Phase 3 (clean port with GPU augmentation, baselines, new reference models) and Phase 4 (architecture improvements: lead attention, SE, stem, pooling…) **have not started**. There is no new model code and no new-protocol checkpoint. What exists:

- Code: `Old/LightECGNet_v2_FIXED_faster.ipynb` and a verbatim copy of the model classes in `research/scripts/common.py` (`LightECGNetV2`, `DSConv1d`, `SEBlock1d`, `LeadAttention`, `DilatedTCNBlock`). `E:\LightECGNet` is a git repo with **zero commits**. (`old/` and `Old/` are the same directory on Windows.)
- Checkpoints (frozen, SHA-256 in `research/baseline_frozen/SHA256.json`): `lightv2_p1_fold{0,1,2}.pt`, `lightv2_ft_fold0.pt`, + per-class thresholds, `classes.json` (45 classes). **376,108 params / 1.50 MB** (not the paper's 680K/2.7 MB, finding F8).
- Trained on the old random, record-level split (no patient IDs; Phase 2 found only ~68 exact-duplicate pairs). Phase 2 `split_v1` (70/15/15, grouped, seed 2026) exists, but **no model has been trained on it**.
- Honest numbers (Phase 1): macro-AUROC 0.963 (95% CI 0.953–0.970); F1 0.3956 reproduces, but its test-tuned threshold offset is leakage; deployable F1 ≈ 0.385. 12/45 classes have <10 test positives. AF/AFIB labels probably swapped.
- Cache: `research/cache/signals_f32.npy` (10.7 GB, 44,476×12×5000).

### Architecture facts relevant to the backbone
```
(B,12,5000) → LeadAttention → 3 parallel DS-conv stems (k3,k7,k15; 16+16+32) → concat 64 → 1×1 proj → AvgPool2
  → TCN1 ×2 (64ch, 2500)  → Pool2 → TCN2 ×2 (128ch, 1250) → Pool2 → TCN3 ×2 (256ch, 625)
  → [max‖mean over time] = 512-d → Linear 512→256 → ReLU → Dropout → Linear 256→45
```
Representations that are **genuinely available**:
| Representation | Shape | Verdict |
|---|---|---|
| Global embedding (pre-head) | 512 (max‖mean pool); 256 (head hidden) | ✅ expose 512 as primary, 256 optional |
| Temporal feature map | `(256, 625)`, stride 8 = 16 ms/step @500 Hz | ✅ main input for rhythm (5B) |
| Multi-scale intermediates | `(64,2500)`, `(128,1250)`, `(256,625)` | ✅ expose as `intermediate` dict |
| **Lead-wise features** | — | ❌ **not available**: the first conv mixes all 12 leads (leads are channels). Only a 12-d lead gain exists. |
| **Attention-enhanced representation** | — | ❌ **Lead Attention is input-independent** (Phase 1: per-lead weight std across samples = exactly 0.0, because pooled z-scored input ≈ 0). It's a fixed gain; exposing it as "attention" would mislead. Expose gains only as static metadata, if at all. |

Limitations: receptive field of the max-pooled 512-d vector discards timing (bad for pause/paroxysmal AF → use the temporal map); BatchNorm + dropout need eval-mode discipline when frozen; fixed 10 s @ 500 Hz (shorter inputs were zero-padded in training; 250 Hz data must be resampled); trained on one 45-label corpus (Chapman/Ningbo-like), so embeddings are not guaranteed to transfer to structural (5E) tasks.

**Implication:** a wrapper/adapter around the *frozen* v2 model is feasible now with no change to training code. Phase 4 improvements will change dims and may add true lead-wise structure; the adapter must therefore be **config-driven and re-registrable**, and tests must not hardcode 512/256/625. Any benchmark with the old checkpoints must be labelled "LightECGNet v2 (legacy checkpoint, old split)", and must not be evaluated on Chapman/Ningbo val/test splits (leak). External datasets (CPSC-2018 local, PTB-XL, EchoNext) are fine.

## 5. WP5G (Person 1) — actual state

- Delineation only: P / QRS / T `WaveEvent(wave, onset, peak, offset)` per lead (`measure/fiducials.py`); `ArbitratedEvent(event, confidence, source)` from `hybrid_arbiter.arbitrate(classical_events, resunet_events, fs, resunet_probs, signal)`.
- Models: NeuroKit2 DWT classical delineator; `ResUNet1D` (v2 trained **single-lead**, `n_leads=1`, base 16 ch, 3 stages) → per-sample class logits `(B, n_leads, 4, L)`; mask codec; physiological post-processing.
- **No measurement schema yet**: PR/QRS/QT/QTc/axis/ST "clinical measurement engine" is listed as *next* in the tracker. The plan's measurement output (R-peaks, RR, PR, QRS, QT…, per-measurement confidence) is therefore *not implemented*; only fiducial events + confidence + source exist.
- Training/eval on LUDB only (200 records, 500 Hz; 140/30/30 patient split); results JSONs committed (`hybrid_arbiter_ludb.json`: lead II test QRS 1.0 sens/2.4 ms, P 1.0/4.8 ms, T 0.968/9.2 ms). **No ResUNet checkpoint is present locally** (`results/resunet_ludb_best.pt` is gitignored and absent).
- Input: per-lead 1-D signal, band-passed, resampled to working rate, z-scored (no amplitude info), `(n_samples, n_leads)` layout. QTDB external validation not yet done.
- Intermediate features: encoder/bottleneck of ResUNet exist but are single-lead, LUDB-tuned and unexposed → **recommend WP5G stays an independent measurement module**; integrate at the *measurement* level (values + validity masks + confidence), not by sharing weights.

**Proposed integration (to be formalized in `INTEGRATION_CONTRACT.md`)** — backbone never imports WP5G. Downstream experts receive `{backbone outputs}` + optional `{measurements, measurement_valid_mask, measurement_confidence, source ∈ {predicted, reference, absent}}`; three fusion modes: waveform-only, +predicted, +reference. Missing → mask=0 and explicit indicator, never zero-fill. Because WP5G's measurement schema doesn't exist yet, the contract will be written against the **actual** `WaveEvent`/`ArbitratedEvent` schema plus a clearly-marked *provisional* measurement schema to be agreed with Person 1.

## 6. Existing training / evaluation infrastructure
| Item | Status |
|---|---|
| Training loops | Only `scripts/train_resunet_ludb.py` (WP5G-specific; early stop + ReduceLROnPlateau; records git hash). LightECGNet's loop lives in the notebook and is being rewritten (its Phase 3). |
| Metrics | `eval/delineation_metrics.py` only. LightECGNet has `research/scripts/metrics_lib.py` (bootstrap, macro/micro etc.) — **reusable by copying/importing, not yet packaged**. |
| Calibration | none (plan §5: temperature/isotonic on held-out data). |
| Experiment tracking | none; convention = JSON results with git hash. |
| Splits | LUDB patient split JSON; LightECGNet `split_v1.npz` (grouped, multi-label stratified). |

## 7. Research-plan findings relevant to the backbone
- Backbone choice is **a WP4 bake-off outcome**, not predetermined. Evidence in `01_project_context.md`: bigger ≠ better; supervised CNN ECGFounder consistently among leaders (tagged [R, P]).
- ECGFounder is referenced as the best on AF in FOUND-AF [P, R] and as the "second public foundation model" baseline. Plan lists ECGFounder ≈ 33.8M params vs LightECGNet 0.376M (~90× gap) → latency/size comparison is itself a paper result.
- Required comparison rows (Paper 1 + backbone plan): frozen+linear, frozen+MLP, partial FT for each backbone (B1–B6 in your brief).
- Shared protocol (§3 of WP5 plan): patient-level frozen splits, calibration on held-out data, thresholds set on dev data, seeds, JSON + git hash.
- Data-governance: EchoNext/MIMIC-ECHO/HEEDB are credentialed → local-only processing; none currently available on disk.

## 8. Intended role of the backbone (my reading)
A **representation provider**, not a classifier: `ecg → {global, temporal, intermediates, (lead-wise if real), masks, metadata}`; frozen by default; swappable (LightECGNet / ECGFounder / future); experts consume it optionally and independently of WP5G.

## 9. Components to reuse
- LightECGNet model classes (import from a pinned copy of `common.py`; do not re-implement) + `classes.json`, thresholds, SHA-256 provenance.
- LightECGNet `metrics_lib.py` (bootstrap/metrics) as the starting point for shared metrics.
- WP5G `resample_signal`, filter helpers (import, don't modify).
- LUDB/LightECGNet split conventions and the JSON-with-git-hash results convention from `train_resunet_ludb.py`.
- pytest/ruff config of `ecgenius-wp5`.

## 10. Missing components
Torch environment; `backbone/` package; unified preprocessing with amplitude metadata; ECGFounder code + weights; generic trainer (probe / MLP / partial / full FT / adapters); full metric set (AUPRC, MCC, balanced acc, confusion, params, latency, memory); calibration (temperature, ECE, Brier, reliability); experiment tracker; any benchmarking dataset with labels loaded in this repo (only LUDB, which has no classification labels; CPSC-2018 and Chapman/Ningbo are in `E:\LightECGNet\dataset`, outside this repo).

## 11. Risks and dependencies
| Risk | Impact | Mitigation |
|---|---|---|
| LightECGNet improvements not started; dims/arch will change | Rework of adapter | Config-driven adapter; shape-agnostic tests; legacy tag in metadata |
| Legacy checkpoints trained on Chapman/Ningbo old split | Leakage if evaluated on it | Benchmark only on external sets (CPSC-2018, PTB-XL…) or wait for new-split retrain |
| No lead-wise / true attention features in LightECGNet | Plan API field empty | Return `None` + mask; document; revisit after Phase 4 |
| ECGFounder weights/licence/size: not downloaded; sources I could confirm only partially (GitHub `PKUDigitalHealth/ECGFounder`; checkpoint reportedly `12_lead_ECGFounder.pth`; weight licence **unverified**; pretrained on HEEDB) | May be blocked or unusable for release | Inspect repo + licence first; check disk (21 GB free); adapter stub if blocked; no integration claim until loaded & tested |
| Torch not installed; python version choice | Can't run anything | Locate LightECGNet env or approve a new venv (no upgrades of existing) |
| 8 GB VRAM | ECGFounder (~34M) full FT at 10 s×12 leads is borderline | Mixed precision, small batch, gradient checkpointing; partial FT focus |
| Labelled data for a backbone benchmark is scarce locally (CPSC-2018 ~9 classes, 6.9k records; EchoNext not credentialed) | Predictive benchmarks limited | Run only what's supported; otherwise report technical results separately |
| WP5G measurement API not final | Contract may change | Mark provisional fields; versioned contract |
| Amplitude loss from z-score | Hurts 5E/5G fusion | Preserve per-lead scale metadata |

## 12. Recommended backbone architecture

**A. Unified interface** `ECGBackbone(nn.Module)`: `forward(x, lead_mask=None) -> BackboneOutput` (dict-like dataclass): `global_embedding (B,D)`, `temporal_features (B,C,T') | None`, `lead_features (B,L,D_l) | None`, `intermediate {name: tensor}`, `feature_mask`/`availability` flags per field, `metadata` (name, dims, fs, lead order, checkpoint id + SHA-256, preprocessing config, `is_legacy`). Properties `freeze()`, `set_trainable(stages)`, `parameter_groups()`.

**B. LightECGNet adapter** — thin wrapper holding an unmodified `LightECGNetV2`; forward hooks/explicit re-run of submodules to return pre-head features; classifier head optionally retained so original behaviour is preserved. Primary lightweight backbone: **yes**, as a *candidate*; its value as a general encoder is an experimental question (trained for one 45-label task) — B1–B3 answer it. 

**C. ECGFounder adapter** — alternative pretrained backbone (Net1D / RegNet-style CNN, 12-lead, 500 Hz, 10 s, ~150-class pretraining on HEEDB per arXiv 2410.04133 — to verify from code). Integrate **if** repo + weights are obtainable and licensing allows; expose global embedding and temporal map; lead-wise only if architecture really keeps leads separate. Not assumed better.

**D. Preprocessing module** (`preprocessing/`): validate shape/NaN/flat-lead; configurable fs, resample (reuse WP5G polyphase), lead reorder, pad/crop, filter profile (`lightecgnet_v2_legacy` vs `standard`), normalization (per-record z-score *with stats retained*; optional train-fitted global stats, fit on train only), units, missing-lead mask + zero-fill-with-mask policy, config hash saved with every run.

**E. Training infra**: strategies = linear probe, MLP probe, partial FT (last-k stages), full FT, adapters (LoRA-style / bottleneck, only for ECGFounder if it makes sense); AMP, clip, scheduler, early stopping on val, checkpointing, seeds/determinism, YAML configs, JSONL logs.

**F. Evaluation & calibration** per brief (metrics, efficiency, temperature scaling fit on val only, ECE/Brier/reliability, persisted params).

**G. WP5G**: independent; contract + a `MeasurementBundle` data type with values/mask/confidence/source; no code dependency.

Additional components I consider necessary: a backbone **registry** (name→class→checkpoint+SHA), an **experiment record** writer, and feature-cache utility (so probes on frozen backbones run in seconds). Not necessary: attention/fusion modules (belong to experts).

## 13. Proposed implementation phases
1. Env + design freeze (approve interface). 2. Preprocessing. 3. Interface + LightECGNet adapter + tests. 4. Metrics/calibration/tracking. 5. Trainer + probes/FT. 6. ECGFounder investigation → adapter. 7. Smoke experiments (B1–B3 on available data; B4–B6 if weights load). 8. Integration contract, protocol docs, report.

---

## A. Recommended architecture — summary
- LightECGNet as primary lightweight backbone: **yes, via adapter on the legacy v2 checkpoint now; re-point to the improved model after its Phase 3/4.**
- ECGFounder: **yes as alternative, conditional on weights + licence**; stub otherwise.
- Expose: global embedding, temporal map, multi-scale intermediates, masks, metadata. Lead-wise and attention: **not for LightECGNet** (not real).
- WP5G: independent; fuse through measurement values + masks.
- Extra pieces: registry, feature cache, experiment-record writer.

## B. Implementation breakdown (effort = focused working days for one person + Claude Code)
| # | Task | Depends on | Effort |
|---|---|---|---|
| 0 | Env (torch, find/create venv), licence/weights check for ECGFounder | your approval | 0.5 d |
| 1 | Interface + registry + metadata + config schema | 0 | 1 d |
| 2 | Preprocessing + validation + resampling + masks + tests | 1 | 2 d |
| 3 | LightECGNet adapter (features, freeze, partial FT, head preserved, legacy ckpt load + SHA) + tests | 1,2 | 1.5 d |
| 4 | Metrics + efficiency + calibration + record writer | 1 | 2.5 d |
| 5 | Trainer (probe/MLP/partial/full, AMP, ES, ckpt, seeds) + feature cache | 3,4 | 3 d |
| 6 | ECGFounder: inspect, load, adapter, test | 0,1 | 2–4 d (blocked → 0.5 d stub) |
| 7 | Smoke/benchmark experiments on available labelled data | 3,5 (,6) | 2–3 d |
| 8 | Docs: ARCHITECTURE, CONTRACT, PROTOCOL, LOG, EVIDENCE, REPORT; figures/tables from real results | all | 2.5 d |

## C. ETA
| Component | Minimum working | Research-ready |
|---|---|---|
| Architecture & interface design | 0.5 d | 1.5 d |
| LightECGNet integration | 1 d | 2 d |
| ECGFounder integration | 0.5 d (stub) | 3–4 d |
| Preprocessing + training infra | 3 d | 6 d |
| Evaluation/calibration | 1 d | 3 d |
| Testing + documentation | 1.5 d | 4 d |
| Experiments | 0.5 d (technical only) | 3 d |
| **Total** | **≈ 7–8 working days** | **≈ 20–23 working days (4–5 weeks)** |

Uncertainties: LightECGNet improvements (could invalidate dims; the benchmark rows B1–B3 would need rerunning, +2–3 d); ECGFounder weights/licence/VRAM (±1 week); torch env availability; availability of labelled external data (only CPSC-2018 local); EchoNext credentialing (5E structural evaluation impossible until then); WP5G measurement schema not final.

## D. Decisions I need from you (approval checkpoint)
1. Approve the plan/ETA and the **interface** (including `lead_features=None` for LightECGNet).
2. **Python/torch env:** where is the LightECGNet environment (py3.11, torch 2.5.1+cu121)? If not recoverable, may I create a new venv on E: (~3–5 GB, 21 GB free) with torch 2.5.1+cu121 to match?
3. May I clone the ECGFounder repo and, after checking its licence and size, download the single 12-lead checkpoint?
4. Benchmark data: use CPSC-2018 (+ PTB-XL if you have/permit download) as the labelled external set, and treat the legacy v2 checkpoints as "legacy" — acceptable? Or wait for the new-split LightECGNet retrain?
5. Where should backbone code live: `ecgenius-wp5/src/ecgenius/backbone/` + `preprocessing/` (my proposal; consistent with plan §8), importing LightECGNet code through a pinned vendored copy with SHA-256 rather than a path to `E:\LightECGNet`?

**Stopped here. No backbone code written; nothing committed.**
