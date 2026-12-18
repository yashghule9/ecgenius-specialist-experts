# Experiment Protocol — Shared Backbone

## Research questions
RQ-B1. Does a frozen 0.38 M-parameter LightECGNet representation support downstream ECG tasks comparably to a 30.8 M-parameter pretrained ECGFounder representation?
RQ-B2. How much does a non-linear head / partial fine-tuning add over a linear probe, per backbone?
RQ-B3. What is the cost (parameters, FLOPs, latency, memory) per unit of performance?
(Hypotheses are not pre-assumed; neither backbone is expected to win a priori.)

## Experiment matrix
| ID | Backbone | Strategy | Implemented | Run |
|---|---|---|---|---|
| B1 | LightECGNet | frozen + linear probe | ✔ | exploratory (legacy ckpt) |
| B2 | LightECGNet | frozen + MLP head | ✔ | exploratory (legacy ckpt) |
| B3 | LightECGNet | partial FT (tcn3 + new head) | ✔ | exploratory (legacy ckpt) |
| B4 | ECGFounder | frozen + linear probe | ✔ | exploratory |
| B5 | ECGFounder | frozen + MLP head | ✔ | exploratory |
| B6 | ECGFounder | partial FT (stage6 + new head) | ✔ | see EXPERIMENT_LOG |
Full fine-tuning and adapter fine-tuning: infrastructure supports full FT; not run (8 GB GPU, not needed for the current question); adapters not implemented.

## Evidence grades
- **exploratory**: any result with a legacy LightECGNet checkpoint, or with record-level splits lacking patient IDs, or with unverified pretraining overlap. All results to date.
- **publication**: requires (a) improved LightECGNet retrained on `split_v1` (grouped, 70/15/15) from `E:\LightECGNet` Phase 3/4, (b) patient-level or documented-grouped splits, (c) external sets verified disjoint from all training/pretraining data, (d) multi-seed (≥3) runs with CIs, (e) pre-registered protocol. Not yet satisfied.

## Data and splits (exploratory benchmark)
CPSC-2018, 6,877 records, 9 labels (Normal, AF, I-AVB, LBBB, RBBB, PAC, PVC, STD, STE), read from `E:\LightECGNet\dataset\CPSC` (read-only). Random record-level split 70/15/15, seed 2026 → `configs/splits/cpsc2018_backbone_v1.json` (indices + per-class positives). No patient identifiers exist; one-record-per-patient is **unverified**; duplicates not audited. No filename overlap with LightECGNet's training corpus (`JS*` records); content-level overlap not checked. ECGFounder pretraining (HEEDB) overlap with CPSC-2018 not verified. ⇒ no external-generalisation claim.

## Procedure (identical across backbones)
1. Backbone-specific required preprocessing (hash recorded), cached to `data/cache/cpsc2018/` (git-ignored).
2. Frozen features (eval mode); features standardised with TRAIN statistics only.
3. Heads trained on train, early-stopped on val (macro AUROC); partial FT: LR 1e-3 head / 1e-4 backbone, AMP, patience 5.
4. Temperature scaling and per-class F1-optimal thresholds fitted on **val only**; test evaluated once, frozen parameters.
5. Seed 0 only (exploratory; no variance estimate yet).
## Metrics
Macro/micro AUROC, AUPRC, F1; per-class metrics, balanced accuracy, MCC, confusion matrices; ECE, Brier (pre/post calibration); params, FLOPs, latency (GPU b1/b32, CPU 1 and all threads), peak GPU memory.
## Reproducibility
Every run: `results/backbone/experiments/<ID>/{record.json, history.json, best.pt, temperature.json, predictions_test.npz}` with config, environment, git rev (+dirty flag), seed, checkpoint SHA-256, preprocessing hash; predictions carry pseudonymized IDs only. Re-run: `python scripts/backbone_cpsc_benchmark.py {prep,features,probes,finetune,efficiency}`.
