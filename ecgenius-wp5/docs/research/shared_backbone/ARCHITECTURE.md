# Shared Backbone — Architecture

Code: `src/ecgenius/backbone/`, `preprocessing/`, `training/`, `evaluation/`, `calibration/`. No WP5B/C/E/G logic; no import of `ecgenius.measure` (WP5G) anywhere.

## 1. Interface
```python
bb = build_backbone("lightecgnet_v2_legacy", checkpoint=...)   # or "ecgfounder_12lead"
out = bb(x, lead_mask=None, time_mask=None)                    # x: (B,12,T) float32, preprocessed
out.global_embedding   # (B,D)
out.temporal_features  # (B,C,T') or None
out.lead_features      # (B,12,F) or None  -> None for BOTH current backbones (leads fused by first conv)
out.intermediate       # {name: (B,C,T)} multi-scale maps
out.feature_mask       # {"lead": (B,12) bool|None, "temporal": (B,T') bool|None}
out.metadata           # JSON-serialisable: dims, availability flags, fs, lead order, ckpt SHA-256, required preprocessing
```
Fields a model cannot genuinely provide are `None`, and `metadata["available"]` says so. Nothing is derived to fill gaps.
`ECGBackbone` also provides `freeze()` (no grads + permanent eval mode, so BatchNorm statistics cannot drift), `unfreeze_stages([...])` (partial fine-tuning; non-tuned stages stay in eval mode), `unfreeze_all()`, `stage_names`, `n_parameters()`.
Backbones are created through a registry (`build_backbone(name, **kw)`); future models (the improved LightECGNet, other foundation models) register themselves.

## 2. Backbones
| | `lightecgnet_v2_legacy` | `ecgfounder_12lead` |
|---|---|---|
| Source | `E:\LightECGNet` v2 model classes, vendored verbatim (`_lightecgnet_v2_legacy.py`); checkpoints = frozen **old-split** baselines | Official `PKUDigitalHealth/ECGFounder` Net1D (vendored verbatim, MIT) + `12_lead_ECGFounder.pth` |
| Params / size | 376,108 / 1.5 MB | 30.8 M / 123 MB (fp32 params) |
| Global embedding | 512 (max‖mean pool) or 256 (head hidden) | 1024 (time-mean of last stage) |
| Temporal map | (256, 625), 16 ms/step | (1024, 20), 0.5 s/step |
| Intermediates | stem, tcn1, tcn2, tcn3 | stage0 … stage6 |
| Lead-wise features | **not available** | **not available** |
| Attention maps | **not available** (Lead Attention has zero variance across samples; only a static 12-d gain is reported) | none in model |
| Original head kept | 45 classes (`classify`) — output identical to original (tested) | 150 classes (`classify`) |
| Preprocessing required | `PreprocConfig(filter="legacy_v2", norm="record_zscore")` | `PreprocConfig.ecgfounder()` (50 Hz notch, 0.67–40 Hz, median baseline removal, scalar z-score) |
| Status | **legacy**; must be replaced by the improved/new-split model for any paper-grade claim | official weights loaded with strict key matching and tested |

Wrong preprocessing silently degrades both models; `metadata["input"]["required_preproc"]` carries the exact config and experiment records store its hash.

## 3. Preprocessing (`preprocess_ecg`)
Input any `(leads,T)` record + **mandatory** `fs_in` (+ optional lead names). Steps: lead reorder to the standard order (I, II, III, aVR, aVL, aVF, V1–V6) → invalid-lead detection (NaN / flat) → polyphase resampling (`resample_poly`) → filter profile → crop to / zero-pad to 10 s → normalisation (`record_zscore`, `scalar_zscore`, or `global_zscore` with TRAIN-fitted stats) → returns signal, `lead_mask`, `time_mask` (padding), `scale` (per-lead mean/std **before** normalisation, so amplitude is not lost), config + hash, warnings. Invalid leads are zero-filled **and** flagged — never silently used.
Known deviation from the legacy notebook: filtering in float32 (no int16 truncation, finding F13) and z-score statistics from valid samples only (the notebook included zero padding).

## 4. Training infrastructure (`training/`)
`configure_strategy(model, "linear_probe" | "mlp_probe" | "partial_ft" | "full_ft", stages=...)` → optimizer param groups (head `lr`, backbone `backbone_lr`). `fit()`: AdamW/SGD, cosine/plateau schedule + warm-up, AMP, grad clipping, masked BCE (unknown labels excluded, not zero), early stopping on val, best-weight restore, `best.pt` + `history.json`. `seed_everything`, `extract_features` + cache key (checkpoint SHA + preproc hash + split), `ExperimentRecord` (config, environment, read-only git rev + dirty flag, status planned/running/completed/failed, grade exploratory/publication, failure log, pseudonymized predictions). Adapter-based fine-tuning is **not implemented** (not needed for the current backbones; interface leaves room).

## 5. Evaluation & calibration
`multilabel_metrics` (AUROC, AUPRC, accuracy, precision, recall, F1 macro/micro, balanced accuracy, MCC, confusion matrices, valid-label masks, "not estimable" classes), `bootstrap_ci` (group-aware), `measure_efficiency` (params, size, FLOPs via `torch.utils.flop_counter`, median/p95 latency, peak GPU memory). `TemperatureScaler` refuses `split="test"`; ECE, Brier, reliability curve/plot, JSON save/load.

## 6. Design decisions
1. Wrap, don't modify: both source models are vendored verbatim; no edit in `E:\LightECGNet` or WP5G.
2. Honest `None` instead of fabricated lead-wise features.
3. LightECGNet adapter is shape-agnostic by design: dimensions live in `metadata`; tests assert current values and must be updated when the improved model is registered under a new name.
4. WP5G independence: integration is through plain arrays/masks defined in `INTEGRATION_CONTRACT.md`.
