# Integration Contract — Shared Backbone ↔ downstream experts ↔ WP5G (v0.1, provisional where marked)

## 1. Input contract
- Tensor `(B, 12, 5000)` float32, 500 Hz, 10 s, lead order **I, II, III, aVR, aVL, aVF, V1–V6**.
- Produced only by `ecgenius.preprocessing.preprocess_ecg(ecg, fs_in, cfg)`; `cfg` must equal `backbone.metadata()["input"]["required_preproc"]` (store `config_hash`).
- Other sampling rates (e.g. EchoNext 250 Hz) are resampled by the pipeline; `fs_in` is mandatory.
- Optional `lead_mask (B,12) bool` (False = missing/invalid lead, zero-filled) and `time_mask (B,5000) bool` (False = padding).
- Per-lead `scale (12,2)` (mean, std in input units, pre-normalisation) is returned by preprocessing for amplitude-dependent experts (voltage criteria, ST amplitude). Backbones never see it.

## 2. Output contract
`BackboneOutput` — see `ARCHITECTURE.md §1`. Dimensions are read from `metadata`, never hard-coded:

| backbone | global | temporal | lead-wise |
|---|---|---|---|
| lightecgnet_v2_legacy | 512 (or 256) | (256,625) | None |
| ecgfounder_12lead | 1024 | (1024,20) | None |

Experts must check `out.metadata["available"][field]` and handle `None`. Embeddings from different backbones/checkpoints are **not interchangeable**; persist `metadata["backbone"]`, checkpoint SHA-256 and preprocessing hash with anything derived from them (heads trained on one are invalid for another).

## 3. Checkpoint loading
`build_backbone(name, checkpoint=path)`; SHA-256 and status are recorded in `metadata["checkpoint"]`. LightECGNet legacy files come from `E:\LightECGNet\research\baseline_frozen` (read-only); ECGFounder from `E:\external\ecgfounder_weights` (HF `PKUDigitalHealth/ECGFounder`, MIT). Default `freeze=True`.

## 4. Safe usage rules
1. Fit any normalisation, class weights, calibration only on the correct split (train / val); test is read once.
2. Frozen features may be cached with `extract_features` (key = ckpt SHA + preproc hash + split).
3. Do not evaluate legacy LightECGNet on its own Chapman/Ningbo old-split val/test; do not claim "external" without confirming no overlap with pretraining/training data.

## 5. WP5G integration proposal (backbone does NOT import WP5G)
Actual WP5G outputs today (verified in code): `WaveEvent(wave∈{P,QRS,T}, onset, peak, offset)` per lead; `ArbitratedEvent(event, confidence, source)`. The clinical measurement engine (PR, QRS duration, QT/QTc, axis, ST, RR) is **not yet implemented**; the container below is a **provisional proposal to agree with Person 1**:

```python
@dataclass
class MeasurementBundle:                 # PROVISIONAL
    names: list[str]                     # e.g. ["rr_ms","pr_ms","qrs_ms","qtc_ms","axis_deg","st_V2_uV",...]
    values: np.ndarray                   # (n,) float, NaN where unavailable
    valid: np.ndarray                    # (n,) bool  -> mask, never zero-fill
    confidence: np.ndarray               # (n,) float in [0,1] (WP5G arbitration confidence where defined)
    source: str                          # "predicted" | "reference" | "absent"
    fs: float                            # sampling rate the sample indices refer to
```
Fusion modes for experts: (1) waveform only; (2) waveform + predicted WP5G; (3) waveform + reference annotations (labelled as upper bound). Fused input = `[global_embedding, values·valid, valid, confidence]`. Missing values are represented by `valid=False`, not by 0. Alignment: WP5G indices are in its working-rate samples; convert with the same `fs` ratio before relating to `temporal_features` (stride in metadata).
Backbone features are never fed into WP5G, and WP5G's ResUNet internals are not shared (single-lead, LUDB-trained; recommended to stay an independent module).

## 6. Example (future WP5B/C/E — not implemented here)
```python
from ecgenius.backbone import build_backbone
from ecgenius.preprocessing import PreprocConfig, preprocess_ecg
bb = build_backbone("ecgfounder_12lead", checkpoint=CKPT)           # frozen, eval
r  = preprocess_ecg(raw, fs_in=250, cfg=PreprocConfig.ecgfounder())    # EchoNext-style 250 Hz input
x  = torch.from_numpy(r.signal)[None]
out = bb(x, lead_mask=torch.from_numpy(r.lead_mask)[None], time_mask=torch.from_numpy(r.time_mask)[None])
emb = out.global_embedding                                             # rhythm: use out.temporal_features
logits = expert_head(torch.cat([emb, measurement_features], 1))        # expert-owned head
```
