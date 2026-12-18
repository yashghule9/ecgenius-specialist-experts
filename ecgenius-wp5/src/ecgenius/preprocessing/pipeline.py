"""Backbone input standardisation: any (leads, time) 12-lead record -> (12, fs*duration) model input.

Deliberately independent of `ecgenius.measure` (WP5G): resampling is re-implemented here with the same
polyphase method so the backbone has no dependency on Person 1's modules.

Design rules (from the approved plan):
  * never assume a sampling rate: `fs_in` is mandatory;
  * lead order is explicit; missing/invalid leads are zero-filled AND flagged in `lead_mask`;
  * per-lead z-scoring (needed by the legacy LightECGNet checkpoints) discards amplitude, so the
    original per-lead mean/std (in `units`) are returned in `scale` for downstream use;
  * dataset-level normalisation statistics are fitted on TRAIN records only (`fit_global_stats`);
  * every result carries the config + its hash so it can be written into experiment records.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from fractions import Fraction

import numpy as np
from scipy import signal as sp

STANDARD_LEADS: tuple[str, ...] = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
_FILTERS = ("none", "legacy_v2", "standard", "ecgfounder")  # legacy_v2: butter(3) filtfilt, as the LightECGNet v2 checkpoints
_NORMS = ("none", "record_zscore", "scalar_zscore", "global_zscore")  # scalar_zscore: one mean/std over ALL leads (ECGFounder)


@dataclass(frozen=True)
class PreprocConfig:
    target_fs: float = 500.0
    duration_s: float = 10.0
    lead_order: tuple[str, ...] = STANDARD_LEADS
    filter: str = "legacy_v2"
    band_hz: tuple[float, float] = (0.5, 40.0)  # ecgfounder profile uses (0.67, 40.0)
    norm: str = "record_zscore"
    flat_std_eps: float = 1e-6  # raw-unit std below this => lead is "flat" (invalid)
    max_invalid_leads: int = 12  # records with more invalid leads than this raise

    @staticmethod
    def ecgfounder() -> "PreprocConfig":
        return PreprocConfig(filter="ecgfounder", band_hz=(0.67, 40.0), norm="scalar_zscore")

    def __post_init__(self):
        if self.filter not in _FILTERS or self.norm not in _NORMS:
            raise ValueError(f"filter in {_FILTERS}, norm in {_NORMS}")

    @property
    def n_samples(self) -> int:
        return int(round(self.target_fs * self.duration_s))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lead_order"], d["band_hz"] = list(d["lead_order"]), list(d["band_hz"])
        return d

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


@dataclass
class PreprocResult:
    signal: np.ndarray  # (12, n_samples) float32, model input
    lead_mask: np.ndarray  # (12,) bool, True = lead valid
    time_mask: np.ndarray  # (n_samples,) bool, False = zero padding
    scale: np.ndarray  # (12, 2) float32: per-lead (mean, std) of the filtered signal BEFORE normalisation, input units
    config: dict
    config_hash: str
    fs_in: float
    warnings: list[str] = field(default_factory=list)


def _resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if fs_in == fs_out:
        return x
    r = Fraction(fs_out).limit_denominator(1000) / Fraction(fs_in).limit_denominator(1000)
    return sp.resample_poly(x, r.numerator, r.denominator, axis=-1)


def _filter(x: np.ndarray, fs: float, cfg: PreprocConfig) -> np.ndarray:
    if cfg.filter == "none":
        return x
    lo, hi = cfg.band_hz
    if not 0 < lo < hi < fs / 2:
        raise ValueError(f"band {cfg.band_hz} invalid for fs={fs}")
    if cfg.filter == "legacy_v2":  # replicates notebook: order-3 ba filtfilt (float32 here, not int16-truncated)
        b, a = sp.butter(3, [lo / (fs / 2), hi / (fs / 2)], btype="band")
        return sp.filtfilt(b, a, x, axis=-1)
    if cfg.filter == "ecgfounder":  # replicates ECGFounder util.filter_bandpass (notch50 -> butter4 -> minus 0.4 s median baseline)
        b, a = sp.iirnotch(50.0, 30.0, fs)
        y = sp.filtfilt(b, a, x, axis=-1)
        b, a = sp.butter(4, [lo, hi], btype="bandpass", fs=fs)
        y = sp.filtfilt(b, a, y, axis=-1)
        k = int(0.4 * fs) + 1
        k += (k % 2 == 0)
        return y - np.stack([sp.medfilt(r, kernel_size=k) for r in y])
    sos = sp.butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band", output="sos")
    return sp.sosfiltfilt(sos, x, axis=-1)


def fit_global_stats(train_signals: np.ndarray) -> dict:
    """Per-lead mean/std over TRAIN records only. `train_signals`: (N, 12, T) after filtering, valid leads only."""
    return {"mean": train_signals.mean(axis=(0, 2)).tolist(), "std": (train_signals.std(axis=(0, 2)) + 1e-8).tolist()}


def preprocess_ecg(
    ecg: np.ndarray,
    fs_in: float,
    cfg: PreprocConfig | None = None,
    lead_names: tuple[str, ...] | None = None,
    channels_first: bool = True,
    global_stats: dict | None = None,
) -> PreprocResult:
    """Standardise one record. `ecg`: (n_leads, T) (or (T, n_leads) with channels_first=False), in physical/ADC units."""
    cfg = cfg or PreprocConfig()
    if not fs_in or fs_in <= 0:
        raise ValueError("fs_in must be given explicitly and be > 0")
    x = np.asarray(ecg, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected 2-D array, got shape {x.shape}")
    if not channels_first:
        x = x.T
    lead_names = tuple(lead_names) if lead_names is not None else cfg.lead_order
    if x.shape[0] != len(lead_names):
        raise ValueError(f"{x.shape[0]} channels but {len(lead_names)} lead names; pass lead_names or fix layout")
    warns: list[str] = []

    # reorder / insert missing leads (as NaN -> invalid)
    full = np.full((len(cfg.lead_order), x.shape[1]), np.nan)
    for i, name in enumerate(lead_names):
        if name in cfg.lead_order:
            full[cfg.lead_order.index(name)] = x[i]
        else:
            warns.append(f"lead {name!r} not in lead_order, dropped")
    # per-lead validity: finite and non-flat
    lead_mask = np.isfinite(full).all(axis=1) & (np.nan_to_num(full).std(axis=1) > cfg.flat_std_eps)
    if (~lead_mask).sum() > cfg.max_invalid_leads:
        raise ValueError(f"{(~lead_mask).sum()} invalid leads")
    if (~lead_mask).any():
        warns.append("invalid leads: " + ",".join(n for n, m in zip(cfg.lead_order, lead_mask) if not m))
    full[~lead_mask] = 0.0

    full = _resample(full, fs_in, cfg.target_fs)
    full = _filter(full, cfg.target_fs, cfg)
    full[~lead_mask] = 0.0

    n = cfg.n_samples
    time_mask = np.zeros(n, dtype=bool)
    L = full.shape[1]
    if L >= n:
        full = full[:, :n]
        time_mask[:] = True
        if L > n:
            warns.append(f"cropped {L}->{n} samples (first {cfg.duration_s}s kept)")
    else:
        full = np.concatenate([full, np.zeros((full.shape[0], n - L))], axis=1)
        time_mask[:L] = True
        warns.append(f"zero-padded {L}->{n} samples")

    tm = time_mask
    mean = np.where(lead_mask, full[:, tm].mean(axis=1), 0.0)
    std = np.where(lead_mask, full[:, tm].std(axis=1), 0.0)
    scale = np.stack([mean, std], axis=1).astype(np.float32)
    if cfg.norm == "record_zscore":  # notebook stats include padding; we use valid samples only (documented deviation)
        full = (full - mean[:, None]) / (std[:, None] + 1e-8)
    elif cfg.norm == "scalar_zscore":  # one mean/std over all valid leads: keeps inter-lead amplitude ratios
        v = full[lead_mask][:, tm]
        full = (full - v.mean()) / (v.std() + 1e-8)
    elif cfg.norm == "global_zscore":
        if global_stats is None:
            raise ValueError("norm='global_zscore' needs global_stats fitted on training data")
        full = (full - np.array(global_stats["mean"])[:, None]) / np.array(global_stats["std"])[:, None]
    full[~lead_mask] = 0.0
    full[:, ~tm] = 0.0
    return PreprocResult(full.astype(np.float32), lead_mask, time_mask, scale, cfg.to_dict(), cfg.hash(), float(fs_in), warns)
