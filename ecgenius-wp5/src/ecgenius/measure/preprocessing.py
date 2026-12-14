"""Shared ECG preprocessing: filtering, resampling, normalization.

Every signal here is (n_samples, n_leads), matching `ecgenius.datasets.ludb`.
This is the one place sampling-rate handling (notably the 250 Hz vs 500 Hz
split across LUDB/QTDB/EchoNext/PTB-XL) should live, so every expert that
calls into 5G sees already-harmonized signals.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal as sp_signal


def bandpass_filter(
    ecg: np.ndarray,
    fs: float,
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass, applied per lead along axis 0.

    Removes baseline wander (below `low_hz`) and high-frequency/EMG noise
    (above `high_hz`) without the phase shift a causal filter would add,
    which would otherwise bias fiducial-point timing.
    """
    nyquist = fs / 2.0
    if not 0 < low_hz < high_hz < nyquist:
        raise ValueError(
            f"need 0 < low_hz < high_hz < fs/2, got low={low_hz} high={high_hz} fs={fs}"
        )
    sos = sp_signal.butter(order, [low_hz / nyquist, high_hz / nyquist], btype="bandpass", output="sos")
    return sp_signal.sosfiltfilt(sos, ecg, axis=0).astype(ecg.dtype, copy=False)


def notch_filter(ecg: np.ndarray, fs: float, freq_hz: float = 50.0, quality: float = 30.0) -> np.ndarray:
    """Narrow notch at mains frequency (50 Hz or 60 Hz depending on recording site)."""
    nyquist = fs / 2.0
    if not 0 < freq_hz < nyquist:
        raise ValueError(f"notch freq_hz={freq_hz} must be below fs/2={nyquist}")
    b, a = sp_signal.iirnotch(freq_hz / nyquist, quality)
    return sp_signal.filtfilt(b, a, ecg, axis=0).astype(ecg.dtype, copy=False)


def resample_signal(ecg: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Resample to `fs_out` using polyphase filtering (exact rational ratio).

    Used to harmonize e.g. LUDB (500 Hz) and QTDB (250 Hz) onto one working
    rate. Sample-index fiducials must be rescaled by the same `fs_out / fs_in`
    ratio to stay aligned with the resampled signal.
    """
    if fs_in <= 0 or fs_out <= 0:
        raise ValueError(f"fs_in={fs_in} and fs_out={fs_out} must be positive")
    if fs_in == fs_out:
        return ecg.copy()
    ratio = Fraction(fs_out).limit_denominator() / Fraction(fs_in).limit_denominator()
    up, down = ratio.numerator, ratio.denominator
    return sp_signal.resample_poly(ecg, up, down, axis=0).astype(ecg.dtype, copy=False)


def rescale_sample_index(sample: int, fs_in: float, fs_out: float) -> int:
    """Map a fiducial sample index through the same ratio `resample_signal` used."""
    return round(sample * fs_out / fs_in)


def zscore_normalize(ecg: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-lead zero-mean, unit-variance normalization."""
    mean = ecg.mean(axis=0, keepdims=True)
    std = ecg.std(axis=0, keepdims=True)
    return (ecg - mean) / (std + eps)


def preprocess(
    ecg: np.ndarray,
    fs_in: float,
    fs_out: float | None = None,
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    normalize: bool = True,
) -> tuple[np.ndarray, float]:
    """Standard 5G preprocessing pipeline: bandpass -> optional resample -> optional normalize.

    Returns `(processed_signal, fs_used)`.
    """
    out = bandpass_filter(ecg, fs_in, low_hz=low_hz, high_hz=high_hz)
    fs_used = fs_in
    if fs_out is not None and fs_out != fs_in:
        out = resample_signal(out, fs_in, fs_out)
        fs_used = fs_out
    if normalize:
        out = zscore_normalize(out)
    return out, fs_used
