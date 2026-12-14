"""Classical (no-training) wavelet-based delineator -- the T6 baseline.

Wraps NeuroKit2's discrete-wavelet-transform delineator so its output is a
list of `WaveEvent`s in the same shape as LUDB's expert annotations
(`ecgenius.datasets.ludb`), which is what lets `ecgenius.eval.delineation_metrics`
compare the two directly.

Every later result (the classical-vs-ResUNet comparison required by T6) is
reported *relative to this*, so it intentionally does no fitting on LUDB at all.
"""

from __future__ import annotations

import warnings

import numpy as np

from ecgenius.measure.fiducials import WaveEvent

# NeuroKit2's delineate() output keys, mapped onto our (wave, boundary) pairs.
_FIELD_MAP = {
    ("P", "onset"): "ECG_P_Onsets",
    ("P", "peak"): "ECG_P_Peaks",
    ("P", "offset"): "ECG_P_Offsets",
    ("QRS", "onset"): "ECG_R_Onsets",
    ("QRS", "offset"): "ECG_R_Offsets",
    ("T", "onset"): "ECG_T_Onsets",
    ("T", "peak"): "ECG_T_Peaks",
    ("T", "offset"): "ECG_T_Offsets",
}


def _to_optional_int(value: float) -> int | None:
    return None if value is None or np.isnan(value) else int(round(value))


def delineate_lead(signal_1d: np.ndarray, fs: float, method: str = "dwt") -> list[WaveEvent]:
    """Delineate one lead's P/QRS/T waves with NeuroKit2's wavelet method.

    Returns `WaveEvent`s in chronological order (by peak), same convention as
    `ecgenius.datasets.ludb.load_record`'s ground-truth fiducials.
    """
    import neurokit2 as nk  # imported lazily: optional, baseline-only dependency

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, r_info = nk.ecg_peaks(signal_1d, sampling_rate=fs)
        r_peaks = np.asarray(r_info["ECG_R_Peaks"], dtype=float)
        if len(r_peaks) < 2:
            # NeuroKit2's wave delineator segments by inter-beat statistics and
            # fails internally (NaN epoch duration) with 0-1 beats to work from.
            # A lead this sparse can't support P/T delineation anyway -- fall
            # back to QRS-peak-only rather than crashing the whole run.
            return [WaveEvent(wave="QRS", onset=None, peak=int(p), offset=None) for p in r_peaks]
        try:
            _, waves = nk.ecg_delineate(signal_1d, r_info, sampling_rate=fs, method=method)
        except Exception:
            return [WaveEvent(wave="QRS", onset=None, peak=int(p), offset=None) for p in r_peaks]

    events: list[WaveEvent] = []
    for wave in ("P", "QRS", "T"):
        peak_key = _FIELD_MAP.get((wave, "peak"))
        peaks = r_peaks if wave == "QRS" else np.asarray(waves[peak_key], dtype=float)
        onsets = np.asarray(waves[_FIELD_MAP[(wave, "onset")]], dtype=float)
        offsets = np.asarray(waves[_FIELD_MAP[(wave, "offset")]], dtype=float)

        n = len(peaks)
        for i in range(n):
            peak = _to_optional_int(peaks[i])
            if peak is None:
                continue  # a beat NeuroKit2 could not delineate at all for this wave
            onset = _to_optional_int(onsets[i]) if i < len(onsets) else None
            offset = _to_optional_int(offsets[i]) if i < len(offsets) else None
            events.append(WaveEvent(wave=wave, onset=onset, peak=peak, offset=offset))

    events.sort(key=lambda e: e.peak)
    return events
