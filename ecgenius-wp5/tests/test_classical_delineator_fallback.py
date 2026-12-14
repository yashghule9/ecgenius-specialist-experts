"""No-LUDB-needed tests for classical_delineator's crash-resistance.

Found via a real crash: NeuroKit2's ecg_delineate raises (NaN epoch
duration) when a lead has too few detectable beats to compute inter-beat
statistics from. delineate_lead must degrade to QRS-only instead of taking
down a whole multi-record benchmark run.
"""

import numpy as np

from ecgenius.measure.classical_delineator import delineate_lead


def test_flat_signal_with_no_detectable_beats_returns_empty_list():
    signal = np.zeros(2000, dtype=np.float32)
    events = delineate_lead(signal, fs=500.0)
    assert events == []


def test_ecg_delineate_failure_falls_back_to_qrs_only_peaks(monkeypatch):
    import neurokit2 as nk

    rng = np.random.default_rng(0)
    signal = rng.normal(scale=0.01, size=2000).astype(np.float32)
    for peak in (300, 700, 1100, 1500):
        signal[peak] = 2.0  # give ecg_peaks something real to find

    def _raise(*args, **kwargs):
        raise ValueError("cannot convert float NaN to integer")

    monkeypatch.setattr(nk, "ecg_delineate", _raise)

    events = delineate_lead(signal, fs=500.0)
    assert len(events) > 0
    assert all(e.wave == "QRS" and e.onset is None and e.offset is None for e in events)
