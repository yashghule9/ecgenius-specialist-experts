"""Wiring smoke test for the public `measure.pipeline` entry point -- not a
real accuracy check (that's `scripts/validate_measurements_*.py`), just that
delineate_record/measure_record run end to end, including the resample path
other experts will hit whenever their signal isn't already 500 Hz."""

import numpy as np

from ecgenius.measure.measurement_engine import BeatMeasurement
from ecgenius.measure.pipeline import TRAINED_FS, delineate_record, measure_record
from ecgenius.measure.resunet import ResUNet1D


def _tiny_model():
    return ResUNet1D(n_leads=1, base_channels=4, n_stages=2).eval()


def _synthetic_signal(n_samples=2000, n_leads=2, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_samples, n_leads)).astype(np.float32)


def test_delineate_record_resamples_and_returns_events_per_lead():
    signal = _synthetic_signal(n_leads=2)
    events_by_lead, physical_signal_by_lead = delineate_record(
        signal, fs=250.0, lead_names=["a", "b"], model=_tiny_model()
    )

    assert set(events_by_lead) == {"a", "b"}
    assert set(physical_signal_by_lead) == {"a", "b"}
    for lead in ("a", "b"):
        assert isinstance(events_by_lead[lead], list)
        # resampled 250 Hz -> 500 Hz, so the physical signal is ~2x as long
        assert physical_signal_by_lead[lead].shape[0] == round(signal.shape[0] * TRAINED_FS / 250.0)


def test_measure_record_returns_summary_and_beats():
    signal = _synthetic_signal(n_leads=2)
    summary, beats = measure_record(signal, fs=TRAINED_FS, lead_names=["i", "ii"], model=_tiny_model())

    assert "pr_ms" in summary and "qrs_ms" in summary and "n_beats" in summary
    assert isinstance(beats, list)
    assert all(isinstance(b, BeatMeasurement) for b in beats)


def test_measure_record_defaults_reference_lead_to_ii_when_present():
    signal = _synthetic_signal(n_leads=3)
    # shouldn't raise even if "ii" has zero detected beats on this noise signal
    summary, _ = measure_record(signal, fs=TRAINED_FS, lead_names=["i", "ii", "v1"], model=_tiny_model())
    assert summary["n_beats"] >= 0
