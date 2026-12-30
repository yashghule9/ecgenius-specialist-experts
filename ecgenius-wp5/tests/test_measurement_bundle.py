import numpy as np
import pytest

from ecgenius.measure.fiducials import ArbitratedEvent, WaveEvent
from ecgenius.measure.measurement_bundle import (
    MEASUREMENT_BUNDLE_NAMES,
    SCALAR_NAMES,
    checkpoint_version,
    to_measurement_bundle,
)
from ecgenius.measure.measurement_engine import compute_beat_measurements, summarize_record

FS = 500.0


def _ae(wave, onset, peak, offset, confidence=1.0):
    return ArbitratedEvent(WaveEvent(wave, onset, peak, offset), confidence=confidence, source="test")


def _shift(events_by_lead: dict, samples: int) -> dict:
    return {
        lead: [
            ArbitratedEvent(
                WaveEvent(
                    ae.event.wave,
                    None if ae.event.onset is None else ae.event.onset + samples,
                    ae.event.peak + samples,
                    None if ae.event.offset is None else ae.event.offset + samples,
                ),
                confidence=ae.confidence,
                source=ae.source,
            )
            for ae in events
        ]
        for lead, events in events_by_lead.items()
    }


def _name_index(name: str) -> int:
    return MEASUREMENT_BUNDLE_NAMES.index(name)


def _normal_record_scenario():
    """Two beats, leads i/ii/avf/v2, with enough P/QRS/T across leads that
    every scalar measurement and at least one ST lead should come out valid."""
    beat1 = {
        "ii": [_ae("P", 800, 830, 860), _ae("QRS", 990, 1000, 1030), _ae("T", 1100, 1150, 1200)],
        "i": [_ae("P", 790, 820, 855), _ae("QRS", 985, 1002, 1025)],
        "avf": [_ae("QRS", 995, 998, 1035), _ae("T", 1120, 1160, 1230)],
        "v2": [_ae("QRS", 990, 1000, 1030)],
    }
    beat2 = _shift(beat1, 500)
    events_by_lead = {lead: beat1[lead] + beat2[lead] for lead in beat1}

    length = 2000
    signal_by_lead = {lead: np.zeros(length, dtype=np.float32) for lead in events_by_lead}
    for shift in (0, 500):
        # Axis amplitude is a mean over each lead's own onset:offset span, and
        # the floor is a ratio against that span's own peak-to-peak (see
        # MIN_AXIS_VECTOR_FRACTION) -- a single isolated spike makes that
        # ratio tiny by construction, so this fills the first half of each
        # lead's own span instead (lead i's span is 985:1025, avf's is
        # 995:1035), preserving the 2:1 amplitude ratio.
        signal_by_lead["i"][985 + shift : 1005 + shift] = 4000.0
        signal_by_lead["avf"][995 + shift : 1015 + shift] = -2000.0
        signal_by_lead["v2"][1060 + shift] = 0.3  # ST sample: QRS offset (1030) + 60ms (30 samples)

    return events_by_lead, signal_by_lead


def test_normal_record_bundle_matches_measure_record_values():
    events_by_lead, signal_by_lead = _normal_record_scenario()
    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS)
    summary = summarize_record(beats)

    bundle, extras = to_measurement_bundle(summary, beats, source="predicted:test")

    assert bundle.names == MEASUREMENT_BUNDLE_NAMES
    assert len(bundle.names) == len(bundle.values) == len(bundle.valid) == len(bundle.confidence) == 18

    for name in SCALAR_NAMES:
        i = _name_index(name)
        assert bundle.valid[i], f"{name} should be valid in this scenario"
        assert bundle.values[i] == pytest.approx(summary[name])

    i_v2 = _name_index("st_v2_mv")
    assert bundle.valid[i_v2]
    assert bundle.values[i_v2] == pytest.approx(0.3)

    # a lead that was never delineated at all stays invalid, not zero
    i_v5 = _name_index("st_v5_mv")
    assert not bundle.valid[i_v5]
    assert np.isnan(bundle.values[i_v5])

    assert extras["n_beats"] == 2
    assert extras["rr_ms_sequence"] == [b.rr_ms for b in beats]
    assert extras["r_peak_samples"] is None
    assert extras["median_beat_waveform"] is None


def test_two_lead_record_axis_and_all_st_are_invalid_not_zero():
    # QTDB-style: no "i"/"avf" among the lead names, and non-standard names.
    events_by_lead = {
        "MLII": [_ae("QRS", 990, 1000, 1030)],
        "V5": [_ae("QRS", 992, 1001, 1032)],
    }
    signal_by_lead = {lead: np.zeros(2000, dtype=np.float32) for lead in events_by_lead}

    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS, reference_lead="MLII")
    summary = summarize_record(beats)
    bundle, _ = to_measurement_bundle(summary, beats, source="predicted:test")

    i_axis = _name_index("axis_deg")
    assert not bundle.valid[i_axis]
    assert np.isnan(bundle.values[i_axis])
    assert np.isnan(bundle.confidence[i_axis])
    assert not bundle.valid[len(SCALAR_NAMES):].any()  # non-standard lead names never match the 12 ST slots


def test_no_p_waves_pr_is_invalid_qrs_stays_valid():
    events_by_lead = {"ii": [_ae("QRS", 990, 1000, 1030), _ae("T", 1100, 1150, 1200)]}
    signal_by_lead = {"ii": np.zeros(2000, dtype=np.float32)}

    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS)
    summary = summarize_record(beats)
    bundle, _ = to_measurement_bundle(summary, beats, source="predicted:test")

    assert not bundle.valid[_name_index("pr_ms")]
    assert np.isnan(bundle.values[_name_index("pr_ms")])
    assert bundle.valid[_name_index("qrs_ms")]


def test_failed_delineation_gives_all_invalid_same_length():
    beats = compute_beat_measurements({"ii": []}, {"ii": np.zeros(100, dtype=np.float32)}, FS)
    summary = summarize_record(beats)
    assert summary["n_beats"] == 0

    bundle, extras = to_measurement_bundle(summary, beats, source="predicted:test")

    assert len(bundle.names) == 18
    assert not bundle.valid.any()
    assert np.isnan(bundle.values).all()
    assert np.isnan(bundle.confidence).all()
    assert extras["n_beats"] == 0


def test_checkpoint_version_is_stable_and_prefixed(tmp_path):
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"not a real checkpoint, just bytes to hash")

    version = checkpoint_version(ckpt)
    assert version.startswith("resunet:")
    assert version == checkpoint_version(ckpt)
