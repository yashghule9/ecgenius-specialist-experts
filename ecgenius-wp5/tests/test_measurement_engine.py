import numpy as np
import pytest

from ecgenius.measure.fiducials import ArbitratedEvent, WaveEvent
from ecgenius.measure.measurement_engine import (
    BeatMeasurement,
    compute_beat_measurements,
    summarize_record,
)

FS = 500.0


def _ae(wave, onset, peak, offset, confidence):
    return ArbitratedEvent(WaveEvent(wave, onset, peak, offset), confidence=confidence, source="test")


def _shift(events_by_lead: dict, samples: int) -> dict:
    shifted = {}
    for lead, events in events_by_lead.items():
        shifted[lead] = [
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
    return shifted


@pytest.fixture
def two_beat_scenario():
    """Two beats, 500 samples (1000 ms, HR 60) apart, leads ii/i/avf, crafted so
    the "winning" (earliest onset / latest offset) fiducial for each measurement
    comes from a *different* lead each time -- the thing worth actually testing."""
    beat1 = {
        "ii": [
            _ae("QRS", 990, 1000, 1030, 0.8),
            _ae("P", 800, 830, 860, 0.5),
            _ae("T", 1100, 1150, 1200, 0.8),
        ],
        "i": [
            _ae("QRS", 985, 1002, 1025, 0.7),  # earliest QRS onset
            _ae("P", 790, 820, 855, 0.9),  # earliest P onset
        ],
        "avf": [
            _ae("QRS", 995, 998, 1035, 0.6),  # latest QRS offset
            _ae("T", 1120, 1160, 1230, 0.4),  # latest T offset
        ],
    }
    beat2 = _shift(beat1, 500)
    events_by_lead = {lead: beat1[lead] + beat2[lead] for lead in beat1}

    length = 2000
    signal_by_lead = {lead: np.zeros(length, dtype=np.float32) for lead in ("ii", "i", "avf")}
    for shift in (0, 500):
        # Axis amplitude is a mean over the whole onset:offset span and the
        # floor is now a *ratio* against that span's own peak-to-peak (see
        # MIN_AXIS_VECTOR_FRACTION) -- a single isolated spike in an otherwise-
        # flat span makes that ratio tiny by construction (mean = spike/span),
        # so this fills the first half of each lead's own QRS span instead of
        # one sample, keeping the mean/peak-to-peak ratio realistic while
        # preserving the 2:1 amplitude ratio (so the same expected angle).
        signal_by_lead["i"][985 + shift : 1005 + shift] = 4000.0  # lead i's own span: 985:1025
        signal_by_lead["avf"][995 + shift : 1015 + shift] = -2000.0  # avf's own span: 995:1035
        signal_by_lead["ii"][1060 + shift] = 0.15  # QRS offset (1030) + 60ms (30 samples)
        signal_by_lead["i"][1055 + shift] = 0.05
        signal_by_lead["avf"][1065 + shift] = -0.2

    return events_by_lead, signal_by_lead


def test_qrs_fuses_earliest_onset_and_latest_offset_across_leads(two_beat_scenario):
    events_by_lead, signal_by_lead = two_beat_scenario
    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS)

    assert beats[0].qrs_ms == pytest.approx((1035 - 985) / FS * 1000.0)
    assert beats[0].qrs_confidence == pytest.approx(min(0.7, 0.6))  # lead i onset, lead avf offset


def test_pr_uses_earliest_p_onset_across_leads(two_beat_scenario):
    events_by_lead, signal_by_lead = two_beat_scenario
    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS)

    assert beats[0].pr_ms == pytest.approx((985 - 790) / FS * 1000.0)
    assert beats[0].pr_confidence == pytest.approx(min(0.7, 0.9))  # global QRS onset conf, lead i's P conf


def test_qt_uses_latest_t_offset_across_leads(two_beat_scenario):
    events_by_lead, signal_by_lead = two_beat_scenario
    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS)

    assert beats[0].qt_ms == pytest.approx((1230 - 985) / FS * 1000.0)
    assert beats[0].qt_confidence == pytest.approx(min(0.7, 0.4))  # global QRS onset conf, lead avf's T conf


def test_first_beat_has_no_rr_or_qtc_second_beat_does(two_beat_scenario):
    events_by_lead, signal_by_lead = two_beat_scenario
    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS)

    assert beats[0].rr_ms is None
    assert beats[0].qtc_bazett_ms is None
    assert beats[0].qtc_fridericia_ms is None

    assert beats[1].rr_ms == pytest.approx(1000.0)  # 500 samples at 500 Hz = 1000 ms, HR 60
    # at RR = 1000 ms both correction formulas are identities (see test_qtc_formulas.py)
    assert beats[1].qtc_bazett_ms == pytest.approx(beats[1].qt_ms)
    assert beats[1].qtc_fridericia_ms == pytest.approx(beats[1].qt_ms)


def test_axis_from_lead_i_and_avf_amplitudes(two_beat_scenario):
    events_by_lead, signal_by_lead = two_beat_scenario
    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS)

    expected_deg = __import__("math").degrees(__import__("math").atan2(-1.0, 2.0))
    assert beats[0].axis_deg == pytest.approx(expected_deg)
    assert beats[0].axis_confidence == pytest.approx(min(0.7, 0.6))  # lead i, lead avf QRS confidences


def test_axis_is_none_when_both_leads_near_isoelectric(two_beat_scenario):
    # Reproduces a real bug found on LUDB record 35 (atrial flutter, no true
    # isoelectric baseline): near-zero *net* deflection in both axis leads
    # (signal moves, but up and down within the span rather than settling on
    # one side) makes atan2 swing wildly with noise instead of reporting a
    # physiological angle. The floor is a ratio now, so this has to zero out
    # the net amplitude while keeping real peak-to-peak movement in the span
    # -- a flat/tiny signal wouldn't exercise the ratio check at all (it would
    # just hit the separate "scale == 0" guard).
    events_by_lead, signal_by_lead = two_beat_scenario
    signal_by_lead["i"][985:1005] = 100.0
    signal_by_lead["i"][1005:1025] = -100.0  # mean over the span = 0
    signal_by_lead["avf"][995:1015] = -100.0
    signal_by_lead["avf"][1015:1035] = 100.0  # mean over the span = 0

    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS)
    assert beats[0].axis_deg is None
    assert beats[0].axis_confidence is None


def test_st_deviation_reported_per_lead(two_beat_scenario):
    events_by_lead, signal_by_lead = two_beat_scenario
    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS)

    st = beats[0].st_deviation_mv
    assert st["ii"] == pytest.approx(0.15)
    assert st["i"] == pytest.approx(0.05)
    assert st["avf"] == pytest.approx(-0.2)


def test_missing_wave_gives_none_not_a_guess():
    events_by_lead = {
        "ii": [_ae("QRS", 990, 1000, 1030, 0.8)],  # no P, no T anywhere
    }
    signal_by_lead = {"ii": np.zeros(2000, dtype=np.float32)}

    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS)
    assert len(beats) == 1
    assert beats[0].pr_ms is None
    assert beats[0].qt_ms is None
    assert beats[0].qtc_bazett_ms is None
    assert beats[0].axis_deg is None  # lead I / aVF not even present


def test_qrs_onset_rejects_a_single_outlier_lead_found_in_real_data():
    # Reproduces an actual bug found validating against LUDB: 11 leads cluster
    # around onset~985-995, one lead (here "v1") sits 80ms early at 945 -- that
    # lead should be excluded from the global onset, not allowed to set it.
    events_by_lead = {
        "ii": [_ae("QRS", 990, 1000, 1030, 0.9)],
        "i": [_ae("QRS", 985, 1002, 1025, 0.9)],
        "avf": [_ae("QRS", 995, 998, 1035, 0.9)],
        "v1": [_ae("QRS", 945, 1000, 1030, 0.9)],  # 80 ms early outlier
    }
    signal_by_lead = {lead: np.zeros(2000, dtype=np.float32) for lead in events_by_lead}

    beats = compute_beat_measurements(events_by_lead, signal_by_lead, FS, trim_ms=40.0)
    # without trimming this would be (945, 1035) = 180 ms; the consensus is ~985-1035
    assert beats[0].qrs_ms == pytest.approx((1035 - 985) / FS * 1000.0)


def test_summarize_record_takes_median_across_beats():
    measurements = [
        BeatMeasurement(beat_index=0, pr_ms=150.0, qrs_ms=90.0),
        BeatMeasurement(beat_index=1, pr_ms=160.0, qrs_ms=95.0),
        BeatMeasurement(beat_index=2, pr_ms=500.0, qrs_ms=200.0),  # an outlier beat
    ]
    summary = summarize_record(measurements)
    assert summary["n_beats"] == 3
    assert summary["pr_ms"] == pytest.approx(160.0)  # median, not pulled by the outlier
    assert summary["qrs_ms"] == pytest.approx(95.0)


def test_summarize_record_axis_invalid_when_most_beats_fail_the_floor():
    # Reproduces LUDB record 35: only a minority of beats clear
    # MIN_AXIS_VECTOR_FRACTION, so the lone survivor here should not be
    # reported as "the" record axis.
    measurements = [
        BeatMeasurement(beat_index=0, axis_deg=42.0),
        BeatMeasurement(beat_index=1, axis_deg=None),
        BeatMeasurement(beat_index=2, axis_deg=None),
    ]
    summary = summarize_record(measurements)
    assert summary["axis_deg"] is None
