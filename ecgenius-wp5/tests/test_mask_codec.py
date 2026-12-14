import numpy as np

from ecgenius.measure.fiducials import WaveEvent
from ecgenius.measure.mask_codec import events_to_mask, mask_to_events

FS = 500


def test_events_to_mask_fills_onset_offset_spans():
    events = [
        WaveEvent(wave="P", onset=10, peak=15, offset=20),
        WaveEvent(wave="QRS", onset=40, peak=45, offset=50),
        WaveEvent(wave="T", onset=70, peak=80, offset=90),
    ]
    mask = events_to_mask(events, length=100)

    assert set(mask[10:21]) == {1}
    assert set(mask[40:51]) == {2}
    assert set(mask[70:91]) == {3}
    assert mask[0] == 0 and mask[99] == 0
    assert mask[21] == 0 and mask[39] == 0  # gaps between waves are background


def test_events_to_mask_falls_back_to_peak_window_when_onset_offset_missing():
    events = [WaveEvent(wave="QRS", onset=None, peak=50, offset=None)]
    mask = events_to_mask(events, length=100, fallback_half_width=5)

    assert mask[50] == 2
    assert mask[45] == 2 and mask[55] == 2
    assert mask[39] == 0 and mask[61] == 0


def test_mask_to_events_recovers_onset_peak_offset_from_a_clean_mask():
    rng = np.random.default_rng(0)
    signal = rng.normal(scale=0.01, size=100)
    mask = np.zeros(100, dtype=np.int64)
    mask[10:21] = 1  # P
    mask[40:51] = 2  # QRS
    signal[45] = 3.0  # make the QRS peak unambiguous

    events = mask_to_events(mask, signal)

    assert len(events) == 2
    p_event, qrs_event = events  # sorted by peak, P (peak~10-20) before QRS (peak=45)
    assert p_event.wave == "P" and p_event.onset == 10 and p_event.offset == 20
    assert qrs_event.wave == "QRS" and qrs_event.onset == 40 and qrs_event.offset == 50
    assert qrs_event.peak == 45


def test_events_to_mask_then_mask_to_events_is_a_stable_roundtrip():
    rng = np.random.default_rng(1)
    signal = rng.normal(scale=0.01, size=200)
    original = [
        WaveEvent(wave="P", onset=10, peak=15, offset=20),
        WaveEvent(wave="QRS", onset=40, peak=45, offset=52),
        WaveEvent(wave="T", onset=80, peak=90, offset=100),
    ]
    for e in original:
        signal[e.peak] = 5.0  # dominate argmax so decoded peak == encoded peak

    mask = events_to_mask(original, length=200)
    decoded = mask_to_events(mask, signal)

    assert len(decoded) == len(original)
    for orig, dec in zip(original, decoded):
        assert dec.wave == orig.wave
        assert dec.onset == orig.onset
        assert dec.offset == orig.offset
        assert dec.peak == orig.peak
