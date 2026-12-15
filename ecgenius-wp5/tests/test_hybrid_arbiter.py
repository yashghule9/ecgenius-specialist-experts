import numpy as np

from ecgenius.measure.fiducials import WaveEvent
from ecgenius.measure.hybrid_arbiter import ArbitratedEvent, arbitrate, arbitrate_wave_type, clean_arbitrated_events

FS = 500.0


def _qrs(peak, half=10):
    return WaveEvent(wave="QRS", onset=peak - half, peak=peak, offset=peak + half)


def _p(peak, half=8):
    return WaveEvent(wave="P", onset=peak - half, peak=peak, offset=peak + half)


def _uniform_probs(length=2000, class_id=0, value=0.9):
    """4xL prob array, mostly background, with `value` confidence for
    `class_id` over the whole array (tests override specific spans)."""
    probs = np.zeros((4, length))
    probs[0] = 1.0
    if class_id != 0:
        probs[0] = 1.0 - value
        probs[class_id] = value
    return probs


def test_agreement_uses_classical_boundaries_with_high_confidence():
    classical = [_qrs(1000)]
    resunet = [_qrs(1010)]  # close enough (10 samples = 20ms) to count as agreement

    result = arbitrate_wave_type(classical, resunet, "QRS", FS)
    assert len(result) == 1
    assert result[0].source == "agreement"
    assert result[0].event.peak == 1000  # classical's boundary, not resunet's
    assert result[0].confidence == 0.9


def test_resunet_only_detection_accepted_above_confidence_threshold():
    resunet_event = _p(1000)
    probs = _uniform_probs(class_id=1, value=0.8)

    result = arbitrate_wave_type([], [resunet_event], "P", FS, resunet_probs=probs)
    assert len(result) == 1
    assert result[0].source == "resunet_only"
    assert result[0].confidence >= 0.6


def test_resunet_only_detection_rejected_below_confidence_threshold():
    resunet_event = _p(1000)
    probs = _uniform_probs(class_id=1, value=0.3)  # below default 0.6 threshold

    result = arbitrate_wave_type([], [resunet_event], "P", FS, resunet_probs=probs)
    assert result == []


def test_resunet_only_peak_is_snapped_to_local_extremum_not_blind_argmax():
    # Predicted span [990, 1030] but the true local extremum (largest |signal|)
    # sits at 1000, not at the raw argmax location the mask might have implied.
    resunet_event = WaveEvent(wave="QRS", onset=990, peak=1015, offset=1030)
    probs = _uniform_probs(class_id=2, value=0.9)
    signal = np.zeros(2000)
    signal[990:1031] = np.linspace(0, 0.1, 41)  # gentle ramp...
    signal[1000] = -5.0  # ...with one sharp genuine turning point

    result = arbitrate_wave_type([], [resunet_event], "QRS", FS, resunet_probs=probs, signal=signal)
    assert len(result) == 1
    assert result[0].event.peak == 1000


def test_classical_only_qrs_is_always_kept_regardless_of_signal():
    classical_event = _qrs(1000)
    signal = np.zeros(2000)  # flat signal -- would fail any SNR gate

    result = arbitrate_wave_type([classical_event], [], "QRS", FS, signal=signal)
    assert len(result) == 1
    assert result[0].source == "classical_only_trusted"


def test_classical_only_p_wave_passes_snr_gate_when_amplitude_is_clear():
    classical_event = _p(1000)
    signal = np.zeros(2000)
    signal[900:992] = 0.01  # quiet baseline just before onset (std ~0)
    signal[1000] = 1.0  # clear peak amplitude

    result = arbitrate_wave_type([classical_event], [], "P", FS, signal=signal)
    assert len(result) == 1
    assert result[0].source == "classical_only_gated"


def test_classical_only_p_wave_dropped_when_it_looks_like_noise():
    classical_event = _p(1000)
    rng = np.random.default_rng(0)
    signal = rng.normal(scale=1.0, size=2000)  # noisy baseline, peak is unremarkable

    result = arbitrate_wave_type([classical_event], [], "P", FS, signal=signal)
    assert result == []


def test_arbitrate_combines_all_three_wave_types_sorted_by_peak():
    classical = [_qrs(1000), _p(920)]
    resunet = [_qrs(1005)]  # agrees with the QRS; no P from resunet

    result = arbitrate(classical, resunet, FS)
    peaks = [ae.event.peak for ae in result]
    assert peaks == sorted(peaks)
    sources = {ae.event.wave: ae.source for ae in result}
    assert sources["QRS"] == "agreement"
    assert sources["P"] == "classical_only_gated"  # no signal given -> passes=True default


def test_clean_arbitrated_events_removes_cross_source_near_duplicate_qrs():
    # An "agreement" QRS and a separate "classical-only" QRS 30 samples (60 ms)
    # apart -- neither individual method's own cleanup would have caught this,
    # since they came from different sources, but it's still one physical beat.
    duplicate = [
        ArbitratedEvent(WaveEvent("QRS", 990, 1000, 1030), confidence=0.9, source="agreement"),
        ArbitratedEvent(WaveEvent("QRS", 1020, 1030, 1050), confidence=0.85, source="classical_only_trusted"),
        ArbitratedEvent(WaveEvent("QRS", 1600, 1610, 1630), confidence=0.9, source="agreement"),
    ]
    signal = np.zeros(2000)
    signal[1000] = 2.0
    signal[1030] = 0.5  # the agreement one should win on amplitude

    cleaned = clean_arbitrated_events(duplicate, fs=FS, signal=signal)
    qrs_peaks = sorted(ae.event.peak for ae in cleaned)
    assert qrs_peaks == [1000, 1610]
    kept = next(ae for ae in cleaned if ae.event.peak == 1000)
    assert kept.source == "agreement" and kept.confidence == 0.9
