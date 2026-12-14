import numpy as np

from ecgenius.measure.fiducials import WaveEvent
from ecgenius.measure.physiological_postprocess import enforce_physiological_constraints

FS = 500.0


def _qrs(peak, half=10):
    return WaveEvent(wave="QRS", onset=peak - half, peak=peak, offset=peak + half)


def _p(peak, half=8):
    return WaveEvent(wave="P", onset=peak - half, peak=peak, offset=peak + half)


def _t(peak, half=15):
    return WaveEvent(wave="T", onset=peak - half, peak=peak, offset=peak + half)


def test_refractory_filter_drops_qrs_too_close_to_the_previous_one():
    # 200 ms refractory at 500 Hz = 100 samples; these two are 30 samples apart
    events = [_qrs(1000), _qrs(1030), _qrs(1600)]
    cleaned = enforce_physiological_constraints(events, fs=FS)
    qrs_peaks = sorted(e.peak for e in cleaned if e.wave == "QRS")
    assert qrs_peaks == [1000, 1600]


def test_refractory_filter_keeps_larger_amplitude_qrs_when_signal_given():
    events = [_qrs(1000), _qrs(1030)]
    signal = np.zeros(2000)
    signal[1000] = 0.5
    signal[1030] = 2.0  # should win
    cleaned = enforce_physiological_constraints(events, fs=FS, signal=signal)
    qrs_peaks = [e.peak for e in cleaned if e.wave == "QRS"]
    assert qrs_peaks == [1030]


def test_p_matching_keeps_nearest_valid_p_and_drops_the_rest():
    # Explicit (narrow) pr_range_ms here so this test exercises the matching
    # *logic* independently of whatever the current default window is.
    qrs = _qrs(2000)
    far_p = _p(1820)   # onset 1812, gap to qrs onset(1990) = 178 samples = 356 ms -> out of range
    near_p = _p(1920)  # onset 1912, gap = 78 samples = 156 ms -> in range, closer
    extra_p = _p(1850)  # onset 1842, gap = 148 samples = 296 ms -> in range but farther than near_p
    events = [qrs, far_p, near_p, extra_p]

    cleaned = enforce_physiological_constraints(events, fs=FS, pr_range_ms=(80.0, 300.0))
    p_peaks = [e.peak for e in cleaned if e.wave == "P"]
    assert p_peaks == [1920]


def test_t_matching_keeps_nearest_valid_t_and_drops_out_of_range_ones():
    # Explicit (narrow) qt_range_ms; single QRS so the RR-cap never engages.
    qrs = _qrs(1000)  # onset 990
    valid_t = _t(1200)   # offset 1215, gap = 225 samples = 450ms -> in range
    too_late_t = _t(1500)  # offset 1515, gap = 525 samples = 1050ms -> out of range
    events = [qrs, valid_t, too_late_t]

    cleaned = enforce_physiological_constraints(events, fs=FS, qt_range_ms=(200.0, 600.0))
    t_peaks = [e.peak for e in cleaned if e.wave == "T"]
    assert t_peaks == [1200]


def test_well_formed_single_beat_passes_through_unchanged():
    qrs = _qrs(1000)
    p = _p(920)    # onset 912, gap to qrs onset 990 = 78 samples = 156 ms -> in range
    t = _t(1200)   # offset 1215, gap to qrs onset 990 = 225 samples = 450 ms -> in range
    events = [qrs, p, t]

    cleaned = enforce_physiological_constraints(
        events, fs=FS, pr_range_ms=(80.0, 300.0), qt_range_ms=(200.0, 600.0)
    )
    waves = {e.wave: e.peak for e in cleaned}
    assert waves == {"QRS": 1000, "P": 920, "T": 1200}


def test_default_pr_range_keeps_a_first_degree_av_block_pr_interval():
    # PR = 350 ms (first-degree AV block) -- old 80-300ms default would have
    # dropped this as "implausible"; it's a real, important abnormality, not noise.
    qrs = _qrs(2000)  # onset 1990
    p = _p(1823)      # onset 1815, gap = 175 samples = 350 ms
    cleaned = enforce_physiological_constraints([qrs, p], fs=FS)
    assert [e.peak for e in cleaned if e.wave == "P"] == [1823]


def test_default_qt_range_keeps_a_long_qt_interval_on_a_single_beat():
    # QT = 650 ms (long QT) -- old 200-600ms default would have dropped this.
    # Single beat (no next QRS), so the RR cap doesn't apply here either.
    qrs = _qrs(1000)  # onset 990
    t = _t(1300)      # offset 1315, gap = 325 samples = 650 ms
    cleaned = enforce_physiological_constraints([qrs, t], fs=FS)
    assert [e.peak for e in cleaned if e.wave == "T"] == [1300]


def test_qt_rr_cap_drops_a_t_wave_that_would_genuinely_overlap_the_next_qrs():
    # qrs2's onset is at 1290; a T "belonging" to qrs1 (onset 990) is only
    # physiologically possible if it ends before that, regardless of the
    # fixed qt_range_ms ceiling.
    qrs1 = _qrs(1000)  # onset 990
    qrs2 = _qrs(1300)  # onset 1290
    t_valid = _t(1225)       # offset 1240, gap to qrs1 = 250 samples = 500 ms -> ends before 1290
    t_overlapping = _t(1295)  # offset 1310, gap to qrs1 = 320 samples -> ends AFTER qrs2's onset

    cleaned = enforce_physiological_constraints([qrs1, qrs2, t_valid, t_overlapping], fs=FS)
    t_peaks = [e.peak for e in cleaned if e.wave == "T"]
    assert t_peaks == [1225]


def test_qt_rr_cap_does_not_apply_to_the_last_beat():
    # No next QRS -> only the fixed qt_range_ms ceiling applies, not the RR cap.
    qrs = _qrs(2000)  # onset 1990
    t = _t(2325)      # offset 2340, gap = 350 samples = 700 ms -> within fixed 180-750ms range
    cleaned = enforce_physiological_constraints([qrs, t], fs=FS)
    assert [e.peak for e in cleaned if e.wave == "T"] == [2325]
