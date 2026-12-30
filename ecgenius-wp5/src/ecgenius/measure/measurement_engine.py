"""Clinical measurement engine: fuse per-lead arbitrated fiducials into PR,
QRS duration, QT, QTc (Bazett + Fridericia), axis, and ST deviation, each
carrying a confidence propagated from the fiducials it was built from.

This is the final stage of the 5G pipeline (see docs/05_5G_explainer.pdf):
raw signal -> classical/ResUNet delineation -> hybrid arbiter -> HERE.

Standard clinical convention is followed for the scalar intervals: the
EARLIEST onset and LATEST offset of a wave across every simultaneously
recorded lead, not just one lead's view of it, since the same cardiac event
starts and ends at a slightly different sample on each lead (different
electrical projection of the same depolarization front). A measurement is
only reported when the fiducials behind it were actually found; nothing here
guesses a value for a wave that was never detected.

A real-data validation run exposed why a *naive* min/max over all 12 leads
doesn't actually work yet: with current per-lead delineation quality, it only
takes one lead with a bad boundary estimate to blow up a measurement that's
supposed to be fused across twelve (confirmed directly -- one record's QRS
onset came from a lead sitting 60-80ms away from every other lead's
consensus, more than half the record's QRS duration on its own). The
earliest/latest rule is applied only among leads that agree with the group's
median within `trim_ms`; a lead whose fiducial is a clear outlier relative to
the rest is excluded from that beat's fusion rather than allowed to set it.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

import numpy as np

from ecgenius.measure.fiducials import ArbitratedEvent, WaveEvent
from ecgenius.measure.qtc_formulas import qtc_bazett, qtc_fridericia

AXIS_LEADS = ("i", "avf")

# Below this, both leads' net QRS deflection is close enough to isoelectric
# that atan2 is dividing noise by noise -- the angle swings wildly beat to
# beat for no physiological reason (seen concretely on LUDB record 35, an
# atrial-flutter case with no true isoelectric baseline).
#
# Scale-free, not an absolute mV/count threshold: LUDB's signal is raw,
# uncalibrated digitized counts (see ludb.py's LudbRecord.signal docstring --
# 2026-12-30: LUDB's per-lead wfdb gain field was found to equal that lead's
# own peak-to-peak digital range, not a true calibration constant) while
# PTB-XL's is genuine physical mV -- one absolute constant can't threshold
# both. Instead this is a *ratio*: the axis vector's magnitude divided by the
# larger of lead I's and aVF's own QRS peak-to-peak amplitude in that beat
# (computed inline below, via `_peak_to_peak`), so multiplying the whole
# signal by any constant (a unit change, a scale bug) leaves the ratio, and
# therefore the computed axis, unchanged -- confirmed directly on LUDB with a
# 1000x signal multiplication (matches to float32 precision). Re-derived
# 2026-12-30 on LUDB train+val only (not test) as the ~2nd percentile of
# per-record median ratio, matching the methodology of the old absolute
# constant it replaces (which was 0.08 mV, then briefly 59.3 raw counts after
# the scaling-bug fix -- neither comparable to this ratio).
MIN_AXIS_VECTOR_FRACTION = 0.067

# If most of a record's beats fail the magnitude floor above, the few that
# pass are not a representative sample -- averaging them reports a confident-
# looking number off a handful of survivors. Record 35 (atrial flutter) is
# the concrete case: only 2/21 predicted beats (2/20 reference) clear the
# floor, yet summarize_record() used to average just those 2 and report a
# precise-looking axis anyway. "Most fail" is read literally as a majority
# (>50% fail, i.e. <50% pass). Re-checked 2026-12-30 against the scale-free
# ratio floor above: 150/170 LUDB train+val records land exactly at 1.0, the
# rest spread continuously from 0.0 to 0.94 -- not a clean bimodal gap, but
# the cutoff choice barely matters in this range: 0.3, 0.5 and 0.7 all land
# on 166-167/170, moving at most 1 record between them. 0.5 is kept.
MIN_AXIS_VALID_BEAT_FRACTION = 0.5

DEFAULT_PR_RANGE_MS = (50.0, 500.0)
DEFAULT_QT_RANGE_MS = (180.0, 750.0)


@dataclass(frozen=True)
class BeatMeasurement:
    beat_index: int
    rr_ms: float | None = None
    pr_ms: float | None = None
    pr_confidence: float | None = None
    qrs_ms: float | None = None
    qrs_confidence: float | None = None
    qt_ms: float | None = None
    qt_confidence: float | None = None
    qtc_bazett_ms: float | None = None
    qtc_fridericia_ms: float | None = None
    axis_deg: float | None = None
    axis_confidence: float | None = None
    st_deviation_mv: dict[str, float] = field(default_factory=dict)


def _of_wave(events: list[ArbitratedEvent], wave: str) -> list[ArbitratedEvent]:
    return [ae for ae in events if ae.event.wave == wave]


def _nearest_qrs_per_lead(
    events_by_lead: dict[str, list[ArbitratedEvent]], ref_peak: int, fs: float, tolerance_ms: float
) -> dict[str, ArbitratedEvent]:
    """The nearest QRS to `ref_peak`, per lead, if within tolerance -- these are
    taken as "the same beat" seen on each lead."""
    tolerance_samples = tolerance_ms / 1000.0 * fs
    found = {}
    for lead, events in events_by_lead.items():
        candidates = _of_wave(events, "QRS")
        if not candidates:
            continue
        best = min(candidates, key=lambda ae: abs(ae.event.peak - ref_peak))
        if abs(best.event.peak - ref_peak) <= tolerance_samples:
            found[lead] = best
    return found


def _nearest_preceding(
    events: list[ArbitratedEvent], wave: str, qrs_onset: int, fs: float, gap_range_ms: tuple[float, float]
) -> ArbitratedEvent | None:
    """Nearest `wave` event ending before `qrs_onset`, within `gap_range_ms` of it (for P)."""
    lo, hi = gap_range_ms[0] / 1000.0 * fs, gap_range_ms[1] / 1000.0 * fs
    best, best_gap = None, None
    for ae in _of_wave(events, wave):
        if ae.event.onset is None:
            continue
        gap = qrs_onset - ae.event.onset
        if lo <= gap <= hi and (best_gap is None or gap < best_gap):
            best, best_gap = ae, gap
    return best


def _nearest_following(
    events: list[ArbitratedEvent], wave: str, qrs_onset: int, fs: float, gap_range_ms: tuple[float, float]
) -> ArbitratedEvent | None:
    """Nearest `wave` event ending after `qrs_onset`, within `gap_range_ms` of it (for T)."""
    lo, hi = gap_range_ms[0] / 1000.0 * fs, gap_range_ms[1] / 1000.0 * fs
    best, best_gap = None, None
    for ae in _of_wave(events, wave):
        if ae.event.offset is None:
            continue
        gap = ae.event.offset - qrs_onset
        if lo <= gap <= hi and (best_gap is None or gap < best_gap):
            best, best_gap = ae, gap
    return best


def _robust_extremum(
    values_with_confidence: list[tuple[int, float]], pick: str, fs: float, trim_ms: float
) -> tuple[int, float] | None:
    """The min or max value, but only among entries within `trim_ms` of the
    group's median -- a value far outside the group consensus is treated as
    that lead's own detection error, not as the "true" earliest/latest point.
    Falls back to the untrimmed set if trimming would remove everything
    (e.g. only one or two leads contributed at all).
    """
    if not values_with_confidence:
        return None
    values = [v for v, _ in values_with_confidence]
    center = statistics.median(values)
    trim_samples = trim_ms / 1000.0 * fs
    trimmed = [(v, c) for v, c in values_with_confidence if abs(v - center) <= trim_samples]
    pool = trimmed if trimmed else values_with_confidence
    return (min if pick == "min" else max)(pool, key=lambda vc: vc[0])


def _baseline(signal: np.ndarray, onset: int, fs: float, window_ms: float = 80.0) -> float:
    """Mean signal level just before `onset`, as the isoelectric reference point."""
    window = max(3, int(window_ms / 1000.0 * fs))
    segment = signal[max(0, onset - window) : onset]
    return float(np.mean(segment)) if len(segment) else 0.0


def _peak_to_peak(signal: np.ndarray, onset: int | None, offset: int | None) -> float:
    """Peak-to-peak amplitude over a wave's span, as a local, unitless scale
    reference for the axis magnitude floor (see MIN_AXIS_VECTOR_FRACTION)."""
    if onset is None or offset is None:
        return 0.0
    span = signal[onset:offset]
    return float(np.ptp(span)) if len(span) else 0.0


def compute_beat_measurements(
    events_by_lead: dict[str, list[ArbitratedEvent]],
    signal_by_lead: dict[str, np.ndarray],
    fs: float,
    reference_lead: str = "ii",
    st_offset_ms: float = 60.0,
    qrs_tolerance_ms: float = 100.0,
    pr_range_ms: tuple[float, float] = DEFAULT_PR_RANGE_MS,
    qt_range_ms: tuple[float, float] = DEFAULT_QT_RANGE_MS,
    trim_ms: float = 40.0,
) -> list[BeatMeasurement]:
    """One `BeatMeasurement` per QRS complex found on `reference_lead`.

    `reference_lead` only defines *which* beats to report on; every
    measurement itself is fused across whichever leads actually have a
    confirmed fiducial for that beat (see module docstring).
    """
    reference_qrs = sorted(_of_wave(events_by_lead[reference_lead], "QRS"), key=lambda ae: ae.event.peak)
    measurements: list[BeatMeasurement] = []
    previous_peak: int | None = None

    for beat_index, ref in enumerate(reference_qrs):
        ref_peak = ref.event.peak
        qrs_by_lead = _nearest_qrs_per_lead(events_by_lead, ref_peak, fs, qrs_tolerance_ms)
        if not qrs_by_lead:
            continue

        onsets = [(ae.event.onset, ae.confidence) for ae in qrs_by_lead.values() if ae.event.onset is not None]
        offsets = [(ae.event.offset, ae.confidence) for ae in qrs_by_lead.values() if ae.event.offset is not None]
        if not onsets or not offsets:
            continue
        global_onset, onset_conf = _robust_extremum(onsets, "min", fs, trim_ms)
        global_offset, offset_conf = _robust_extremum(offsets, "max", fs, trim_ms)
        qrs_ms = (global_offset - global_onset) / fs * 1000.0
        qrs_confidence = min(onset_conf, offset_conf)

        rr_ms = (ref_peak - previous_peak) / fs * 1000.0 if previous_peak is not None else None
        previous_peak = ref_peak

        pr_ms = pr_confidence = None
        p_candidates = [
            match
            for lead, events in events_by_lead.items()
            if (match := _nearest_preceding(events, "P", global_onset, fs, pr_range_ms)) is not None
        ]
        if p_candidates:
            p_onset, p_conf = _robust_extremum(
                [(ae.event.onset, ae.confidence) for ae in p_candidates], "min", fs, trim_ms
            )
            pr_ms = (global_onset - p_onset) / fs * 1000.0
            pr_confidence = min(onset_conf, p_conf)

        qt_ms = qt_confidence = qtc_b = qtc_f = None
        t_candidates = [
            match
            for lead, events in events_by_lead.items()
            if (match := _nearest_following(events, "T", global_onset, fs, qt_range_ms)) is not None
        ]
        if t_candidates:
            t_offset, t_conf = _robust_extremum(
                [(ae.event.offset, ae.confidence) for ae in t_candidates], "max", fs, trim_ms
            )
            qt_ms = (t_offset - global_onset) / fs * 1000.0
            qt_confidence = min(onset_conf, t_conf)
            if rr_ms:
                qtc_b = qtc_bazett(qt_ms, rr_ms)
                qtc_f = qtc_fridericia(qt_ms, rr_ms)

        axis_deg = axis_confidence = None
        if all(lead in qrs_by_lead and lead in signal_by_lead for lead in AXIS_LEADS):
            amplitudes, confidences = {}, []
            for lead in AXIS_LEADS:
                ae = qrs_by_lead[lead]
                baseline = _baseline(signal_by_lead[lead], ae.event.onset, fs) if ae.event.onset is not None else 0.0
                # Mean deflection over the whole QRS span, not the single peak
                # sample: a lead whose S-wave is deeper than its R-wave is tall
                # (common in aVF/aVR/III) has its "peak" sample land on the S
                # trough, which flips the sign a single-sample lookup would get.
                if ae.event.onset is not None and ae.event.offset is not None:
                    span = signal_by_lead[lead][ae.event.onset : ae.event.offset]
                    amplitude = float(np.mean(span) - baseline) if len(span) else 0.0
                else:
                    amplitude = float(signal_by_lead[lead][ae.event.peak] - baseline)
                amplitudes[lead] = amplitude
                confidences.append(ae.confidence)
            magnitude = math.hypot(amplitudes["i"], amplitudes["avf"])
            scale = max(
                _peak_to_peak(signal_by_lead[lead], qrs_by_lead[lead].event.onset, qrs_by_lead[lead].event.offset)
                for lead in AXIS_LEADS
            )
            if scale > 0 and magnitude / scale >= MIN_AXIS_VECTOR_FRACTION:
                axis_deg = math.degrees(math.atan2(amplitudes["avf"], amplitudes["i"]))
                axis_confidence = min(confidences)

        st_deviation_mv: dict[str, float] = {}
        offset_samples = int(st_offset_ms / 1000.0 * fs)
        for lead, ae in qrs_by_lead.items():
            if ae.event.offset is None or lead not in signal_by_lead:
                continue
            signal = signal_by_lead[lead]
            st_sample = ae.event.offset + offset_samples
            if st_sample >= len(signal):
                continue
            baseline = _baseline(signal, ae.event.onset, fs) if ae.event.onset is not None else 0.0
            st_deviation_mv[lead] = float(signal[st_sample] - baseline)

        measurements.append(
            BeatMeasurement(
                beat_index=beat_index,
                rr_ms=rr_ms,
                pr_ms=pr_ms,
                pr_confidence=pr_confidence,
                qrs_ms=qrs_ms,
                qrs_confidence=qrs_confidence,
                qt_ms=qt_ms,
                qt_confidence=qt_confidence,
                qtc_bazett_ms=qtc_b,
                qtc_fridericia_ms=qtc_f,
                axis_deg=axis_deg,
                axis_confidence=axis_confidence,
                st_deviation_mv=st_deviation_mv,
            )
        )
    return measurements


def summarize_record(measurements: list[BeatMeasurement]) -> dict:
    """Record-level summary: median across beats (robust to the occasional
    ectopic beat or mis-detected fiducial, same convention real ECG machines use)."""

    def _median(attr: str) -> float | None:
        values = [getattr(m, attr) for m in measurements if getattr(m, attr) is not None]
        return float(np.median(values)) if values else None

    def _median_axis() -> float | None:
        values = [m.axis_deg for m in measurements if m.axis_deg is not None]
        if not values:
            return None
        if len(values) / len(measurements) < MIN_AXIS_VALID_BEAT_FRACTION:
            return None  # most beats failed the isoelectric-magnitude floor -- see its comment
        return float(np.median(values))

    return {
        "n_beats": len(measurements),
        "rr_ms": _median("rr_ms"),
        "pr_ms": _median("pr_ms"),
        "qrs_ms": _median("qrs_ms"),
        "qt_ms": _median("qt_ms"),
        "qtc_bazett_ms": _median("qtc_bazett_ms"),
        "qtc_fridericia_ms": _median("qtc_fridericia_ms"),
        "axis_deg": _median_axis(),
    }
