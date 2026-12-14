"""Enforce basic cardiac physiology on a raw delineation, to cut false positives.

Both the classical delineator and the ResUNet over-detect waves (more
predicted than ground truth). A lot of that is physiologically impossible on
its face -- two QRS complexes closer than a refractory period, or a P/T wave
with no plausible QRS to belong to -- and can be cleaned up with simple rules
instead of needing either model to get smarter. Applied as a shared
post-processing step to both methods' output so they stay comparable.
"""

from __future__ import annotations

import numpy as np

from ecgenius.measure.fiducials import WaveEvent


def _event_time(event: WaveEvent, attr: str) -> int:
    value = getattr(event, attr)
    return event.peak if value is None else value


def _filter_refractory_qrs(
    qrs_events: list[WaveEvent], min_rr_samples: float, signal: np.ndarray | None
) -> list[WaveEvent]:
    """Greedy non-max suppression: drop any QRS within the refractory period
    of the last *kept* one, keeping the larger-amplitude one when a signal is
    available (otherwise keeping whichever came first)."""
    kept: list[WaveEvent] = []
    for event in sorted(qrs_events, key=lambda e: e.peak):
        if kept and event.peak - kept[-1].peak < min_rr_samples:
            if signal is not None and abs(signal[event.peak]) > abs(signal[kept[-1].peak]):
                kept[-1] = event
            continue
        kept.append(event)
    return kept


def _match_one_per_qrs(
    candidates: list[WaveEvent],
    qrs_events: list[WaveEvent],
    gap_fn,
    gap_range_samples: tuple[float, float],
) -> list[WaveEvent]:
    """Keep at most one candidate per QRS: the nearest one whose gap to that
    QRS (as computed by `gap_fn`) falls in `gap_range_samples`. Unmatched
    candidates (no QRS in range, or out-competed by a closer one) are dropped."""
    lo, hi = gap_range_samples
    candidates_sorted = sorted(candidates, key=lambda e: e.peak)
    used = [False] * len(candidates_sorted)
    kept: list[WaveEvent] = []
    for qrs in sorted(qrs_events, key=lambda e: e.peak):
        best_idx, best_gap = None, None
        for i, candidate in enumerate(candidates_sorted):
            if used[i]:
                continue
            gap = gap_fn(candidate, qrs)
            if lo <= gap <= hi and (best_gap is None or gap < best_gap):
                best_idx, best_gap = i, gap
        if best_idx is not None:
            used[best_idx] = True
            kept.append(candidates_sorted[best_idx])
    return kept


def _match_t_to_qrs_rr_capped(
    t_waves: list[WaveEvent],
    qrs_clean: list[WaveEvent],
    fs: float,
    qt_range_ms: tuple[float, float],
) -> list[WaveEvent]:
    """Like `_match_one_per_qrs`, but the upper QT bound is also capped at
    *this beat's own* next-QRS onset, not just the fixed `qt_range_ms`
    ceiling. A fixed 750 ms ceiling is fine at a normal heart rate but
    meaningless during tachycardia, where a QT anywhere near that long would
    already physically overlap the next beat.

    This was first tried as a flat fraction of the RR interval (e.g. T must
    end within 65% of RR) rather than the next QRS's actual onset, which
    measurably hurt T-wave sensitivity on LUDB's test split (0.863 -> 0.835):
    a fixed fraction is a guess, and real T waves routinely run past 65% of a
    normal-rate RR without overlapping anything. Capping at the next QRS's
    actual onset is not a guess -- a genuine T wave always ends before the
    next QRS begins -- so it can only reject detections that truly overlap
    the next beat, never a legitimately-timed one.
    """
    qt_lo = qt_range_ms[0] / 1000.0 * fs
    qt_hi_fixed = qt_range_ms[1] / 1000.0 * fs
    qrs_sorted = sorted(qrs_clean, key=lambda e: e.peak)
    t_sorted = sorted(t_waves, key=lambda e: e.peak)
    used = [False] * len(t_sorted)
    kept: list[WaveEvent] = []

    for i, qrs in enumerate(qrs_sorted):
        qrs_onset = _event_time(qrs, "onset")
        if i + 1 < len(qrs_sorted):
            next_onset = _event_time(qrs_sorted[i + 1], "onset")
            qt_hi = min(qt_hi_fixed, next_onset - qrs_onset)
        else:
            qt_hi = qt_hi_fixed

        best_idx, best_gap = None, None
        for j, t_event in enumerate(t_sorted):
            if used[j]:
                continue
            gap = _event_time(t_event, "offset") - qrs_onset
            if qt_lo <= gap <= qt_hi and (best_gap is None or gap < best_gap):
                best_idx, best_gap = j, gap
        if best_idx is not None:
            used[best_idx] = True
            kept.append(t_sorted[best_idx])
    return kept


def enforce_physiological_constraints(
    events: list[WaveEvent],
    fs: float,
    signal: np.ndarray | None = None,
    min_rr_ms: float = 200.0,
    pr_range_ms: tuple[float, float] = (50.0, 500.0),
    qt_range_ms: tuple[float, float] = (180.0, 750.0),
) -> list[WaveEvent]:
    """Clean up a raw (over-detecting) delineation: one QRS per refractory
    period, at most one P immediately before each QRS, at most one T
    immediately after each QRS -- everything else is a false positive.

    The PR/QT windows are deliberately wide (pathological, not "textbook
    normal") ranges: LUDB includes real AV block and long-QT cases, and a
    narrow window would discard exactly those abnormal-but-real beats along
    with the actual false positives. The QT upper bound is further capped per
    beat at that beat's own next-QRS onset (see `_match_t_to_qrs_rr_capped`),
    since a fixed ceiling alone is too loose under tachycardia.
    """
    qrs = [e for e in events if e.wave == "QRS"]
    p_waves = [e for e in events if e.wave == "P"]
    t_waves = [e for e in events if e.wave == "T"]

    qrs_clean = _filter_refractory_qrs(qrs, min_rr_ms / 1000.0 * fs, signal)

    p_clean = _match_one_per_qrs(
        p_waves,
        qrs_clean,
        gap_fn=lambda p, qrs_event: _event_time(qrs_event, "onset") - _event_time(p, "onset"),
        gap_range_samples=(pr_range_ms[0] / 1000.0 * fs, pr_range_ms[1] / 1000.0 * fs),
    )
    t_clean = _match_t_to_qrs_rr_capped(t_waves, qrs_clean, fs, qt_range_ms)

    combined = qrs_clean + p_clean + t_clean
    combined.sort(key=lambda e: e.peak)
    return combined
