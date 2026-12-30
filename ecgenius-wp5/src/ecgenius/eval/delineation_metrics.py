"""Compare predicted vs. expert-annotated `WaveEvent`s: matching + ms-error stats.

This is what makes the classical baseline and the (not-yet-built) ResUNet
directly comparable: both produce `WaveEvent` lists, both get scored the same way.
"""

from __future__ import annotations

import numpy as np

from ecgenius.measure.fiducials import WAVES, WaveEvent

# Beats near this far apart on a 10 s strip would not plausibly be "the same
# beat", so unmatched beyond this tolerance counts as a miss, not a time error.
DEFAULT_TOLERANCE_MS = {"P": 150.0, "QRS": 100.0, "T": 150.0}

Match = tuple[WaveEvent | None, WaveEvent | None]  # (pred, ground_truth)


def match_events(
    preds: list[WaveEvent], gts: list[WaveEvent], fs: float, tolerance_ms: float
) -> list[Match]:
    """Greedy nearest-peak matching between two same-wave-type event lists.

    Every ground-truth event is matched to its closest not-yet-used prediction
    within `tolerance_ms`, if one exists. Leftover predictions become
    (pred, None) "false positive" entries; leftover ground truth, (None, gt)
    "missed" entries.
    """
    tolerance_samples = tolerance_ms / 1000.0 * fs
    preds_sorted = sorted(preds, key=lambda e: e.peak)
    gts_sorted = sorted(gts, key=lambda e: e.peak)
    used = [False] * len(preds_sorted)

    matches: list[Match] = []
    for gt in gts_sorted:
        best_idx, best_dist = None, None
        for i, pred in enumerate(preds_sorted):
            if used[i]:
                continue
            dist = abs(pred.peak - gt.peak)
            if dist <= tolerance_samples and (best_dist is None or dist < best_dist):
                best_idx, best_dist = i, dist
        if best_idx is not None:
            used[best_idx] = True
            matches.append((preds_sorted[best_idx], gt))
        else:
            matches.append((None, gt))

    matches.extend((pred, None) for i, pred in enumerate(preds_sorted) if not used[i])
    return matches


def _boundary_stats(errors_ms: list[float]) -> dict | None:
    if not errors_ms:
        return None
    arr = np.asarray(errors_ms, dtype=float)
    return {
        "n": len(arr),
        "mean_signed_ms": float(arr.mean()),
        "mean_abs_ms": float(np.abs(arr).mean()),
        "median_abs_ms": float(np.median(np.abs(arr))),
        "std_ms": float(arr.std()),
    }


def _annotated_region(gt_events: list[WaveEvent]) -> tuple[int, int] | None:
    """(first onset, last offset) across every annotated wave, any type.

    LUDB's cardiologists only annotate waves fully inside a safe window, not
    right up to the edge of the 10 s strip (confirmed: record 1's first
    annotated onset is sample 644/5000, last offset 3996/5000) -- a model
    that detects a *real* wave in that unannotated margin isn't actually
    wrong, so it shouldn't count against precision.
    """
    if not gt_events:
        return None
    starts = [e.onset if e.onset is not None else e.peak for e in gt_events]
    ends = [e.offset if e.offset is not None else e.peak for e in gt_events]
    return min(starts), max(ends)


def score_record(
    pred_events: list[WaveEvent],
    gt_events: list[WaveEvent],
    fs: float,
    tolerance_ms: dict[str, float] = DEFAULT_TOLERANCE_MS,
    restrict_to_annotated_region: bool = True,
) -> dict:
    """Per-wave-type match counts and onset/peak/offset error stats for one record.

    `restrict_to_annotated_region`: when true (default), predictions whose
    peak falls outside the span LUDB actually annotated are dropped before
    counting `n_pred` -- see `_annotated_region`. Set false to score every
    raw prediction (e.g. if the ground truth covers the whole signal).
    """
    region = _annotated_region(gt_events) if restrict_to_annotated_region else None
    if region is not None:
        pred_events = [e for e in pred_events if region[0] <= e.peak <= region[1]]

    report = {}
    for wave in WAVES:
        preds = [e for e in pred_events if e.wave == wave]
        gts = [e for e in gt_events if e.wave == wave]
        matches = match_events(preds, gts, fs, tolerance_ms[wave])

        onset_errs, peak_errs, offset_errs = [], [], []
        n_matched = 0
        for pred, gt in matches:
            if pred is None or gt is None:
                continue
            n_matched += 1
            peak_errs.append((pred.peak - gt.peak) / fs * 1000.0)
            if pred.onset is not None and gt.onset is not None:
                onset_errs.append((pred.onset - gt.onset) / fs * 1000.0)
            if pred.offset is not None and gt.offset is not None:
                offset_errs.append((pred.offset - gt.offset) / fs * 1000.0)

        n_gt, n_pred = len(gts), len(preds)
        report[wave] = {
            "n_gt": n_gt,
            "n_pred": n_pred,
            "n_matched": n_matched,
            "sensitivity": (n_matched / n_gt) if n_gt else None,
            "precision": (n_matched / n_pred) if n_pred else None,
            "onset": _boundary_stats(onset_errs),
            "peak": _boundary_stats(peak_errs),
            "offset": _boundary_stats(offset_errs),
        }
    return report


def aggregate_reports(per_record_reports: list[dict]) -> dict:
    """Pool every record's matched errors into one dataset-wide report per wave/boundary."""
    pooled_errors = {wave: {"onset": [], "peak": [], "offset": []} for wave in WAVES}
    totals = {wave: {"n_gt": 0, "n_pred": 0, "n_matched": 0} for wave in WAVES}

    for report in per_record_reports:
        for wave in WAVES:
            w = report[wave]
            for key in ("n_gt", "n_pred", "n_matched"):
                totals[wave][key] += w[key]
            # re-derive pooled per-sample errors is not possible from summary stats
            # alone, so this aggregator expects raw per-record `_boundary_stats`
            # dicts and instead pools their *means*, weighted by match count.
            for boundary in ("onset", "peak", "offset"):
                stats = w[boundary]
                if stats is not None:
                    pooled_errors[wave][boundary].append(stats)

    result = {}
    for wave in WAVES:
        wave_result = dict(totals[wave])
        wave_result["sensitivity"] = (
            totals[wave]["n_matched"] / totals[wave]["n_gt"] if totals[wave]["n_gt"] else None
        )
        wave_result["precision"] = (
            totals[wave]["n_matched"] / totals[wave]["n_pred"] if totals[wave]["n_pred"] else None
        )
        for boundary in ("onset", "peak", "offset"):
            stats_list = pooled_errors[wave][boundary]
            if not stats_list:
                wave_result[boundary] = None
                continue
            weights = np.array([s["n"] for s in stats_list], dtype=float)
            mean_abs = np.array([s["mean_abs_ms"] for s in stats_list])
            median_abs = np.array([s["median_abs_ms"] for s in stats_list])
            mean_signed = np.array([s["mean_signed_ms"] for s in stats_list])
            wave_result[boundary] = {
                "n_records": len(stats_list),
                "n_total": int(weights.sum()),
                "mean_abs_ms": float(np.average(mean_abs, weights=weights)),
                "median_of_medians_abs_ms": float(np.median(median_abs)),
                "mean_signed_ms": float(np.average(mean_signed, weights=weights)),
            }
        result[wave] = wave_result
    return result
