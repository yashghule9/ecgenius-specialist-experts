"""External validation of the clinical measurement engine against QTDB.

The whole 5G pipeline (`ecgenius.measure.pipeline` + measurement engine) was
built and tuned on LUDB. This script runs it, as-is, on QTDB -- a different
hospital, a different sampling rate (250 Hz vs 500 Hz),
a different lead set (2 leads, varies per record), and a different annotation
philosophy (one lead-agnostic cardiologist timeline per record, only 30-100
selected beats, instead of LUDB's full-record per-lead annotation). This is
the "does it generalize at all, or did it just memorize LUDB" check.

QTDB annotates only a short window of beats inside each 15-minute record,
so each record is cropped to that window (+5s padding) before any
delineation runs -- there is no ground truth outside it to score against
anyway, and running the full 15 minutes through ResUNet would be ~90x
slower for nothing.

The ResUNet checkpoint was trained on 500 Hz signals; QTDB is 250 Hz, so the
signal is resampled to 500 Hz before delineation. Ground truth is scored
separately, directly in its native 250 Hz index space; only the final
ms-valued summaries (fs-independent) are compared across the two.

Classical (NeuroKit2) + the hybrid arbiter were dropped after this script's
first run traced the 3x QRS-error jump to the arbiter's "agreement -> trust
classical" rule: on ~14% of QTDB lead-records, NeuroKit2 alone produced a
QRS width 2-4x too wide (confirmed at QTDB's native 250 Hz too, so it wasn't
the resampling), and the arbiter passed it through even though ResUNet's own
output was fine every single time. A direct onset/offset comparison on LUDB
showed ResUNet alone already beat the hybrid there too (e.g. QRS onset
5.2ms vs 21.9ms) -- the hybrid's "trust classical" default was never
actually earning its complexity. See `docs/06_5G_development_log.pdf`.

QTDB has no limb leads in most records (e.g. MLII+V5), so axis_deg is
expected to stay unmeasurable (None) on both sides -- that is correctly
reported as 0 records with coverage, not an error.

Usage:
    python scripts/validate_measurements_qtdb.py [--device cpu] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgenius.datasets.qtdb import DEFAULT_QTDB_ROOT, list_record_ids, load_record  # noqa: E402
from ecgenius.measure.fiducials import WaveEvent  # noqa: E402
from ecgenius.measure.hybrid_arbiter import ArbitratedEvent  # noqa: E402
from ecgenius.measure.measurement_engine import compute_beat_measurements, summarize_record  # noqa: E402
from ecgenius.measure.pipeline import DEFAULT_CHECKPOINT, TRAINED_FS, delineate_record, load_model  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "measurement_validation_qtdb.json"

MEASUREMENT_KEYS = ("pr_ms", "qrs_ms", "qt_ms", "qtc_bazett_ms", "qtc_fridericia_ms", "axis_deg")
PAD_SECONDS = 5.0


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parents[1]
        ).decode().strip()
    except Exception:
        return "unknown"


def _crop_to_annotated_window(record, pad_seconds: float = PAD_SECONDS):
    """Crop a record's signal (and shift its fiducials) to the span QTDB
    actually annotated, plus padding -- there is nothing to score outside it."""
    peaks = [ev.peak for ev in record.fiducials]
    pad = int(pad_seconds * record.fs)
    start = max(0, min(peaks) - pad)
    end = min(record.signal.shape[0], max(peaks) + pad)
    signal = record.signal[start:end]
    fiducials = [
        WaveEvent(
            ev.wave,
            ev.onset - start if ev.onset is not None else None,
            ev.peak - start,
            ev.offset - start if ev.offset is not None else None,
        )
        for ev in record.fiducials
    ]
    return signal, fiducials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qtdb-root", type=Path, default=DEFAULT_QTDB_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N records")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    model = load_model(args.checkpoint, device=args.device)

    record_ids = list_record_ids(args.qtdb_root)
    if args.limit is not None:
        record_ids = record_ids[: args.limit]
    print(f"Validating measurement engine on {len(record_ids)} QTDB records (external to LUDB)...")

    errors = {key: [] for key in MEASUREMENT_KEYS}
    coverage = {key: 0 for key in MEASUREMENT_KEYS}
    per_record = []

    for i, record_id in enumerate(record_ids):
        record = load_record(record_id, args.qtdb_root)
        cropped_signal, cropped_fiducials = _crop_to_annotated_window(record)
        lead_a, lead_b = record.lead_names

        events_by_lead, physical_signal_by_lead = delineate_record(
            cropped_signal, record.fs, [lead_a, lead_b], model, device=args.device
        )
        pred_summary = summarize_record(
            compute_beat_measurements(events_by_lead, physical_signal_by_lead, fs=TRAINED_FS, reference_lead=lead_a)
        )

        gt_arbitrated = [ArbitratedEvent(event=ev, confidence=1.0, source="ground_truth") for ev in cropped_fiducials]
        gt_events_by_lead = {lead_a: gt_arbitrated, lead_b: gt_arbitrated}
        gt_physical_signal_by_lead = {lead_a: cropped_signal[:, 0], lead_b: cropped_signal[:, 1]}
        true_summary = summarize_record(
            compute_beat_measurements(
                gt_events_by_lead, gt_physical_signal_by_lead, fs=record.fs, reference_lead=lead_a
            )
        )

        row = {"record_id": record_id, "leads": [lead_a, lead_b], "predicted": pred_summary, "ground_truth": true_summary}
        per_record.append(row)
        for key in MEASUREMENT_KEYS:
            if pred_summary[key] is not None and true_summary[key] is not None:
                coverage[key] += 1
                errors[key].append(abs(pred_summary[key] - true_summary[key]))

        print(f"  [{i + 1}/{len(record_ids)}] {record_id} ({lead_a}+{lead_b}): "
              f"pred_qrs={pred_summary['qrs_ms']}, true_qrs={true_summary['qrs_ms']}")

    summary_stats = {}
    for key in MEASUREMENT_KEYS:
        values = errors[key]
        summary_stats[key] = {
            "n_records_with_both": coverage[key],
            "n_records_total": len(record_ids),
            "mean_abs_error": float(np.mean(values)) if values else None,
            "median_abs_error": float(np.median(values)) if values else None,
        }

    payload = {
        "git_commit": _git_commit(),
        "method": "external_validation_qtdb_vs_ludb_trained_pipeline",
        "n_records": len(record_ids),
        "working_fs": TRAINED_FS,
        "summary_stats": summary_stats,
        "per_record": per_record,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    unit = {"pr_ms": "ms", "qrs_ms": "ms", "qt_ms": "ms", "qtc_bazett_ms": "ms",
             "qtc_fridericia_ms": "ms", "axis_deg": "deg"}
    print()
    for key in MEASUREMENT_KEYS:
        stats = summary_stats[key]
        mae = stats["mean_abs_error"]
        mae_str = f"{mae:.1f} {unit[key]}" if mae is not None else "n/a"
        print(f"{key:18s} mean|err|={mae_str:>10s}  "
              f"(n={stats['n_records_with_both']}/{stats['n_records_total']})")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
