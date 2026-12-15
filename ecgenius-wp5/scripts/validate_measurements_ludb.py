"""Validate the clinical measurement engine against LUDB ground truth.

Builds the pipeline's per-record measurement summary (ResUNet delineation ->
measurement_engine, fused across all 12 leads) and compares it against the
*same fusion logic* applied directly to LUDB's expert-annotated fiducials
(wrapped as confidence-1.0 "arbitrated" events) -- so this is an apples-to-
apples test of the measurement engine itself, not a different methodology
for each side.

Classical (NeuroKit2) + the hybrid arbiter were dropped from this script: a
direct onset/offset comparison on this same split showed ResUNet alone beats
the hybrid on every wave (e.g. QRS onset error 5.2ms vs 21.9ms), because the
arbiter's "agreement -> trust classical" rule was passing through classical's
less accurate onset/offset even when ResUNet's own was better -- confirmed as
the same root cause behind a 3x error jump on QTDB external validation. See
`docs/06_5G_development_log.pdf` for the full history including the dropped
hybrid/classical code.

Usage:
    python scripts/validate_measurements_ludb.py [--split test] [--device cpu]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgenius.datasets.ludb import DEFAULT_LUDB_ROOT, LEADS, load_record  # noqa: E402
from ecgenius.measure.hybrid_arbiter import ArbitratedEvent  # noqa: E402
from ecgenius.measure.measurement_engine import compute_beat_measurements, summarize_record  # noqa: E402
from ecgenius.measure.pipeline import DEFAULT_CHECKPOINT, delineate_record, load_model  # noqa: E402
from ecgenius.splits.ludb_splits import DEFAULT_SPLIT_PATH, load_split  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "measurement_validation_ludb.json"

MEASUREMENT_KEYS = ("pr_ms", "qrs_ms", "qt_ms", "qtc_bazett_ms", "qtc_fridericia_ms", "axis_deg")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parents[1]
        ).decode().strip()
    except Exception:
        return "unknown"


def _ground_truth_events(record) -> dict[str, list[ArbitratedEvent]]:
    return {
        lead: [ArbitratedEvent(event=we, confidence=1.0, source="ground_truth") for we in record.fiducials[lead]]
        for lead in LEADS
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--ludb-root", type=Path, default=DEFAULT_LUDB_ROOT)
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    model = load_model(args.checkpoint, device=args.device)

    record_ids = load_split(args.split_path)[args.split]
    print(f"Validating measurement engine on {len(record_ids)} {args.split} records...")

    errors = {key: [] for key in MEASUREMENT_KEYS}
    coverage = {key: 0 for key in MEASUREMENT_KEYS}
    per_record = []

    for record_id in record_ids:
        record = load_record(record_id, args.ludb_root)
        events_by_lead, physical_signal_by_lead = delineate_record(
            record.signal, record.fs, list(LEADS), model, device=args.device
        )
        pred_summary = summarize_record(
            compute_beat_measurements(events_by_lead, physical_signal_by_lead, fs=record.fs)
        )

        gt_events_by_lead = _ground_truth_events(record)
        true_summary = summarize_record(
            compute_beat_measurements(gt_events_by_lead, physical_signal_by_lead, fs=record.fs)
        )

        row = {"record_id": record_id, "predicted": pred_summary, "ground_truth": true_summary}
        per_record.append(row)
        for key in MEASUREMENT_KEYS:
            if pred_summary[key] is not None and true_summary[key] is not None:
                coverage[key] += 1
                errors[key].append(abs(pred_summary[key] - true_summary[key]))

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
        "method": "measurement_engine_vs_ground_truth_same_fusion",
        "split": args.split,
        "n_records": len(record_ids),
        "summary_stats": summary_stats,
        "per_record": per_record,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    unit = {"pr_ms": "ms", "qrs_ms": "ms", "qt_ms": "ms", "qtc_bazett_ms": "ms",
             "qtc_fridericia_ms": "ms", "axis_deg": "deg"}
    for key in MEASUREMENT_KEYS:
        stats = summary_stats[key]
        mae = stats["mean_abs_error"]
        mae_str = f"{mae:.1f} {unit[key]}" if mae is not None else "n/a"
        print(f"{key:18s} mean|err|={mae_str:>10s}  "
              f"(n={stats['n_records_with_both']}/{stats['n_records_total']})")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
