"""Benchmark the classical (NeuroKit2) delineator against LUDB's expert annotations.

This is the T6 baseline: "delineation benchmark vs LUDB/QTDB (classical vs DL),
per-beat confidence; report ms error". Runs lead II (LUDB's usual reference lead)
on the frozen test split only, so the numbers stay directly comparable to the
ResUNet's eventual test-split evaluation.

Usage:
    python scripts/benchmark_classical_delineator.py [--split train|val|test] [--lead ii]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgenius.datasets.ludb import DEFAULT_LUDB_ROOT, load_record  # noqa: E402
from ecgenius.eval.delineation_metrics import aggregate_reports, score_record  # noqa: E402
from ecgenius.measure.classical_delineator import delineate_lead  # noqa: E402
from ecgenius.measure.physiological_postprocess import enforce_physiological_constraints  # noqa: E402
from ecgenius.measure.preprocessing import bandpass_filter  # noqa: E402
from ecgenius.splits.ludb_splits import DEFAULT_SPLIT_PATH, load_split  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "classical_delineator_ludb.json"


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parents[1]
        ).decode().strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--lead", default="ii")
    parser.add_argument("--ludb-root", type=Path, default=DEFAULT_LUDB_ROOT)
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    record_ids = load_split(args.split_path)[args.split]
    print(f"Benchmarking classical delineator on {len(record_ids)} {args.split} records, "
          f"lead {args.lead}...")

    per_record_reports = []
    for record_id in record_ids:
        record = load_record(record_id, args.ludb_root)
        lead_idx = record.leads.index(args.lead)
        signal = bandpass_filter(record.signal[:, lead_idx : lead_idx + 1], fs=record.fs)[:, 0]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred_events = delineate_lead(signal, fs=record.fs)
        pred_events = enforce_physiological_constraints(pred_events, fs=record.fs, signal=signal)

        gt_events = record.fiducials[args.lead]
        per_record_reports.append(score_record(pred_events, gt_events, fs=record.fs))

    aggregated = aggregate_reports(per_record_reports)

    payload = {
        "git_commit": _git_commit(),
        "method": "neurokit2_dwt+physio_postprocess",
        "split": args.split,
        "lead": args.lead,
        "n_records": len(record_ids),
        "results": aggregated,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    for wave, stats in aggregated.items():
        sens = stats["sensitivity"]
        peak_err = stats["peak"]["mean_abs_ms"] if stats["peak"] else float("nan")
        print(f"{wave:4s} sensitivity={sens:.3f}  peak mean|err|={peak_err:.1f} ms  "
              f"(n_gt={stats['n_gt']}, n_pred={stats['n_pred']})")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
