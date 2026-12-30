"""Compare predicted and reference axis_deg against LUDB's own categorical
"Electric axis of the heart" label (ludb.csv), for every labelled record.

Degree ranges (normal -30..+90, left axis deviation -90..-30, right axis
deviation +90..+180) are the standard clinical convention (e.g. Utah ECG
Learning, StatPearls, LITFL). LUDB's "horizontal"/"vertical" labels further
subdivide the normal range, but no quantitative definition for that split is
documented in LUDB's own paper/README or any standard reference found via web
search -- so this script conservatively collapses normal/horizontal/vertical
into one zone. It can only catch gross LAD/RAD/normal-zone mismatches, not
the horizontal-vs-vertical distinction.

Records with no axis category (blank in ludb.csv) are exactly LUDB's paced
records (confirmed: "None (pacemaker)" is the only source of blanks) and are
excluded by requiring a non-blank category.

Reports train+val and test separately -- train/val were seen by the model
during training, so agreement there isn't a generalization number, only a
pool for choosing thresholds (see MIN_AXIS_VECTOR_MAGNITUDE_MV and
MIN_AXIS_VALID_BEAT_FRACTION in measurement_engine.py) without peeking at
test.

For each category miss, also reports how many degrees past the nearest edge
of the labelled category's range the value is (`_degrees_outside`), split
into near misses (<15 deg, plausibly just a borderline case near a category
boundary) and larger ones (listed individually -- these are the ones worth
someone's attention, mostly "left axis deviation"-labelled records whose
computed axis is solidly positive/normal).

Writes the full per-record breakdown to
`results/axis_category_validation_ludb.json`.

Usage:
    python scripts/validate_axis_categories_ludb.py [--device cpu]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgenius.datasets.ludb import DEFAULT_LUDB_ROOT, LEADS, load_record  # noqa: E402
from ecgenius.measure.fiducials import ArbitratedEvent  # noqa: E402
from ecgenius.measure.measurement_engine import compute_beat_measurements, summarize_record  # noqa: E402
from ecgenius.measure.pipeline import DEFAULT_CHECKPOINT, delineate_record, load_model  # noqa: E402
from ecgenius.splits.ludb_splits import DEFAULT_SPLIT_PATH, load_split  # noqa: E402

LUDB_CSV = Path(__file__).resolve().parents[1] / "data" / "raw" / "ludb" / "ludb.csv"
RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "axis_category_validation_ludb.json"
NEAR_MISS_DEGREES = 15.0

# (low, high) per category -- both the membership check and the distance-to-
# -nearest-edge calculation below read off these bounds directly.
CATEGORY_BOUNDS = {
    "normal": (-30.0, 90.0),
    "vertical": (-30.0, 90.0),
    "horizontal": (-30.0, 90.0),
    "left axis deviation": (-90.0, -30.0),
    "right axis deviation": (90.0, 180.0),
}


def _degrees_outside(angle: float, category: str) -> float:
    """0 if `angle` is inside `category`'s range, else distance in degrees to
    the nearest edge of that range."""
    lo, hi = CATEGORY_BOUNDS[category]
    if lo <= angle <= hi:
        return 0.0
    return min(abs(angle - lo), abs(angle - hi))


def load_categories() -> dict[str, str]:
    cats = {}
    with open(LUDB_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = row["Electric axis of the heart"].replace("Electric axis of the heart: ", "").strip()
            if label:
                cats[row["ID"]] = label
    return cats


def _ground_truth_events(record) -> dict[str, list[ArbitratedEvent]]:
    return {
        lead: [ArbitratedEvent(event=we, confidence=1.0, source="ground_truth") for we in record.fiducials[lead]]
        for lead in LEADS
    }


def axis_for(record_id: str, model, device: str) -> tuple[float | None, float | None]:
    record = load_record(record_id, DEFAULT_LUDB_ROOT)
    events_by_lead, physical_signal_by_lead = delineate_record(record.signal, record.fs, list(LEADS), model, device=device)
    pred_axis = summarize_record(compute_beat_measurements(events_by_lead, physical_signal_by_lead, fs=record.fs))["axis_deg"]
    true_axis = summarize_record(
        compute_beat_measurements(_ground_truth_events(record), physical_signal_by_lead, fs=record.fs)
    )["axis_deg"]
    return pred_axis, true_axis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    categories = load_categories()
    splits = load_split(DEFAULT_SPLIT_PATH)
    model = load_model(args.checkpoint, device=args.device)

    results: dict = {}
    for group_name, record_ids in (("train+val", splits["train"] + splits["val"]), ("test", splits["test"])):
        rows = []
        for record_id in record_ids:
            category = categories.get(record_id)
            if category is None:
                continue
            pred_axis, true_axis = axis_for(record_id, model, device=args.device)
            rows.append((record_id, category, pred_axis, true_axis))

        n = len(rows)
        pred_miss = [(rid, c, p, _degrees_outside(p, c)) for rid, c, p, _ in rows if p is not None]
        ref_miss = [(rid, c, t, _degrees_outside(t, c)) for rid, c, _, t in rows if t is not None]
        pred_agree = sum(1 for *_, d in pred_miss if d == 0.0)
        ref_agree = sum(1 for *_, d in ref_miss if d == 0.0)
        errors = [abs(p - t) for _, _, p, t in rows if p is not None and t is not None]

        print(f"\n=== {group_name} ({n} labelled, unpaced records) ===")
        print(f"  predicted axis in LUDB category range: {pred_agree}/{len(pred_miss)}")
        print(f"  reference axis in LUDB category range:  {ref_agree}/{len(ref_miss)}")
        if errors:
            arr = np.array(errors)
            print(f"  |predicted - reference| error: mean={arr.mean():.1f} median={np.median(arr):.1f} "
                  f"p95={np.percentile(arr, 95):.1f} worst={arr.max():.1f} (n={len(arr)})")
        n_invalid = sum(1 for _, _, p, t in rows if p is None or t is None)
        print(f"  records with at least one side unmeasurable (axis_deg=None): {n_invalid}/{n}")
        with_errors = [r for r in rows if r[2] is not None and r[3] is not None]
        worst = sorted(with_errors, key=lambda r: abs(r[2] - r[3]), reverse=True)[:5]
        print("  worst 5 by |predicted - reference|:")
        for record_id, category, p, t in worst:
            print(f"    {record_id:>4s} category={category:22s} predicted={p:.1f} reference={t:.1f}")

        for side, miss in (("predicted", pred_miss), ("reference", ref_miss)):
            misses = [(rid, c, v, d) for rid, c, v, d in miss if d > 0.0]
            near = [m for m in misses if m[3] < NEAR_MISS_DEGREES]
            large = [m for m in misses if m[3] >= NEAR_MISS_DEGREES]
            print(f"  {side} category misses: {len(misses)} total, {len(near)} under "
                  f"{NEAR_MISS_DEGREES:.0f} deg, {len(large)} at or above it")
            for rid, c, v, d in sorted(large, key=lambda m: m[3], reverse=True):
                print(f"    {rid:>4s} category={c:22s} {side}={v:.1f} degrees_outside={d:.1f}")

        results[group_name] = {
            "n": n,
            "pred_agree": pred_agree,
            "ref_agree": ref_agree,
            "n_unmeasurable": n_invalid,
            "rows": [
                {
                    "record_id": rid, "category": c, "predicted": p, "reference": t,
                    "predicted_degrees_outside": _degrees_outside(p, c) if p is not None else None,
                    "reference_degrees_outside": _degrees_outside(t, c) if t is not None else None,
                }
                for rid, c, p, t in rows
            ],
        }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
