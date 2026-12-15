"""Benchmark the hybrid classical+ResUNet arbiter against ground truth, on the
same frozen LUDB test split used for both individual baselines, so all three
(classical-only, ResUNet-only, hybrid) are directly comparable.

Usage:
    python scripts/benchmark_hybrid_arbiter.py [--split test] [--device cpu]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgenius.datasets.ludb import DEFAULT_LUDB_ROOT, LEADS, load_record  # noqa: E402
from ecgenius.eval.delineation_metrics import aggregate_reports, score_record  # noqa: E402
from ecgenius.measure.classical_delineator import delineate_lead  # noqa: E402
from ecgenius.measure.hybrid_arbiter import arbitrate, clean_arbitrated_events  # noqa: E402
from ecgenius.measure.mask_codec import mask_to_events  # noqa: E402
from ecgenius.measure.physiological_postprocess import enforce_physiological_constraints  # noqa: E402
from ecgenius.measure.preprocessing import bandpass_filter, preprocess  # noqa: E402
from ecgenius.measure.resunet import ResUNet1D  # noqa: E402
from ecgenius.splits.ludb_splits import DEFAULT_SPLIT_PATH, load_split  # noqa: E402

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "results" / "resunet_ludb_best.pt"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "hybrid_arbiter_ludb.json"


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parents[1]
        ).decode().strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--ludb-root", type=Path, default=DEFAULT_LUDB_ROOT)
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    device = torch.device(args.device)
    model = ResUNet1D(n_leads=1).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    record_ids = load_split(args.split_path)[args.split]
    print(f"Benchmarking hybrid arbiter on {len(record_ids)} {args.split} records, all 12 leads...")

    all_lead_reports, lead_ii_reports = [], []
    source_counts: dict[str, int] = {}

    with torch.no_grad():
        for record_id in record_ids:
            record = load_record(record_id, args.ludb_root)
            processed, _ = preprocess(record.signal, fs_in=record.fs, fs_out=None, normalize=True)

            for lead_idx, lead in enumerate(LEADS):
                # Classical delineator: bandpass-only, matching how it was built and
                # benchmarked in scripts/benchmark_classical_delineator.py -- NeuroKit2
                # was never validated against a z-scored signal, and passing one caused
                # a crash (NaN epoch duration) on at least one lead/record.
                classical_signal = bandpass_filter(
                    record.signal[:, lead_idx : lead_idx + 1], fs=record.fs
                )[:, 0].astype(np.float32)
                # ResUNet: bandpass + z-score, matching what it was trained on.
                resunet_signal = processed[:, lead_idx].astype(np.float32)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    classical_raw = delineate_lead(classical_signal, fs=record.fs)
                classical_clean = enforce_physiological_constraints(
                    classical_raw, fs=record.fs, signal=classical_signal
                )

                model_input = torch.from_numpy(resunet_signal[None, None, :]).to(device)
                logits = model(model_input)  # (1, 1, 4, L)
                probs = torch.softmax(logits, dim=2).squeeze(0).squeeze(0).cpu().numpy()  # (4, L)
                pred_mask = probs.argmax(axis=0)
                resunet_raw = mask_to_events(pred_mask, resunet_signal)
                resunet_clean = enforce_physiological_constraints(
                    resunet_raw, fs=record.fs, signal=resunet_signal
                )

                # The arbiter's own amplitude/SNR logic uses the z-scored signal too:
                # its SNR threshold is a fixed number of standard deviations, which
                # is only comparable across leads/records on a normalized scale.
                arbitrated = arbitrate(
                    classical_clean, resunet_clean, fs=record.fs, resunet_probs=probs,
                    signal=resunet_signal,
                )
                # The arbiter's union output can still contain cross-source near
                # duplicates neither individual method's own cleanup caught.
                arbitrated = clean_arbitrated_events(arbitrated, fs=record.fs, signal=resunet_signal)
                for ae in arbitrated:
                    source_counts[ae.source] = source_counts.get(ae.source, 0) + 1
                hybrid_events = [ae.event for ae in arbitrated]

                gt_events = record.fiducials[lead]
                report = score_record(hybrid_events, gt_events, fs=record.fs)
                all_lead_reports.append(report)
                if lead == "ii":
                    lead_ii_reports.append(report)

    payload = {
        "git_commit": _git_commit(),
        "method": "hybrid_classical_resunet_arbiter",
        "split": args.split,
        "n_records": len(record_ids),
        "source_counts": source_counts,
        "results_all_leads": aggregate_reports(all_lead_reports),
        "results_lead_ii": aggregate_reports(lead_ii_reports),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    print(f"\nevent sources: {source_counts}")
    for label, results in [
        ("all 12 leads", payload["results_all_leads"]),
        ("lead II (vs. both individual baselines)", payload["results_lead_ii"]),
    ]:
        print(f"\n-- {label} --")
        for wave, stats in results.items():
            sens = stats["sensitivity"]
            peak_err = stats["peak"]["mean_abs_ms"] if stats["peak"] else float("nan")
            print(f"{wave:4s} sensitivity={sens:.3f}  peak mean|err|={peak_err:.1f} ms  "
                  f"(n_gt={stats['n_gt']}, n_pred={stats['n_pred']})")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
