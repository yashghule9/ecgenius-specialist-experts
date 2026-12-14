"""Train the 1D ResUNet (T6) on LUDB and benchmark it the same way as the classical
baseline, so the two are directly comparable.

v2 changes over the first run (see PROJECT_TRACKER.md T6 for why):
  - Single-lead training: each of LUDB's 12 independently-annotated leads per
    record becomes its own training example (140 train records -> 1,680
    items), since LUDB labels every lead separately. 12x the data, no new
    collection needed.
  - Weighted cross-entropy + Dice loss, so the dominant background class
    stops drowning out the narrow P/QRS/T classes.
  - ReduceLROnPlateau instead of relying on early stopping alone.
  - Physiological post-processing (refractory period, one P before each QRS,
    one T after) applied to predictions before scoring, same as the
    classical baseline, so the two stay comparable.

Trains on the frozen `train` split only, model-selects (early stopping +
LR scheduling) on `val`, and reports ms-error / sensitivity on `test` only --
`test` is never touched during training or early stopping.

Usage:
    python scripts/train_resunet_ludb.py [--epochs 100] [--device auto|cpu|cuda]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgenius.datasets.ludb import DEFAULT_LUDB_ROOT, LEADS, load_record  # noqa: E402
from ecgenius.eval.delineation_metrics import aggregate_reports, score_record  # noqa: E402
from ecgenius.measure.losses import compute_class_weights, segmentation_loss  # noqa: E402
from ecgenius.measure.ludb_segmentation_dataset import LudbSingleLeadSegmentationDataset  # noqa: E402
from ecgenius.measure.mask_codec import mask_to_events  # noqa: E402
from ecgenius.measure.physiological_postprocess import enforce_physiological_constraints  # noqa: E402
from ecgenius.measure.preprocessing import preprocess  # noqa: E402
from ecgenius.measure.resunet import ResUNet1D  # noqa: E402
from ecgenius.splits.ludb_splits import DEFAULT_SPLIT_PATH, load_split  # noqa: E402

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "results" / "resunet_ludb_best.pt"
DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results" / "resunet_ludb.json"


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parents[1]
        ).decode().strip()
    except Exception:
        return "unknown"


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run_epoch(model, loader, device, class_weights, optimizer=None) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss, total_count = 0.0, 0
    for signal, mask in loader:
        signal, mask = signal.to(device), mask.to(device)
        with torch.set_grad_enabled(training):
            logits = model(signal)  # (B, n_leads, n_classes, L)
            b, n_leads, n_classes, length = logits.shape
            loss = segmentation_loss(
                logits.reshape(b * n_leads, n_classes, length),
                mask.reshape(b * n_leads, length),
                class_weights=class_weights,
            )
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * signal.shape[0]
        total_count += signal.shape[0]
    return total_loss / total_count


def train(args) -> dict:
    device = _resolve_device(args.device)
    torch.manual_seed(args.seed)
    print(f"device={device}")

    split = load_split(args.split_path)
    train_ds = LudbSingleLeadSegmentationDataset(split["train"], args.ludb_root)
    val_ds = LudbSingleLeadSegmentationDataset(split["val"], args.ludb_root)
    print(f"train items={len(train_ds)}  val items={len(val_ds)}")

    class_weights = compute_class_weights([mask.numpy()[0] for _, mask in train_ds]).to(device)
    print(f"class_weights (bg,P,QRS,T)={class_weights.tolist()}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = ResUNet1D(n_leads=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_loss, best_epoch, patience_left = float("inf"), -1, args.patience
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, device, class_weights, optimizer)
        val_loss = run_epoch(model, val_loader, device, class_weights, optimizer=None)
        scheduler.step(val_loss)
        dt = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr})
        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"lr={lr:.2e}  ({dt:.1f}s)")

        if val_loss < best_val_loss - 1e-4:
            best_val_loss, best_epoch, patience_left = val_loss, epoch, args.patience
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.checkpoint)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"early stopping at epoch {epoch} (best epoch {best_epoch}, "
                      f"best val_loss={best_val_loss:.4f})")
                break

    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    return {
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "n_epochs_run": len(history),
        "n_params": sum(p.numel() for p in model.parameters()),
        "class_weights": class_weights.tolist(),
        "history": history,
    }, model


@torch.no_grad()
def evaluate_on_test(model, args) -> dict:
    device = _resolve_device(args.device)
    model.eval()

    split = load_split(args.split_path)
    test_ids = split["test"]

    all_lead_reports, lead_ii_reports = [], []
    for record_id in test_ids:
        record = load_record(record_id, args.ludb_root)
        processed, _ = preprocess(record.signal, fs_in=record.fs, fs_out=None, normalize=True)

        for lead_idx, lead in enumerate(LEADS):
            lead_signal = processed[:, lead_idx].astype(np.float32)
            model_input = torch.from_numpy(lead_signal[None, None, :]).to(device)
            logits = model(model_input)  # (1, 1, n_classes, L)
            pred_mask = logits.argmax(dim=2).squeeze(0).squeeze(0).cpu().numpy()  # (L,)

            pred_events = mask_to_events(pred_mask, lead_signal)
            pred_events = enforce_physiological_constraints(
                pred_events, fs=record.fs, signal=lead_signal
            )
            gt_events = record.fiducials[lead]
            report = score_record(pred_events, gt_events, fs=record.fs)
            all_lead_reports.append(report)
            if lead == "ii":
                lead_ii_reports.append(report)

    return {
        "results_all_leads": aggregate_reports(all_lead_reports),
        "results_lead_ii": aggregate_reports(lead_ii_reports),
        "n_test_records": len(test_ids),
        "n_leads_evaluated": len(LEADS),
    }


def print_summary(label: str, results: dict) -> None:
    print(f"\n-- {label} --")
    for wave, stats in results.items():
        sens = stats["sensitivity"]
        peak_err = stats["peak"]["mean_abs_ms"] if stats["peak"] else float("nan")
        print(f"{wave:4s} sensitivity={sens:.3f}  peak mean|err|={peak_err:.1f} ms  "
              f"(n_gt={stats['n_gt']}, n_pred={stats['n_pred']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ludb-root", type=Path, default=DEFAULT_LUDB_ROOT)
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Skip training; load --checkpoint and just re-run test-split evaluation "
             "(e.g. after changing post-processing, not the model).",
    )
    args = parser.parse_args()

    if args.eval_only:
        device = _resolve_device(args.device)
        model = ResUNet1D(n_leads=1).to(device)
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        train_info = {"device": str(device), "note": "eval-only, reused existing checkpoint"}
    else:
        train_info, model = train(args)
    eval_info = evaluate_on_test(model, args)

    payload = {
        "git_commit": _git_commit(),
        "method": "resunet1d_singlelead_v2_weighted_dice_physio",
        "split": "test",
        **train_info,
        **eval_info,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    print_summary("all 12 leads", eval_info["results_all_leads"])
    print_summary("lead II only (vs. classical baseline)", eval_info["results_lead_ii"])
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
