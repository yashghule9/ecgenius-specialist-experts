"""One-off diagnostic: how often does classical (NeuroKit2) output an
implausibly wide QRS on QTDB, vs ResUNet, per lead per record.

Follows from `validate_measurements_qtdb.py` finding a 3x QRS-error jump on
QTDB that traced back to one record (sel46) where NeuroKit2 alone produced
250-350ms QRS complexes (true: ~110ms) while ResUNet alone was fine
(~125ms) -- but the hybrid arbiter's "agreement -> trust classical" rule
still passed the bad width through. This counts how widespread that pattern
is before deciding how to fix the arbiter.

Usage: python scripts/diagnose_qtdb_classical_vs_resunet.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgenius.datasets.qtdb import DEFAULT_QTDB_ROOT, list_record_ids, load_record  # noqa: E402
from ecgenius.measure.classical_delineator import delineate_lead  # noqa: E402
from ecgenius.measure.mask_codec import mask_to_events  # noqa: E402
from ecgenius.measure.physiological_postprocess import enforce_physiological_constraints  # noqa: E402
from ecgenius.measure.preprocessing import bandpass_filter, resample_signal, zscore_normalize  # noqa: E402
from ecgenius.measure.resunet import ResUNet1D  # noqa: E402

WORKING_FS = 500.0
PAD_SECONDS = 5.0
IMPLAUSIBLE_QRS_MS = 200.0  # true QRS is almost never this wide, even pathologically


def _median_qrs_width_ms(events, fs):
    widths = [(e.offset - e.onset) / fs * 1000.0 for e in events if e.wave == "QRS" and e.onset is not None and e.offset is not None]
    return float(np.median(widths)) if widths else None


def main() -> None:
    model = ResUNet1D(n_leads=1)
    model.load_state_dict(torch.load(Path(__file__).resolve().parents[1] / "results" / "resunet_ludb_best.pt", map_location="cpu"))
    model.eval()

    record_ids = list_record_ids(DEFAULT_QTDB_ROOT)
    n_blown_up = 0
    n_total = 0
    n_resunet_saved_it = 0

    for record_id in record_ids:
        record = load_record(record_id, DEFAULT_QTDB_ROOT)
        peaks = [ev.peak for ev in record.fiducials]
        pad = int(PAD_SECONDS * record.fs)
        start, end = max(0, min(peaks) - pad), min(record.signal.shape[0], max(peaks) + pad)
        cropped = record.signal[start:end]

        for lead_idx, lead in enumerate(record.lead_names):
            bp_native = bandpass_filter(cropped[:, lead_idx : lead_idx + 1], fs=record.fs)[:, 0].astype(np.float32)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                classical_raw = delineate_lead(bp_native, fs=record.fs)
            classical_clean = enforce_physiological_constraints(classical_raw, fs=record.fs, signal=bp_native)
            classical_width = _median_qrs_width_ms(classical_clean, record.fs)

            bp500 = resample_signal(bp_native[:, None], fs_in=record.fs, fs_out=WORKING_FS)[:, 0].astype(np.float32)
            rz500 = zscore_normalize(bp500[:, None])[:, 0].astype(np.float32)
            with torch.no_grad():
                logits = model(torch.from_numpy(rz500[None, None, :]))
                probs = torch.softmax(logits, dim=2).squeeze(0).squeeze(0).numpy()
            resunet_raw = mask_to_events(probs.argmax(axis=0), rz500)
            resunet_clean = enforce_physiological_constraints(resunet_raw, fs=WORKING_FS, signal=rz500)
            resunet_width = _median_qrs_width_ms(resunet_clean, WORKING_FS)

            n_total += 1
            if classical_width is not None and classical_width > IMPLAUSIBLE_QRS_MS:
                n_blown_up += 1
                saved = resunet_width is not None and resunet_width <= IMPLAUSIBLE_QRS_MS
                n_resunet_saved_it += int(saved)
                print(f"{record_id} {lead}: classical={classical_width:.0f}ms resunet={resunet_width}ms "
                      f"{'(resunet would have been fine)' if saved else ''}")

    print()
    print(f"{n_blown_up}/{n_total} lead-records had classical median QRS width > {IMPLAUSIBLE_QRS_MS:.0f}ms")
    print(f"of those, ResUNet was plausible instead in {n_resunet_saved_it}/{n_blown_up}")


if __name__ == "__main__":
    main()
