"""Public entry point for 5G: raw signal in, clinical measurements out.

This is the one function other experts (5B/5C/5E) should call to use 5G --
everything below it (resampling, per-lead ResUNet, physiological cleanup,
measurement fusion) is an implementation detail. It's also what
`scripts/validate_measurements_ludb.py` and `..._qtdb.py` now call, so the
validated pipeline and the one anyone else imports can't drift apart.

Classical (NeuroKit2) delineation and the hybrid arbiter are deliberately not
part of this: a direct comparison found ResUNet alone more accurate on every
onset/offset metric on LUDB, and the hybrid's "trust classical" rule caused a
3x QRS-error jump on QTDB (see `docs/06_5G_development_log.pdf`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ecgenius.measure.hybrid_arbiter import ArbitratedEvent
from ecgenius.measure.mask_codec import mask_to_events
from ecgenius.measure.measurement_engine import BeatMeasurement, compute_beat_measurements, summarize_record
from ecgenius.measure.physiological_postprocess import enforce_physiological_constraints
from ecgenius.measure.preprocessing import bandpass_filter, resample_signal, zscore_normalize
from ecgenius.measure.resunet import ResUNet1D

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[3] / "results" / "resunet_ludb_best.pt"
TRAINED_FS = 500.0  # the rate resunet_ludb_best.pt was trained at


def load_model(checkpoint_path: Path | str = DEFAULT_CHECKPOINT, device: str = "cpu") -> ResUNet1D:
    """Load the single-lead ResUNet checkpoint once; pass the result into
    `delineate_record`/`measure_record` to avoid reloading it per call."""
    model = ResUNet1D(n_leads=1).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


def delineate_record(
    signal: np.ndarray,
    fs: float,
    lead_names: list[str],
    model: ResUNet1D,
    device: str = "cpu",
) -> tuple[dict[str, list[ArbitratedEvent]], dict[str, np.ndarray]]:
    """Delineate every lead of one record.

    `signal` is `(n_samples, n_leads)` at its own native `fs`; it's resampled
    internally to `TRAINED_FS` to match the checkpoint, so callers don't need
    to handle that themselves (this is exactly what external validation on
    QTDB's 250 Hz needed).

    Returns `(events_by_lead, physical_signal_by_lead)`: the second is the
    bandpass-only (not z-scored) signal at `TRAINED_FS`, in physical units --
    callers needing axis/ST amplitude should read from it, not from whatever
    they resample themselves, since z-scoring would distort relative
    amplitude across leads.
    """
    events_by_lead: dict[str, list[ArbitratedEvent]] = {}
    physical_signal_by_lead: dict[str, np.ndarray] = {}

    for lead_idx, lead in enumerate(lead_names):
        physical = bandpass_filter(signal[:, lead_idx : lead_idx + 1], fs=fs)[:, 0].astype(np.float32)
        if fs != TRAINED_FS:
            physical = resample_signal(physical[:, None], fs_in=fs, fs_out=TRAINED_FS)[:, 0].astype(np.float32)
        resunet_signal = zscore_normalize(physical[:, None])[:, 0].astype(np.float32)

        with torch.no_grad():
            model_input = torch.from_numpy(resunet_signal[None, None, :]).to(device)
            logits = model(model_input)
            probs = torch.softmax(logits, dim=2).squeeze(0).squeeze(0).cpu().numpy()
        raw_events = mask_to_events(probs.argmax(axis=0), resunet_signal)
        clean_events = enforce_physiological_constraints(raw_events, fs=TRAINED_FS, signal=resunet_signal)

        events_by_lead[lead] = [ArbitratedEvent(event=ev, confidence=1.0, source="resunet") for ev in clean_events]
        physical_signal_by_lead[lead] = physical

    return events_by_lead, physical_signal_by_lead


def measure_record(
    signal: np.ndarray,
    fs: float,
    lead_names: list[str],
    model: ResUNet1D,
    reference_lead: str | None = None,
    device: str = "cpu",
) -> tuple[dict, list[BeatMeasurement]]:
    """Delineate + fuse into clinical measurements. Returns `(summary, beats)`:
    `summary` is the record-level median (see `measurement_engine.summarize_record`),
    `beats` is the full per-beat list for callers that need beat-level detail
    and confidence rather than just the summary."""
    if reference_lead is None:
        reference_lead = "ii" if "ii" in lead_names else lead_names[0]

    events_by_lead, physical_signal_by_lead = delineate_record(signal, fs, lead_names, model, device)
    beats = compute_beat_measurements(
        events_by_lead, physical_signal_by_lead, fs=TRAINED_FS, reference_lead=reference_lead
    )
    return summarize_record(beats), beats
