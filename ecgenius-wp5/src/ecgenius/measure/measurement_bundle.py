"""Adapter from `measurement_engine`'s output to the `MeasurementBundle`
container proposed in `docs/research/shared_backbone/INTEGRATION_CONTRACT.md`
§5, for fusing 5G's clinical measurements with the shared backbone's
embeddings (5B/5C/5E).

THIS IS A DRAFT, NOT AN AGREED CONTRACT. It implements the contract doc's
sketch with the concrete choices that sketch left open, listed here so they
can be reviewed rather than silently assumed:

1. `names` is fixed at 18 entries, same order and same length for every
   record: the 6 scalar clinical measurements, then ST deviation for each of
   the 12 standard leads (`i`...`v6`, the same order as `ecgenius.datasets.ludb.LEADS`).
   A record whose leads don't use these exact names (e.g. QTDB's "MLII",
   "V5", ...) will have all 12 ST entries `valid=False` -- this adapter does
   not attempt to map a non-standard/bipolar lead onto a standard 12-lead
   position, since that requires knowing electrode placement, which isn't
   available here.
2. `fs` is `pipeline.TRAINED_FS` (500 Hz): the rate `measure_record` actually
   ran the beat/measurement logic at, regardless of the input signal's
   native rate. The scalar values themselves (ms/deg/mV) don't depend on it;
   it matters only for relating the `extras` dict's sample-index data (see
   point 4) to the backbone's `temporal_features` stride.
3. `confidence` is always `NaN`, deliberately. `ecgenius.measure.pipeline`
   hardcodes every `ArbitratedEvent` it produces to `confidence=1.0`
   (pipeline.py:78, since the hybrid arbiter was dropped -- ResUNet alone
   beat it on every onset/offset metric, see `docs/06_5G_development_log.pdf`),
   so every confidence field `BeatMeasurement` computes is a `min()` over a
   set of constants: always exactly `1.0` when the value exists, `None`
   otherwise. Passing that through as `1.0` would misrepresent a constant as
   a real per-measurement signal, so this adapter reports `NaN` for every
   entry instead -- `valid` is still the only field that means "was this
   measured". Wiring in a real confidence later would mean reading the
   ResUNet decoder's per-sample class probability at each fiducial's sample
   index (available in `pipeline.delineate_record` before it's thresholded
   into discrete events) instead of discarding it at `ArbitratedEvent`
   construction, then deciding how to reduce a per-sample probability curve
   to one number per boundary -- a real change to `pipeline.py` and
   `measurement_engine.py`, not a one-line fix. Not done here.
4. Three things `measure_record` doesn't currently expose, not silently
   dropped here but genuinely absent from the engine:
   - **R-peak sample indices**: `BeatMeasurement` has no field for the QRS
     peak sample used to form each beat (only the *derived* `rr_ms` gap is
     kept). Exposing absolute indices would need a new `BeatMeasurement`
     field -- proposed, not implemented here.
   - **Per-lead ST confidence**: `compute_beat_measurements` computes a
     per-lead confidence while building `st_deviation_mv` but never stores
     it; this adapter falls back to that beat's overall `qrs_confidence` as
     the coarsest available proxy (see `_median_st_confidence`).
   - **"Median beat" (a single representative/ensemble-averaged waveform)**:
     this engine has no such concept. What it has is a median *of the
     per-beat scalar measurements* across the whole record (already in
     `summary`) -- a materially different thing. Don't conflate the two in
     any cross-team doc.
5. `source` is a free-form string, not the contract's bare
   `"predicted"|"reference"|"absent"` enum: it must also identify the 5G
   model/checkpoint version, so a convention of `"<category>:<detail>"` is
   used instead (e.g. `f"predicted:{checkpoint_version(ckpt)}"`,
   `"reference:ground_truth"`). This is a deliberate deviation from the
   contract sketch, called out for Person 2 to confirm.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ecgenius.measure.measurement_engine import BeatMeasurement
from ecgenius.measure.pipeline import TRAINED_FS

STANDARD_12_LEADS: tuple[str, ...] = ("i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6")
SCALAR_NAMES: tuple[str, ...] = ("pr_ms", "qrs_ms", "qt_ms", "qtc_bazett_ms", "qtc_fridericia_ms", "axis_deg")
ST_NAMES: tuple[str, ...] = tuple(f"st_{lead}_mv" for lead in STANDARD_12_LEADS)
MEASUREMENT_BUNDLE_NAMES: tuple[str, ...] = SCALAR_NAMES + ST_NAMES

# Which BeatMeasurement confidence field backs each scalar. QTc's two variants
# reuse qt_confidence: QTc = f(qt_ms, rr_ms) but rr_ms itself carries no
# confidence of its own in this engine, so this is an approximation.
_SCALAR_CONFIDENCE_ATTR: dict[str, str] = {
    "pr_ms": "pr_confidence",
    "qrs_ms": "qrs_confidence",
    "qt_ms": "qt_confidence",
    "qtc_bazett_ms": "qt_confidence",
    "qtc_fridericia_ms": "qt_confidence",
    "axis_deg": "axis_confidence",
}


@dataclass(frozen=True)
class MeasurementBundle:
    names: tuple[str, ...]
    values: np.ndarray       # (18,) float64, NaN where unavailable
    valid: np.ndarray        # (18,) bool -- the only thing that means "measured", never infer from values/confidence
    confidence: np.ndarray   # (18,) float64 in [0,1], NaN where invalid -- see module docstring point 3
    source: str              # "<category>:<detail>", e.g. "predicted:resunet:a1b2c3d4e5f6"
    fs: float                # rate the measurement pipeline ran at (see module docstring point 2)


def checkpoint_version(checkpoint_path: Path | str, prefix: str = "resunet") -> str:
    """A short, stable identifier for `source`, e.g. `"resunet:a1b2c3d4e5f6"`."""
    digest = hashlib.sha256()
    with open(checkpoint_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return f"{prefix}:{digest.hexdigest()[:12]}"


def _median_confidence(beats: list[BeatMeasurement], value_attr: str, confidence_attr: str) -> float | None:
    values = [
        getattr(b, confidence_attr)
        for b in beats
        if getattr(b, value_attr) is not None and getattr(b, confidence_attr) is not None
    ]
    return float(np.median(values)) if values else None


def _median_st(beats: list[BeatMeasurement], lead: str) -> float | None:
    values = [b.st_deviation_mv[lead] for b in beats if lead in b.st_deviation_mv]
    return float(np.median(values)) if values else None


def _median_st_confidence(beats: list[BeatMeasurement], lead: str) -> float | None:
    # shortcut: true per-lead ST confidence isn't retained by compute_beat_measurements
    # (computed, then discarded); qrs_confidence is the coarsest available proxy.
    values = [b.qrs_confidence for b in beats if lead in b.st_deviation_mv and b.qrs_confidence is not None]
    return float(np.median(values)) if values else None


def to_measurement_bundle(
    summary: dict,
    beats: list[BeatMeasurement],
    source: str,
    fs: float = TRAINED_FS,
) -> tuple[MeasurementBundle, dict]:
    """Build a `MeasurementBundle` from `measurement_engine`'s own output.

    Does not call or change `measure_record`/`summarize_record` -- `summary`
    and `beats` are exactly what those already return. Returns `(bundle,
    extras)`; see module docstring point 4 for what `extras` does and does
    not contain.
    """
    n = len(MEASUREMENT_BUNDLE_NAMES)
    values = np.full(n, np.nan, dtype=np.float64)
    confidence = np.full(n, np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)

    for i, name in enumerate(SCALAR_NAMES):
        value = summary.get(name)
        if value is not None:
            values[i] = value
            valid[i] = True
            conf = _median_confidence(beats, name, _SCALAR_CONFIDENCE_ATTR[name])
            if conf is not None:
                confidence[i] = conf

    for j, lead in enumerate(STANDARD_12_LEADS):
        i = len(SCALAR_NAMES) + j
        value = _median_st(beats, lead)
        if value is not None:
            values[i] = value
            valid[i] = True
            conf = _median_st_confidence(beats, lead)
            if conf is not None:
                confidence[i] = conf

    bundle = MeasurementBundle(
        names=MEASUREMENT_BUNDLE_NAMES, values=values, valid=valid, confidence=confidence, source=source, fs=fs
    )
    extras = {
        "rr_ms_sequence": [b.rr_ms for b in beats],
        "n_beats": len(beats),
        "r_peak_samples": None,  # not exposed by BeatMeasurement today -- see module docstring point 4
        "median_beat_waveform": None,  # this engine has no such concept -- see module docstring point 4
    }
    return bundle, extras
