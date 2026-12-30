"""Loader for LUDB (Lobachevsky University Electrocardiography Database).

200 ten-second, 12-lead, 500 Hz records with per-lead P/QRS/T wave
delineation by cardiologists. ODC-By licensed: https://physionet.org/content/ludb/

Expected local layout (gitignored, each teammate copies their own download):
    data/raw/ludb/
        RECORDS
        ludb.csv
        data/<id>.hea, <id>.dat, <id>.i, <id>.ii, ... <id>.v6
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb

from ecgenius.measure.fiducials import WaveEvent

LEADS: tuple[str, ...] = (
    "i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6",
)

# LUDB annotation symbols -> wave name. '(' / ')' mark onset/offset and are
# consumed while grouping, not stored as their own wave name.
_WAVE_NAMES = {"p": "P", "N": "QRS", "t": "T"}

DEFAULT_LUDB_ROOT = Path(__file__).resolve().parents[3] / "data" / "raw" / "ludb"


@dataclass
class LudbRecord:
    record_id: str
    fs: int
    # (n_samples, n_leads), raw digitized amplitude, baseline-subtracted.
    # NOT mV: LUDB's per-lead wfdb `adc_gain` equals that lead's own
    # peak-to-peak digital range (confirmed exactly, 360/360 lead-records
    # sampled), not a true calibration constant -- dividing by it destroys
    # Einthoven/Goldberger, which hold exactly on these raw counts instead.
    # Fine for timing (z-scored per lead before the model) and for ratios
    # between leads (e.g. axis angle); not a physical voltage.
    signal: np.ndarray
    leads: tuple[str, ...]
    age: int | None
    sex: str | None
    diagnoses: str
    fiducials: dict[str, list[WaveEvent]]  # per-lead, chronological


def list_record_ids(ludb_root: Path | str = DEFAULT_LUDB_ROOT) -> list[str]:
    """Record ids from LUDB's RECORDS index, in file order."""
    records_path = Path(ludb_root) / "RECORDS"
    with open(records_path, encoding="utf-8") as f:
        return [line.strip().rsplit("/", 1)[-1] for line in f if line.strip()]


def _parse_lead_annotations(path_root: str, lead: str) -> list[WaveEvent]:
    """Group a lead's onset/peak/offset triplets into `WaveEvent`s.

    Each wave is 3 consecutive annotations: '(' onset, a peak label
    ('p', 'N', or 't'), then ')' offset. Any other symbol is skipped —
    none are expected in LUDB, but this keeps the loader from erroring on
    a stray one instead of silently mis-grouping later waves.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        ann = wfdb.rdann(path_root, lead)

    events: list[WaveEvent] = []
    pending_onset: int | None = None
    for sample, symbol in zip(ann.sample, ann.symbol):
        sample = int(sample)
        if symbol == "(":
            pending_onset = sample
        elif symbol == ")":
            if events and events[-1].offset is None:
                last = events[-1]
                events[-1] = WaveEvent(last.wave, last.onset, last.peak, sample)
            pending_onset = None
        elif symbol in _WAVE_NAMES:
            events.append(WaveEvent(_WAVE_NAMES[symbol], pending_onset, sample, None))
            pending_onset = None
    return events


def _parse_header_metadata(comments: list[str]) -> tuple[int | None, str | None, str]:
    """Pull age/sex/diagnoses out of a LUDB header's free-text comment block."""
    age: int | None = None
    sex: str | None = None
    diag_lines: list[str] = []
    in_diagnoses = False
    for raw_line in comments:
        text = raw_line.strip()
        if text.startswith("<age>"):
            value = text.split(":", 1)[1].strip()
            age = int(value) if value.isdigit() else None
        elif text.startswith("<sex>"):
            sex = text.split(":", 1)[1].strip()
        elif text.startswith("<diagnoses>"):
            in_diagnoses = True
        elif in_diagnoses and text:
            diag_lines.append(text.rstrip("."))
    return age, sex, "; ".join(diag_lines)


def load_record(record_id: str, ludb_root: Path | str = DEFAULT_LUDB_ROOT) -> LudbRecord:
    """Load one LUDB record: the 12-lead signal plus per-lead wave fiducials."""
    path_root = str(Path(ludb_root) / "data" / record_id)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        record = wfdb.rdrecord(path_root, physical=False)

    if record.d_signal is None:
        raise ValueError(f"LUDB record {record_id!r} has no digital signal")
    if tuple(record.sig_name) != LEADS:
        raise ValueError(
            f"LUDB record {record_id!r} has unexpected lead order {record.sig_name!r}"
        )

    age, sex, diagnoses = _parse_header_metadata(record.comments)
    fiducials = {lead: _parse_lead_annotations(path_root, lead) for lead in LEADS}

    signal = record.d_signal.astype(np.float32) - np.asarray(record.baseline, dtype=np.float32)

    return LudbRecord(
        record_id=record_id,
        fs=int(record.fs),
        signal=signal,
        leads=LEADS,
        age=age,
        sex=sex,
        diagnoses=diagnoses,
        fiducials=fiducials,
    )


def iter_records(ludb_root: Path | str = DEFAULT_LUDB_ROOT):
    """Yield every LUDB record in RECORDS-file order."""
    for record_id in list_record_ids(ludb_root):
        yield load_record(record_id, ludb_root)


def _sha256_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_row(record: LudbRecord, ludb_root: Path | str = DEFAULT_LUDB_ROOT) -> dict:
    """One manifest row: shape/metadata summary plus a checksum of the raw signal file.

    `n_beats` counts QRS complexes on lead ii, LUDB's usual reference lead, as a
    sanity-checkable proxy for beat count — not an authoritative label itself.
    """
    dat_path = Path(ludb_root) / "data" / f"{record.record_id}.dat"
    n_qrs_ii = sum(1 for ev in record.fiducials["ii"] if ev.wave == "QRS")
    return {
        "record_id": record.record_id,
        "fs": record.fs,
        "n_samples": record.signal.shape[0],
        "n_leads": record.signal.shape[1],
        "age": record.age,
        "sex": record.sex,
        "diagnoses": record.diagnoses,
        "n_beats_lead_ii": n_qrs_ii,
        "dat_sha256": _sha256_of_file(dat_path),
    }


def build_manifest(ludb_root: Path | str = DEFAULT_LUDB_ROOT) -> list[dict]:
    """Manifest rows for every record, in RECORDS-file order."""
    return [manifest_row(record, ludb_root) for record in iter_records(ludb_root)]
