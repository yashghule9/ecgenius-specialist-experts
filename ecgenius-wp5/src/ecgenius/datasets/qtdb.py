"""Loader for QTDB (MIT-BIH QT Database).

105 fifteen-minute, two-channel ECG excerpts at 250 Hz, with cardiologist
boundary annotations for P/QRS/T(/U) waves on 30-100 selected beats per
record (the `.q1c` files). Used here as *external* validation for the 5G
pipeline, which was built and trained on LUDB: different hospital, different
sampling rate (250 Hz vs 500 Hz), different lead set (2 leads, varies per
record, e.g. MLII+V5 or V5+V2), and a different annotation philosophy.

Unlike LUDB, QTDB's manual boundaries are not tied to a specific signal
channel: PhysioNet's QTDB documentation (physionet.org/content/qtdb, and the
ANNOTATORS file) says the `.q1c` file holds "manually determined boundaries,
annotator 1", but never says which of the record's two leads the cardiologist
read them from, and the two leads themselves vary record to record. Only the
automatic `.pu0`/`.pu1` files are tied to a specific channel. Fiducials are
therefore stored once per record here, not once per lead, and are meant to be
compared against whichever lead(s) this project's own delineators are run on
for that record.

QTDB also annotates a U-wave ('u'), which never gets its own onset marker
(only a peak and an end) and is dropped here, not mapped to anything: no part
of this project's pipeline (classical delineator, ResUNet, mask codec) models
a U-wave, so keeping it would silently mismatch against P/QRS/T-only
predictions. Likewise, QTDB marks a T-wave's peak and end but never its
onset — that comes out as `WaveEvent(onset=None, ...)`, which `WaveEvent`
already supports.

Expected local layout (gitignored, each teammate downloads their own copy):
    data/raw/qtdb/
        sel100.hea, sel100.dat, sel100.q1c, ...  (105 records, no RECORDS index)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb

from ecgenius.measure.fiducials import WaveEvent

DEFAULT_QTDB_ROOT = Path(__file__).resolve().parents[3] / "data" / "raw" / "qtdb"

# QTDB's q1c labels a QRS complex with a beat-type code (normal/APC/PVC/
# bundle-branch-block/unclassifiable) instead of always using 'N' as LUDB
# does; all of them mark a QRS peak for our purposes. 'u' (U-wave) has no
# counterpart in this pipeline and is intentionally left unmapped, so it
# falls through to the "drop" branch in `_parse_q1c_annotations` below.
_WAVE_NAMES = {"p": "P", "N": "QRS", "A": "QRS", "B": "QRS", "V": "QRS", "Q": "QRS", "t": "T"}


@dataclass
class QtdbRecord:
    record_id: str
    fs: int
    signal: np.ndarray  # (n_samples, 2), physical units (mV)
    lead_names: tuple[str, str]
    fiducials: list[WaveEvent]  # record-level (not per-lead), chronological, P/QRS/T only


def list_record_ids(qtdb_root: Path | str = DEFAULT_QTDB_ROOT) -> list[str]:
    """Record ids from the .hea files present (QTDB ships no RECORDS index)."""
    return sorted(p.stem for p in Path(qtdb_root).glob("*.hea"))


def _parse_q1c_annotations(path_root: str) -> list[WaveEvent]:
    """Group q1c onset/peak/offset triplets into `WaveEvent`s.

    Same '(' / label / ')' grouping as `ecgenius.datasets.ludb`, with two
    QTDB-specific wrinkles: a label with no preceding '(' keeps `onset=None`
    rather than being treated as an error (this is how every T-wave in QTDB
    is marked), and a label QTDB uses that this pipeline doesn't model (just
    'u') is dropped, consuming any pending onset so it can't leak onto the
    next real wave.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        ann = wfdb.rdann(path_root, "q1c")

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
        else:
            pending_onset = None
    return events


def load_record(record_id: str, qtdb_root: Path | str = DEFAULT_QTDB_ROOT) -> QtdbRecord:
    """Load one QTDB record: both signal channels plus record-level fiducials."""
    path_root = str(Path(qtdb_root) / record_id)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        record = wfdb.rdrecord(path_root)

    if record.p_signal is None:
        raise ValueError(f"QTDB record {record_id!r} has no physical signal")
    if len(record.sig_name) != 2:
        raise ValueError(
            f"QTDB record {record_id!r} has unexpected lead count {record.sig_name!r}"
        )

    fiducials = _parse_q1c_annotations(path_root)

    return QtdbRecord(
        record_id=record_id,
        fs=int(record.fs),
        signal=record.p_signal.astype(np.float32),
        lead_names=(str(record.sig_name[0]), str(record.sig_name[1])),
        fiducials=fiducials,
    )


def iter_records(qtdb_root: Path | str = DEFAULT_QTDB_ROOT):
    """Yield every QTDB record, in sorted-id order."""
    for record_id in list_record_ids(qtdb_root):
        yield load_record(record_id, qtdb_root)
