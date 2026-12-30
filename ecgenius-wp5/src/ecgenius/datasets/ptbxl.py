"""Loader for PTB-XL (the 500 Hz "records500"/"_hr" variant), same shape as
`ecgenius.datasets.ludb`.

~21799 ten-second, 12-lead records from ~18869 patients. No manual fiducial
annotations (unlike LUDB) -- PTB-XL+ (physically separate download) carries
automated PR/QRS/etc. features from three independent algorithms (12SL,
Uni-G, ECGDeli) instead; see `docs/07_5C_spec.md` §3.

Expected local layout (gitignored, each teammate downloads their own copy):
    data/raw/ptbxl/
        ptbxl_database.csv
        scp_statements.csv
        RECORDS
        records500/<folder>/<ecg_id>_hr.hea, .dat
"""

from __future__ import annotations

import ast
import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

LEADS: tuple[str, ...] = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")

# PTB-XL's own recommended split (ptbxl_database.csv's strat_fold column):
# folds 1-8 train, 9 val, 10 test. No patient overlap across folds (checked
# 2026-12-30: 0 shared patient_id between any two of train/val/test).
TRAIN_FOLDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
VAL_FOLD = 9
TEST_FOLD = 10

DEFAULT_PTBXL_ROOT = Path(__file__).resolve().parents[3] / "data" / "raw" / "ptbxl"


@dataclass
class PtbxlRecord:
    ecg_id: int
    patient_id: int
    fs: int
    signal: np.ndarray  # (n_samples, n_leads), physical units (mV)
    leads: tuple[str, ...]
    age: float | None  # PTB-XL caps true age at 300 to de-identify >89; kept as-is, not clamped here
    sex: int | None  # 0 = male, 1 = female (PTB-XL's own encoding, not relabelled)
    strat_fold: int
    scp_codes: dict[str, float]  # SCP code -> likelihood, 0-100; see docs/07_5C_spec.md §2 for how 0 is read
    validated_by_human: bool
    pacemaker_text: str | None  # raw free-text pacemaker field (German), None if absent -- messy, not parsed here


def load_database(ptbxl_root: Path | str = DEFAULT_PTBXL_ROOT) -> pd.DataFrame:
    """The full `ptbxl_database.csv`, indexed by `ecg_id`, with `scp_codes`
    parsed from its stored dict-literal string into a real dict."""
    df = pd.read_csv(Path(ptbxl_root) / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    return df


def load_record(
    ecg_id: int, ptbxl_root: Path | str = DEFAULT_PTBXL_ROOT, database: pd.DataFrame | None = None
) -> PtbxlRecord:
    """Load one PTB-XL record (the 500 Hz variant) plus its metadata row."""
    if database is None:
        database = load_database(ptbxl_root)
    row = database.loc[ecg_id]

    path_root = str(Path(ptbxl_root) / row["filename_hr"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        record = wfdb.rdrecord(path_root)
    if record.p_signal is None:
        raise ValueError(f"PTB-XL record {ecg_id!r} has no physical signal")
    if tuple(record.sig_name) != LEADS:
        raise ValueError(f"PTB-XL record {ecg_id!r} has unexpected lead order {record.sig_name!r}")

    return PtbxlRecord(
        ecg_id=int(ecg_id),
        patient_id=int(row["patient_id"]),
        fs=int(record.fs),
        signal=record.p_signal.astype(np.float32),
        leads=LEADS,
        age=float(row["age"]) if pd.notna(row["age"]) else None,
        sex=int(row["sex"]) if pd.notna(row["sex"]) else None,
        strat_fold=int(row["strat_fold"]),
        scp_codes=row["scp_codes"],
        validated_by_human=bool(row["validated_by_human"]),
        pacemaker_text=row["pacemaker"] if pd.notna(row["pacemaker"]) else None,
    )


def iter_records(ptbxl_root: Path | str = DEFAULT_PTBXL_ROOT, fold: int | None = None):
    """Yield every PTB-XL record, optionally restricted to one `strat_fold`."""
    database = load_database(ptbxl_root)
    ids = database.index if fold is None else database.index[database["strat_fold"] == fold]
    for ecg_id in ids:
        yield load_record(ecg_id, ptbxl_root, database)


def _sha256_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_row(ecg_id: int, row: pd.Series, ptbxl_root: Path | str = DEFAULT_PTBXL_ROOT) -> dict:
    dat_path = Path(ptbxl_root) / (row["filename_hr"] + ".dat")
    return {
        "ecg_id": ecg_id,
        "patient_id": int(row["patient_id"]),
        "strat_fold": int(row["strat_fold"]),
        "age": row["age"],
        "sex": row["sex"],
        "validated_by_human": bool(row["validated_by_human"]),
        "pacemaker_text": row["pacemaker"] if pd.notna(row["pacemaker"]) else None,
        "dat_sha256": _sha256_of_file(dat_path),
    }


def build_manifest(ptbxl_root: Path | str = DEFAULT_PTBXL_ROOT) -> list[dict]:
    """Manifest rows for every record, in `ptbxl_database.csv` order (same
    pattern as `ecgenius.datasets.ludb.build_manifest`)."""
    database = load_database(ptbxl_root)
    return [manifest_row(ecg_id, row, ptbxl_root) for ecg_id, row in database.iterrows()]
