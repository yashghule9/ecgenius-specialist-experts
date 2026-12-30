import pytest

from ecgenius.datasets.lead_consistency import assert_limb_leads_consistent
from ecgenius.datasets.ptbxl import (
    DEFAULT_PTBXL_ROOT,
    LEADS,
    TEST_FOLD,
    TRAIN_FOLDS,
    VAL_FOLD,
    load_database,
    load_record,
    manifest_row,
)

pytestmark = pytest.mark.skipif(
    not DEFAULT_PTBXL_ROOT.exists(),
    reason=f"PTB-XL not found at {DEFAULT_PTBXL_ROOT}; copy your download there to run these tests",
)


def test_load_database_has_expected_size_and_folds():
    db = load_database()
    assert len(db) == 21799
    assert set(db["strat_fold"].unique()) == set(TRAIN_FOLDS) | {VAL_FOLD, TEST_FOLD}


def test_load_record_shape_and_metadata():
    db = load_database()
    record = load_record(1, database=db)
    assert record.fs == 500
    assert record.leads == LEADS
    assert record.signal.shape == (5000, 12)
    assert isinstance(record.scp_codes, dict) and "NORM" in record.scp_codes
    assert isinstance(record.validated_by_human, bool)


def test_load_record_missing_ecg_id_raises():
    db = load_database()
    with pytest.raises(KeyError):
        load_record(999_999_999, database=db)


def test_no_patient_overlap_across_folds():
    db = load_database()
    train = set(db.loc[db["strat_fold"].isin(TRAIN_FOLDS), "patient_id"])
    val = set(db.loc[db["strat_fold"] == VAL_FOLD, "patient_id"])
    test = set(db.loc[db["strat_fold"] == TEST_FOLD, "patient_id"])
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)


def test_manifest_row_has_checksum_and_metadata():
    db = load_database()
    ecg_id = db.index[0]
    row = manifest_row(ecg_id, db.loc[ecg_id])
    assert row["ecg_id"] == ecg_id
    assert len(row["dat_sha256"]) == 64
    assert isinstance(row["validated_by_human"], bool)


def test_limb_leads_pass_identity_check():
    # PTB-XL uses a uniform gain across all 12 leads (unlike LUDB's per-lead
    # bug, see lead_consistency.py) -- Einthoven/Goldberger should hold
    # almost exactly here, confirmed 2026-12-30: median residual 0.35% of
    # signal RMS over a 200-record sample.
    db = load_database()
    for ecg_id in (1, 21799, db.index[len(db) // 2]):
        record = load_record(int(ecg_id), database=db)
        signal_by_lead = {lead.lower(): record.signal[:, i] for i, lead in enumerate(record.leads)}
        assert_limb_leads_consistent(signal_by_lead, record_id=str(ecg_id))
