import pytest

from ecgenius.datasets.ludb import (
    DEFAULT_LUDB_ROOT,
    LEADS,
    build_manifest,
    list_record_ids,
    load_record,
)

pytestmark = pytest.mark.skipif(
    not DEFAULT_LUDB_ROOT.exists(),
    reason=f"LUDB not found at {DEFAULT_LUDB_ROOT}; copy your download there to run these tests",
)


def test_list_record_ids_matches_physionet_count():
    ids = list_record_ids()
    assert len(ids) == 200
    assert ids[0] == "1"
    assert len(set(ids)) == len(ids)  # no duplicates


def test_load_record_shape_and_metadata():
    record = load_record("1")
    assert record.fs == 500
    assert record.leads == LEADS
    assert record.signal.shape == (5000, 12)  # 10 s at 500 Hz, 12 leads
    assert record.age == 51
    assert record.sex == "F"
    assert "Sinus bradycardia" in record.diagnoses


def test_load_record_fiducials_are_chronological_and_well_formed():
    record = load_record("1")
    for lead in LEADS:
        events = record.fiducials[lead]
        assert len(events) > 0
        peaks = [ev.peak for ev in events]
        assert peaks == sorted(peaks), f"lead {lead} events out of order"
        for ev in events:
            assert ev.wave in {"P", "QRS", "T"}
            if ev.onset is not None:
                assert ev.onset <= ev.peak
            if ev.offset is not None:
                assert ev.peak <= ev.offset


def test_all_200_records_load_without_error():
    for record_id in list_record_ids():
        record = load_record(record_id)
        assert record.signal.shape[1] == 12
        assert record.fs == 500


def test_build_manifest_has_one_row_per_record_with_checksum():
    rows = build_manifest()
    assert len(rows) == 200
    ids = {row["record_id"] for row in rows}
    assert ids == set(list_record_ids())
    for row in rows:
        assert len(row["dat_sha256"]) == 64
        assert row["n_beats_lead_ii"] > 0
