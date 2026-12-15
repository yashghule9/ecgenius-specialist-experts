import pytest

from ecgenius.datasets.qtdb import DEFAULT_QTDB_ROOT, list_record_ids, load_record

pytestmark = pytest.mark.skipif(
    not DEFAULT_QTDB_ROOT.exists(),
    reason=f"QTDB not found at {DEFAULT_QTDB_ROOT}; copy your download there to run these tests",
)


def test_list_record_ids_matches_physionet_count():
    ids = list_record_ids()
    assert len(ids) == 105
    assert len(set(ids)) == len(ids)  # no duplicates
    assert all(record_id.startswith("sel") for record_id in ids)


def test_load_record_shape_and_metadata():
    record = load_record("sel100")
    assert record.fs == 250
    assert record.signal.shape == (225000, 2)  # 15 min at 250 Hz, 2 channels
    assert record.lead_names == ("MLII", "V5")


def test_load_record_fiducials_are_chronological_well_formed_and_sparse():
    record = load_record("sel100")
    events = record.fiducials
    assert len(events) > 0
    peaks = [ev.peak for ev in events]
    assert peaks == sorted(peaks)
    for ev in events:
        assert ev.wave in {"P", "QRS", "T"}  # U-wave is dropped, never "U"
        if ev.onset is not None:
            assert ev.onset <= ev.peak
        if ev.offset is not None:
            assert ev.peak <= ev.offset
    # QTDB annotates only a window of selected beats, not the whole 15 min.
    assert peaks[-1] - peaks[0] < record.signal.shape[0]


def test_t_waves_never_have_an_onset():
    record = load_record("sel100")
    t_waves = [ev for ev in record.fiducials if ev.wave == "T"]
    assert len(t_waves) > 0
    assert all(ev.onset is None for ev in t_waves)


def test_all_105_records_load_without_error():
    ids = list_record_ids()
    assert len(ids) == 105
    for record_id in ids:
        record = load_record(record_id)
        assert record.signal.shape[1] == 2
        assert record.fs == 250
        assert len(record.fiducials) > 0
