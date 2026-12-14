import warnings

import pytest

from ecgenius.datasets.ludb import DEFAULT_LUDB_ROOT, load_record
from ecgenius.measure.classical_delineator import delineate_lead
from ecgenius.measure.preprocessing import bandpass_filter

pytestmark = pytest.mark.skipif(
    not DEFAULT_LUDB_ROOT.exists(),
    reason=f"LUDB not found at {DEFAULT_LUDB_ROOT}; copy your download there to run these tests",
)


def test_delineate_lead_returns_plausible_well_formed_events():
    record = load_record("1")
    lead_idx = record.leads.index("ii")
    signal = bandpass_filter(record.signal[:, lead_idx : lead_idx + 1], fs=record.fs)[:, 0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        events = delineate_lead(signal, fs=record.fs)

    assert len(events) > 0
    peaks = [e.peak for e in events]
    assert peaks == sorted(peaks)
    for e in events:
        assert e.wave in {"P", "QRS", "T"}
        if e.onset is not None:
            assert e.onset <= e.peak
        if e.offset is not None:
            assert e.peak <= e.offset

    n_qrs_pred = sum(1 for e in events if e.wave == "QRS")
    n_qrs_gt = sum(1 for e in record.fiducials["ii"] if e.wave == "QRS")
    assert abs(n_qrs_pred - n_qrs_gt) <= 3  # same ballpark beat count, not an exact match
