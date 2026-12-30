import pytest

from ecgenius.datasets.ludb import DEFAULT_LUDB_ROOT, iter_records
from ecgenius.datasets.lead_consistency import assert_limb_leads_consistent, limb_lead_ratios

pytestmark = pytest.mark.skipif(
    not DEFAULT_LUDB_ROOT.exists(),
    reason=f"LUDB not found at {DEFAULT_LUDB_ROOT}; copy your download there to run these tests",
)

def test_ludb_limb_leads_pass_the_identity_check_on_every_record():
    # On the raw digital counts ludb.load_record now returns, Einthoven and
    # Goldberger hold exactly/near-exactly on all 200/200 records (see
    # lead_consistency.py's docstring) -- no tolerated-failure allowance
    # needed, unlike the earlier (wrongly-scaled) version of this test.
    records = list(iter_records())
    failures = []
    for record in records:
        signal_by_lead = {lead: record.signal[:, i] for i, lead in enumerate(record.leads)}
        try:
            assert_limb_leads_consistent(signal_by_lead, record_id=record.record_id)
        except AssertionError:
            failures.append(record.record_id)
    assert not failures, f"{len(failures)}/{len(records)} records failed: {failures}"


def test_sign_flipped_lead_is_caught():
    record = next(iter_records())
    signal_by_lead = {lead: record.signal[:, i] for i, lead in enumerate(record.leads)}
    signal_by_lead["iii"] = -signal_by_lead["iii"]  # simulate a flipped/mislabeled lead
    with pytest.raises(AssertionError, match="iii_vs_ii_minus_i"):
        assert_limb_leads_consistent(signal_by_lead, record_id=record.record_id)


def test_limb_lead_ratios_reports_all_four_identities():
    record = next(iter_records())
    signal_by_lead = {lead: record.signal[:, i] for i, lead in enumerate(record.leads)}
    ratios = limb_lead_ratios(signal_by_lead)
    assert set(ratios) == {
        "iii_vs_ii_minus_i", "avr_vs_minus_half_i_plus_ii", "avl_vs_half_i_minus_iii", "avf_vs_half_ii_plus_iii",
    }
