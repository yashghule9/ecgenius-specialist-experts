import pytest

from ecgenius.splits.ludb_splits import assert_no_leakage, build_split

IDS = [str(i) for i in range(1, 201)]


def test_build_split_covers_every_id_exactly_once():
    split = build_split(record_ids=IDS, seed=42)
    all_ids = split["train"] + split["val"] + split["test"]
    assert sorted(all_ids) == sorted(IDS)
    assert len(all_ids) == len(set(all_ids))


def test_build_split_is_deterministic_for_a_given_seed():
    a = build_split(record_ids=IDS, seed=42)
    b = build_split(record_ids=IDS, seed=42)
    assert a["train"] == b["train"]
    assert a["val"] == b["val"]
    assert a["test"] == b["test"]
    assert a["sha256"] == b["sha256"]


def test_build_split_differs_across_seeds():
    a = build_split(record_ids=IDS, seed=42)
    b = build_split(record_ids=IDS, seed=7)
    assert a["train"] != b["train"]


def test_assert_no_leakage_passes_on_a_clean_split():
    split = build_split(record_ids=IDS, seed=42)
    assert_no_leakage(split)  # should not raise


def test_assert_no_leakage_catches_overlap():
    split = build_split(record_ids=IDS, seed=42)
    split["val"].append(split["train"][0])
    with pytest.raises(AssertionError):
        assert_no_leakage(split)


def test_build_split_rejects_bad_ratios():
    with pytest.raises(ValueError):
        build_split(record_ids=IDS, ratios=(0.5, 0.5, 0.5))
