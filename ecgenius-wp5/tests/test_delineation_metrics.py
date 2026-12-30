import pytest

from ecgenius.eval.delineation_metrics import aggregate_reports, match_events, score_record
from ecgenius.measure.fiducials import WaveEvent

FS = 500.0


def _qrs(peak, half_width=10):
    return WaveEvent(wave="QRS", onset=peak - half_width, peak=peak, offset=peak + half_width)


def test_match_events_matches_within_tolerance_and_leaves_rest_unmatched():
    gts = [_qrs(100), _qrs(600), _qrs(1100)]
    preds = [_qrs(105), _qrs(595), _qrs(2000)]  # 2000 has no nearby gt; 1100 has no nearby pred

    matches = match_events(preds, gts, fs=FS, tolerance_ms=100.0)

    matched_pairs = [(p, g) for p, g in matches if p is not None and g is not None]
    missed = [(p, g) for p, g in matches if p is None]
    spurious = [(p, g) for p, g in matches if g is None]

    assert len(matched_pairs) == 2
    assert len(missed) == 1 and missed[0][1].peak == 1100
    assert len(spurious) == 1 and spurious[0][0].peak == 2000


def test_match_events_respects_tolerance_boundary():
    gt = [_qrs(100)]
    just_inside = [_qrs(100 + 49)]  # 49 samples = 98 ms < 100 ms tolerance
    just_outside = [_qrs(100 + 51)]  # 51 samples = 102 ms > 100 ms tolerance

    matches_in = match_events(just_inside, gt, fs=FS, tolerance_ms=100.0)
    matches_out = match_events(just_outside, gt, fs=FS, tolerance_ms=100.0)

    assert all(p is not None and g is not None for p, g in matches_in)
    assert any(p is None for p, g in matches_out)


def test_score_record_computes_expected_ms_errors():
    gts = [_qrs(100), _qrs(600)]
    preds = [_qrs(105), _qrs(595)]  # both 5 samples = 10 ms off, onset/offset too (same shift)

    report = score_record(preds, gts, fs=FS)
    qrs = report["QRS"]

    assert qrs["n_gt"] == 2
    assert qrs["n_pred"] == 2
    assert qrs["n_matched"] == 2
    assert qrs["sensitivity"] == pytest.approx(1.0)
    assert qrs["peak"]["mean_abs_ms"] == pytest.approx(10.0)
    assert qrs["onset"]["mean_abs_ms"] == pytest.approx(10.0)
    assert qrs["offset"]["mean_abs_ms"] == pytest.approx(10.0)

    # P and T have no events at all in this synthetic record -> no matches, no stats
    assert report["P"]["n_gt"] == 0
    assert report["P"]["peak"] is None


def test_precision_penalizes_extra_unmatched_predictions():
    # Sensitivity alone can't see over-detection: every gt is matched (sensitivity
    # 1.0), but one extra spurious prediction makes precision < 1.
    gts = [_qrs(100), _qrs(600)]
    preds = [_qrs(100), _qrs(600), _qrs(350)]  # 350 has no matching gt, but is inside the annotated region

    qrs = score_record(preds, gts, fs=FS)["QRS"]
    assert qrs["sensitivity"] == pytest.approx(1.0)
    assert qrs["precision"] == pytest.approx(2 / 3)


def test_precision_ignores_predictions_outside_the_annotated_region():
    # LUDB only annotates waves fully inside a safe window, not right up to
    # the signal edge -- a prediction out there isn't a real false positive.
    gts = [_qrs(600), _qrs(1100)]  # annotated region: [590, 1110]
    preds = [_qrs(600), _qrs(1100), _qrs(50)]  # 50 is a real detection, just outside the region

    qrs = score_record(preds, gts, fs=FS)["QRS"]
    assert qrs["n_pred"] == 2
    assert qrs["precision"] == pytest.approx(1.0)

    qrs_unrestricted = score_record(preds, gts, fs=FS, restrict_to_annotated_region=False)["QRS"]
    assert qrs_unrestricted["n_pred"] == 3
    assert qrs_unrestricted["precision"] == pytest.approx(2 / 3)


def test_aggregate_reports_pools_counts_and_weights_means_by_match_count():
    gts_a = [_qrs(100)]
    preds_a = [_qrs(110)]  # 10 samples = 20 ms off
    gts_b = [_qrs(100), _qrs(600)]
    preds_b = [_qrs(105), _qrs(595)]  # 5 samples = 10 ms off, x2 matches

    report_a = score_record(preds_a, gts_a, fs=FS)
    report_b = score_record(preds_b, gts_b, fs=FS)
    aggregated = aggregate_reports([report_a, report_b])

    qrs = aggregated["QRS"]
    assert qrs["n_gt"] == 3
    assert qrs["n_pred"] == 3
    assert qrs["n_matched"] == 3
    assert qrs["precision"] == pytest.approx(1.0)
    # weighted by match count: (1*20 + 2*10) / 3 ms
    assert qrs["peak"]["mean_abs_ms"] == pytest.approx((1 * 20.0 + 2 * 10.0) / 3)
    assert qrs["peak"]["n_total"] == 3
