import pytest

from ecgenius.measure.qtc_formulas import qtc_bazett, qtc_fridericia


@pytest.mark.parametrize("formula", [qtc_bazett, qtc_fridericia])
def test_qtc_is_identity_at_60_bpm(formula):
    # RR = 1000 ms (HR 60 bpm) is the reference rate both formulas are
    # normalized to -- this is what makes them corrections, not guesses.
    assert formula(400.0, 1000.0) == pytest.approx(400.0)
    assert formula(350.0, 1000.0) == pytest.approx(350.0)


@pytest.mark.parametrize("formula", [qtc_bazett, qtc_fridericia])
def test_qtc_increases_as_heart_rate_increases(formula):
    # Faster heart rate (shorter RR) -> QTc correction pushes the value up,
    # since the raw QT shrinks with HR but isn't "really" shorter physiologically.
    slow = formula(350.0, 1000.0)  # HR 60
    fast = formula(350.0, 500.0)   # HR 120
    assert fast > slow


def test_qtc_bazett_matches_known_value_at_75bpm():
    # RR = 800 ms (HR 75): QTc = QT / sqrt(0.8) = QT * 1.11803...
    assert qtc_bazett(400.0, 800.0) == pytest.approx(400.0 / (0.8 ** 0.5), rel=1e-9)


def test_qtc_fridericia_matches_known_value_at_75bpm():
    # RR = 800 ms (HR 75): QTc = QT / 0.8^(1/3) = QT * 1.07722...
    assert qtc_fridericia(400.0, 800.0) == pytest.approx(400.0 / (0.8 ** (1 / 3)), rel=1e-9)


def test_bazett_overcorrects_relative_to_fridericia_above_60bpm():
    # The well-known clinical caveat this project's docs flag explicitly:
    # Bazett over-corrects at high heart rate relative to Fridericia.
    qt, rr_fast = 350.0, 500.0  # HR 120
    assert qtc_bazett(qt, rr_fast) > qtc_fridericia(qt, rr_fast)


@pytest.mark.parametrize("formula", [qtc_bazett, qtc_fridericia])
def test_qtc_rejects_nonpositive_rr(formula):
    with pytest.raises(ValueError):
        formula(400.0, 0.0)
    with pytest.raises(ValueError):
        formula(400.0, -500.0)
