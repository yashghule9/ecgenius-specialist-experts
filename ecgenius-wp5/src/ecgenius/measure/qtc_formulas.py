"""QTc correction formulas: QT corrected for heart rate.

Bazett over-corrects at high heart rate; Fridericia is generally considered
more accurate across a wider heart-rate range but Bazett remains the most
commonly reported clinically. Both are provided -- per the project's own
research plan, this project reports QTc *agreement* across formulas rather
than picking one as "the" answer.

Both formulas are identities at RR = 1000 ms (HR = 60 bpm) by construction:
that's what makes them "corrections" rather than arbitrary rescalings, and is
the main thing their unit tests check independently of the formula itself.
"""

from __future__ import annotations


def _rr_seconds(rr_ms: float) -> float:
    if rr_ms <= 0:
        raise ValueError(f"rr_ms must be positive, got {rr_ms}")
    return rr_ms / 1000.0


def qtc_bazett(qt_ms: float, rr_ms: float) -> float:
    """QTc = QT / sqrt(RR_seconds)."""
    return qt_ms / (_rr_seconds(rr_ms) ** 0.5)


def qtc_fridericia(qt_ms: float, rr_ms: float) -> float:
    """QTc = QT / RR_seconds^(1/3)."""
    return qt_ms / (_rr_seconds(rr_ms) ** (1.0 / 3.0))
