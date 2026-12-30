"""Shared fiducial types, used for both expert-annotated and predicted waves.

Keeping one `WaveEvent` type for both ground truth (`ecgenius.datasets.ludb`) and
predictions (`ecgenius.measure.classical_delineator`, later the ResUNet) is what
lets `ecgenius.eval.delineation_metrics` compare them directly.
"""

from __future__ import annotations

from dataclasses import dataclass

WAVES: tuple[str, ...] = ("P", "QRS", "T")


@dataclass(frozen=True)
class WaveEvent:
    """One delineated wave on one lead."""

    wave: str  # "P", "QRS", or "T"
    onset: int | None  # sample index, None if unknown/clipped
    peak: int
    offset: int | None


@dataclass(frozen=True)
class ArbitratedEvent:
    """A `WaveEvent` plus the confidence/source `measurement_engine` needs,
    regardless of which delineator actually produced it."""

    event: WaveEvent
    confidence: float
    source: str
