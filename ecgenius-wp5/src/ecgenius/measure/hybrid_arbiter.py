"""Combine the classical delineator and the ResUNet into one output with a
real per-event confidence, instead of picking one "winner" method.

The project's own benchmark says neither method is uniformly better:
classical is sharper when it finds a wave (QRS ~2.4ms, P ~5ms boundary
error); the ResUNet almost never misses one (97-100% sensitivity across
P/QRS/T). So this module trusts each one where it's actually strong:

  - Both detect the same wave (within `agreement_tolerance_ms`): trust,
    use classical's boundaries (it's the more precise one), high confidence.
  - Only the ResUNet detects it: accept if its own softmax confidence over
    the predicted span clears a threshold, and tighten the peak by snapping
    to the nearest genuine local extremum in the raw signal (the ResUNet's
    Dice-trained mask tends to smear boundaries, so a blind whole-span argmax
    can land away from the true peak -- see docs/05_5G_explainer.pdf's
    worked example).
  - Only classical detects it: always keep for QRS (classical's QRS
    sensitivity is 1.0 and its error is the smallest of any method here);
    for P/T, gate by local signal-to-noise so a baseline-noise false
    positive the ResUNet correctly ignored doesn't sneak through.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ecgenius.eval.delineation_metrics import match_events
from ecgenius.measure.fiducials import WAVES, WaveEvent
from ecgenius.measure.physiological_postprocess import enforce_physiological_constraints

_CLASS_IDS = {"P": 1, "QRS": 2, "T": 3}


@dataclass(frozen=True)
class ArbitratedEvent:
    event: WaveEvent
    confidence: float
    source: str  # "agreement" | "resunet_only" | "classical_only_trusted" | "classical_only_gated"


def _event_confidence(event: WaveEvent, probs: np.ndarray, class_id: int) -> float:
    """Mean softmax probability of the winning class over the event's span."""
    if event.onset is not None and event.offset is not None:
        span = probs[class_id, event.onset : event.offset + 1]
        if span.size:
            return float(span.mean())
    return float(probs[class_id, event.peak])


def _snap_to_local_extremum(signal: np.ndarray, onset: int, offset: int) -> int:
    """Refine a peak to the nearest genuine turning point (derivative sign
    change) within [onset, offset], instead of a blind whole-span argmax
    that can drift when the predicted span is wider than the true wave."""
    segment = signal[onset : offset + 1]
    if len(segment) < 3:
        return onset + int(np.argmax(np.abs(segment)))
    derivative = np.diff(segment)
    turning_points = np.where(np.diff(np.sign(derivative)) != 0)[0] + 1
    if len(turning_points) == 0:
        return onset + int(np.argmax(np.abs(segment)))
    amplitudes = np.abs(segment[turning_points])
    return onset + int(turning_points[np.argmax(amplitudes)])


def _local_noise_std(signal: np.ndarray, onset: int, fs: float, baseline_window_ms: float) -> float:
    """Std of the signal just before `onset`, as a rough local noise floor.

    Assumes that window is mostly isoelectric baseline -- true whenever the
    previous wave has already ended, which `enforce_physiological_constraints`
    has generally ensured by the time this runs.
    """
    window = max(5, int(baseline_window_ms / 1000.0 * fs))
    baseline = signal[max(0, onset - window) : onset]
    if len(baseline) < 3:
        return float("inf")  # not enough context to judge; don't block on it
    return float(np.std(baseline))


def arbitrate_wave_type(
    classical_events: list[WaveEvent],
    resunet_events: list[WaveEvent],
    wave: str,
    fs: float,
    resunet_probs: np.ndarray | None = None,
    signal: np.ndarray | None = None,
    agreement_tolerance_ms: float = 45.0,
    resunet_confidence_threshold: float = 0.6,
    snr_threshold: float = 2.0,
    baseline_window_ms: float = 80.0,
) -> list[ArbitratedEvent]:
    class_id = _CLASS_IDS[wave]
    # `match_events(preds, gts, ...)` pairs every `gts` entry with its nearest
    # unused `preds` entry (or None), then appends leftover `preds` as
    # (pred, None). Used here as peer matching, not truth-vs-prediction: every
    # classical_events entry gets a slot (matched resunet event or None), and
    # leftover resunet_events entries become the "resunet-only" slots.
    pairs = match_events(resunet_events, classical_events, fs=fs, tolerance_ms=agreement_tolerance_ms)

    out: list[ArbitratedEvent] = []
    for resunet_ev, classical_ev in pairs:
        if resunet_ev is not None and classical_ev is not None:
            out.append(ArbitratedEvent(classical_ev, confidence=0.9, source="agreement"))

        elif classical_ev is None:  # resunet-only
            confidence = (
                _event_confidence(resunet_ev, resunet_probs, class_id)
                if resunet_probs is not None
                else 0.5
            )
            if confidence >= resunet_confidence_threshold:
                event = resunet_ev
                if signal is not None and event.onset is not None and event.offset is not None:
                    peak = _snap_to_local_extremum(signal, event.onset, event.offset)
                    event = WaveEvent(event.wave, event.onset, peak, event.offset)
                out.append(ArbitratedEvent(event, confidence=confidence, source="resunet_only"))

        else:  # resunet_ev is None -- classical-only
            if wave == "QRS":
                out.append(ArbitratedEvent(classical_ev, confidence=0.85, source="classical_only_trusted"))
            else:
                passes = True
                if signal is not None and classical_ev.onset is not None:
                    noise_std = _local_noise_std(signal, classical_ev.onset, fs, baseline_window_ms)
                    amplitude = abs(signal[classical_ev.peak])
                    passes = (amplitude / (noise_std + 1e-8)) > snr_threshold
                if passes:
                    out.append(ArbitratedEvent(classical_ev, confidence=0.5, source="classical_only_gated"))

    return out


def arbitrate(
    classical_events: list[WaveEvent],
    resunet_events: list[WaveEvent],
    fs: float,
    resunet_probs: np.ndarray | None = None,
    signal: np.ndarray | None = None,
    **kwargs,
) -> list[ArbitratedEvent]:
    """Arbitrate all three wave types; see `arbitrate_wave_type` for the rules."""
    results: list[ArbitratedEvent] = []
    for wave in WAVES:
        classical_w = [e for e in classical_events if e.wave == wave]
        resunet_w = [e for e in resunet_events if e.wave == wave]
        results.extend(
            arbitrate_wave_type(classical_w, resunet_w, wave, fs, resunet_probs, signal, **kwargs)
        )
    results.sort(key=lambda ae: ae.event.peak)
    return results


def clean_arbitrated_events(
    arbitrated: list[ArbitratedEvent], fs: float, signal: np.ndarray | None = None, **kwargs
) -> list[ArbitratedEvent]:
    """Re-apply physiological constraints to the arbiter's own combined output.

    `arbitrate` unions three sources (agreement / ResUNet-only / classical-only);
    each *input* method's own events were already cleaned, but the union itself
    can still contain near-duplicate detections -- e.g. an "agreement" QRS and a
    separate "classical-only" QRS 40 ms apart that neither side's own refractory
    filter caught because they came from different sources. Fiducial-level
    scoring (nearest-match sensitivity/error) doesn't penalize this, so it went
    unnoticed there; it corrupts beat-counted measurements (RR, and anything
    derived from RR) badly, since every extra "beat" throws off which QRS pairs
    with which P/T and how many beats a record is assumed to have.
    """
    by_event = {ae.event: ae for ae in arbitrated}
    cleaned_events = enforce_physiological_constraints(
        [ae.event for ae in arbitrated], fs=fs, signal=signal, **kwargs
    )
    return [by_event[event] for event in cleaned_events]
