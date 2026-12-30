"""Limb-lead identity sanity check, reusable across any 12-lead loader.

Einthoven's law (III = II - I) and Goldberger's (aVR/aVL/aVF from I/II/III)
are exact circuit identities for a correctly wired/derived limb-lead system.
The first version of this check used LUDB's wfdb `p_signal` (physical "mV")
and saw 30-70% residuals, including 9/200 records that looked outright
broken -- this looked like real device/data-quality noise but wasn't: LUDB's
per-lead `adc_gain` equals that lead's own peak-to-peak digital range in
every record (confirmed exactly, 360/360 lead-records sampled), not a true
calibration constant, so dividing by it destroys the identity. On the raw
digital counts (what `ludb.load_record` now returns), Einthoven holds
*exactly* and Goldberger holds within 0.5-count integer rounding on all
200/200 LUDB records -- there is no real LUDB lead-order/calibration issue.
This module stays a loose-but-tight smoke test (not bit-exact) so it still
tolerates genuine filter/measurement noise on any future loader whose
amplitudes really are independently-calibrated physical units.
"""
from __future__ import annotations

import numpy as np

# How far a per-record median ratio is allowed to drift from 1.0 before it's
# treated as a real lead problem. Tight: on correctly-scaled limb leads the
# identity should hold almost exactly (see module docstring).
RATIO_LO = 0.9
RATIO_HI = 1.1


def _ratio(numerator: np.ndarray, target: np.ndarray) -> float | None:
    # Relative (not fixed-mV) threshold: restricts the comparison to
    # QRS-dominated samples regardless of a record's own voltage scale --
    # a fixed mV cutoff let noise-dominated near-threshold samples swing the
    # median on at least one record (41) before this was tightened.
    min_abs = max(0.1, 0.5 * float(np.sqrt(np.mean(target**2))))
    mask = np.abs(target) > min_abs
    if mask.sum() < 10:
        return None
    return float(np.median(numerator[mask] / target[mask]))


def limb_lead_ratios(signal_by_lead: dict[str, np.ndarray]) -> dict[str, float | None]:
    """Median ratio of each derived limb lead to its textbook identity, e.g.
    `III / (II - I)`. Each target already has the correct sign baked in (e.g.
    aVR's is `-(I + II) / 2`), so a ratio near +1.0 means the identity holds;
    see the module docstring for how loose "near" is in practice."""
    I, II, III = signal_by_lead["i"], signal_by_lead["ii"], signal_by_lead["iii"]
    aVR, aVL, aVF = signal_by_lead["avr"], signal_by_lead["avl"], signal_by_lead["avf"]
    return {
        "iii_vs_ii_minus_i": _ratio(III, II - I),
        "avr_vs_minus_half_i_plus_ii": _ratio(aVR, -(I + II) / 2.0),
        "avl_vs_half_i_minus_iii": _ratio(aVL, (I - III) / 2.0),
        "avf_vs_half_ii_plus_iii": _ratio(aVF, (II + III) / 2.0),
    }


def assert_limb_leads_consistent(signal_by_lead: dict[str, np.ndarray], record_id: str = "") -> None:
    """Smoke-check only -- see module docstring. Raises with the offending
    ratio(s) named, rather than a bare assert, so a real failure is
    diagnosable without rerunning under a debugger."""
    ratios = limb_lead_ratios(signal_by_lead)
    bad = {}
    for name, ratio in ratios.items():
        if ratio is None:
            continue
        # Each target in limb_lead_ratios() already has the correct sign baked
        # in (e.g. aVR's target is -(I+II)/2), so a correct ratio is always
        # near +1, never -1.
        if ratio < RATIO_LO or ratio > RATIO_HI:
            bad[name] = ratio
    if bad:
        raise AssertionError(f"record {record_id!r}: limb-lead identity ratio(s) out of range: {bad}")
