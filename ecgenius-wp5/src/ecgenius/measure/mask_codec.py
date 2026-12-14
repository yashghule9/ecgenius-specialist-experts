"""Convert between `WaveEvent` lists and per-sample segmentation masks.

Both directions are needed: `events_to_mask` builds the ResUNet's training
targets from LUDB's expert `WaveEvent`s; `mask_to_events` turns the model's
predicted per-sample class mask back into `WaveEvent`s so it can be scored by
the same `ecgenius.eval.delineation_metrics` harness used for the classical
baseline.
"""

from __future__ import annotations

import numpy as np

from ecgenius.measure.fiducials import WaveEvent

BACKGROUND = 0
CLASS_IDS: dict[str, int] = {"P": 1, "QRS": 2, "T": 3}
WAVE_NAMES: dict[int, str] = {v: k for k, v in CLASS_IDS.items()}
N_CLASSES = len(CLASS_IDS) + 1  # + background


def events_to_mask(events: list[WaveEvent], length: int, fallback_half_width: int = 5) -> np.ndarray:
    """Per-sample class id (0=background, else `CLASS_IDS`) from onset/offset spans.

    An event missing onset or offset (clipped at a record boundary) is still
    given a small window around its peak, so it isn't dropped from the
    training target entirely.
    """
    mask = np.zeros(length, dtype=np.int64)
    for event in events:
        class_id = CLASS_IDS[event.wave]
        if event.onset is not None and event.offset is not None:
            onset, offset = max(0, event.onset), min(length - 1, event.offset)
        else:
            onset = max(0, event.peak - fallback_half_width)
            offset = min(length - 1, event.peak + fallback_half_width)
        mask[onset : offset + 1] = class_id
    return mask


def mask_to_events(mask: np.ndarray, signal: np.ndarray) -> list[WaveEvent]:
    """Decode a per-sample class mask into `WaveEvent`s.

    Each contiguous run of one non-background class becomes one event, with
    `onset`/`offset` the run's boundaries and `peak` the sample of largest
    absolute amplitude within it (the common choice for both an R peak and a
    P/T-wave extremum).
    """
    events: list[WaveEvent] = []
    length = len(mask)
    i = 0
    while i < length:
        class_id = int(mask[i])
        if class_id == BACKGROUND:
            i += 1
            continue
        j = i
        while j < length and mask[j] == class_id:
            j += 1
        onset, offset = i, j - 1
        peak = onset + int(np.argmax(np.abs(signal[onset : offset + 1])))
        events.append(WaveEvent(wave=WAVE_NAMES[class_id], onset=onset, peak=peak, offset=offset))
        i = j
    events.sort(key=lambda e: e.peak)
    return events
