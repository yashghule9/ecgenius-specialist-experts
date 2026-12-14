"""Torch `Dataset` wrapping LUDB into (preprocessed 12-lead signal, per-lead mask) pairs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ecgenius.datasets.ludb import DEFAULT_LUDB_ROOT, LEADS, load_record
from ecgenius.measure.mask_codec import events_to_mask
from ecgenius.measure.preprocessing import preprocess


def _load_processed_record(record_id: str, ludb_root: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """One record's preprocessed signal (n_leads, L) and per-lead mask (n_leads, L)."""
    record = load_record(record_id, ludb_root)
    processed, _ = preprocess(record.signal, fs_in=record.fs, fs_out=None, normalize=True)
    signal = np.ascontiguousarray(processed.T).astype(np.float32)  # (n_leads, L)

    length = record.signal.shape[0]
    mask = np.stack([events_to_mask(record.fiducials[lead], length) for lead in LEADS], axis=0)
    return signal, mask


class LudbSegmentationDataset(Dataset):
    """One item = one LUDB record: signal (n_leads, L) float32, mask (n_leads, L) int64.

    Preprocesses and builds every record's tensors once, in `__init__`, and
    keeps them in memory -- LUDB is only 200 records, so this comfortably
    fits in RAM and avoids re-reading + re-filtering from disk on every
    `__getitem__` call, every epoch, which otherwise dominates training time
    and leaves the GPU idle between batches.
    """

    def __init__(self, record_ids: list[str], ludb_root: Path | str = DEFAULT_LUDB_ROOT):
        self.record_ids = list(record_ids)
        self.ludb_root = ludb_root
        self._items = [
            tuple(torch.from_numpy(x) for x in _load_processed_record(rid, ludb_root))
            for rid in self.record_ids
        ]

    def __len__(self) -> int:
        return len(self.record_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._items[index]


class LudbSingleLeadSegmentationDataset(Dataset):
    """Each LUDB record's 12 independently-annotated leads become 12 separate
    single-lead training examples (140 train records -> 1,680 items), since
    LUDB's expert labelled every lead on its own. Multiplies effective
    training data 12x with no new data collection -- each record is still
    only read from disk once.

    Item: signal (1, L) float32, mask (1, L) int64.
    """

    def __init__(self, record_ids: list[str], ludb_root: Path | str = DEFAULT_LUDB_ROOT):
        self.ludb_root = ludb_root
        self._items: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.index: list[tuple[str, str]] = []  # (record_id, lead) per item

        for record_id in record_ids:
            signal, mask = _load_processed_record(record_id, ludb_root)
            for lead_idx, lead in enumerate(LEADS):
                self._items.append(
                    (
                        torch.from_numpy(signal[lead_idx : lead_idx + 1]),
                        torch.from_numpy(mask[lead_idx : lead_idx + 1]),
                    )
                )
                self.index.append((record_id, lead))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._items[index]
