"""Frozen patient-level train/val/test split for LUDB.

LUDB has one record per patient (200 records, 200 patients), so a
record-level split is already patient-level — but we still build and freeze
it the same way every dataset's split will be built, and check it the same
way (`assert_no_leakage`), so later datasets with repeat patients drop into
the same convention without a rewrite.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from ecgenius.datasets.ludb import DEFAULT_LUDB_ROOT, list_record_ids

DEFAULT_SPLIT_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "splits" / "ludb_v1.json"
)


def build_split(
    record_ids: list[str] | None = None,
    ludb_root: Path | str = DEFAULT_LUDB_ROOT,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict:
    """Deterministic train/val/test split over LUDB record (= patient) ids."""
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")

    ids = sorted(record_ids if record_ids is not None else list_record_ids(ludb_root))
    rng = random.Random(seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = round(n * ratios[0])
    n_val = round(n * ratios[1])

    split = {
        "dataset": "ludb",
        "version": "v1",
        "seed": seed,
        "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train : n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val :]),
    }
    split["sha256"] = _hash_split(split)
    return split


def _hash_split(split: dict) -> str:
    payload = json.dumps(
        {"train": split["train"], "val": split["val"], "test": split["test"]},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def assert_no_leakage(split: dict) -> None:
    """Raise if any id appears in more than one partition."""
    parts = {name: set(split[name]) for name in ("train", "val", "test")}
    overlap_tv = parts["train"] & parts["val"]
    overlap_tt = parts["train"] & parts["test"]
    overlap_vt = parts["val"] & parts["test"]
    if overlap_tv or overlap_tt or overlap_vt:
        raise AssertionError(
            f"split leakage: train&val={overlap_tv}, train&test={overlap_tt}, "
            f"val&test={overlap_vt}"
        )


def save_split(split: dict, out_path: Path | str = DEFAULT_SPLIT_PATH) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
        f.write("\n")


def load_split(path: Path | str = DEFAULT_SPLIT_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        split = json.load(f)
    if split.get("sha256") != _hash_split(split):
        raise ValueError(f"split file {path} has been edited without updating its sha256")
    return split


if __name__ == "__main__":
    s = build_split()
    assert_no_leakage(s)
    save_split(s)
    print(f"train={len(s['train'])} val={len(s['val'])} test={len(s['test'])} sha256={s['sha256'][:12]}")
