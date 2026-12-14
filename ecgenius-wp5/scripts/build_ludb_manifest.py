"""Build the LUDB manifest CSV (committed; the raw dataset itself is gitignored).

Usage:
    python scripts/build_ludb_manifest.py [--ludb-root PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgenius.datasets.ludb import DEFAULT_LUDB_ROOT, build_manifest  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "manifests" / "ludb_manifest.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ludb-root", type=Path, default=DEFAULT_LUDB_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rows = build_manifest(args.ludb_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
