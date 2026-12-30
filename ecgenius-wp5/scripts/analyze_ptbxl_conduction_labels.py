"""Phase 3 of docs/07_5C_spec.md: positive counts per class per split for the
PTB-XL conduction labels (1AVB, LBBB, RBBB), before any training starts.

Reports, for each class and each split (train=folds 1-8, val=fold 9,
test=fold 10): record counts and unique-patient counts, under both the main
likelihood policy (code present, any likelihood) and the sensitivity policy
(excludes likelihood-0 positives), the human-validated subset, the
ILBBB/IRBBB "kept as negative but tracked" counts, and paced-record counts
(pacemaker column OR SCP code PACE).

Usage:
    python scripts/analyze_ptbxl_conduction_labels.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgenius.datasets.ptbxl import DEFAULT_PTBXL_ROOT, TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, load_database  # noqa: E402

TARGETS = {"1AVB": "1AVB", "LBBB": "CLBBB", "RBBB": "CRBBB"}
EXCLUDED_TRACKED = {"LBBB": "ILBBB", "RBBB": "IRBBB"}


def is_paced(row) -> bool:
    pacemaker_text = row["pacemaker"]
    has_text = isinstance(pacemaker_text, str) and pacemaker_text.strip() not in ("", "nan")
    has_code = "PACE" in row["scp_codes"]
    return bool(has_text or has_code)


def main() -> None:
    db = load_database()
    db["is_paced"] = db.apply(is_paced, axis=1)

    splits = {
        "train": db[db["strat_fold"].isin(TRAIN_FOLDS)],
        "val": db[db["strat_fold"] == VAL_FOLD],
        "test": db[db["strat_fold"] == TEST_FOLD],
    }

    print(f"PTB-XL root: {DEFAULT_PTBXL_ROOT}")
    print(f"Total records: {len(db)}, unique patients: {db['patient_id'].nunique()}")
    for split_name, split_df in splits.items():
        print(f"  {split_name}: {len(split_df)} records, {split_df['patient_id'].nunique()} patients, "
              f"{int(split_df['is_paced'].sum())} paced records")

    for class_name, scp_code in TARGETS.items():
        print(f"\n=== {class_name} (SCP code {scp_code!r}) ===")
        for split_name, split_df in splits.items():
            has_code = split_df["scp_codes"].apply(lambda d: scp_code in d)
            main_pos = split_df[has_code]
            likelihood_nonzero = split_df[has_code & split_df["scp_codes"].apply(lambda d: d.get(scp_code, 0) != 0)]
            human_validated_pos = main_pos[main_pos["validated_by_human"]]
            paced_pos = main_pos[main_pos["is_paced"]]
            main_pos_no_paced = main_pos[~main_pos["is_paced"]]

            print(f"  [{split_name}] n_records={len(split_df)}")
            print(f"    main analysis (any likelihood):   {len(main_pos):5d} records, "
                  f"{main_pos['patient_id'].nunique():5d} patients")
            print(f"    sensitivity (likelihood != 0):    {len(likelihood_nonzero):5d} records, "
                  f"{likelihood_nonzero['patient_id'].nunique():5d} patients")
            print(f"    human-validated subset of above:  {len(human_validated_pos):5d} records, "
                  f"{human_validated_pos['patient_id'].nunique():5d} patients")
            print(f"    of main-analysis positives, paced: {len(paced_pos):5d} records "
                  f"(main analysis excluding paced: {len(main_pos_no_paced)} records)")

            excluded_code = EXCLUDED_TRACKED.get(class_name)
            if excluded_code:
                has_excluded = split_df["scp_codes"].apply(lambda d: excluded_code in d)
                excluded_rows = split_df[has_excluded & ~has_code]  # kept as negative for the complete class
                print(f"    {excluded_code} records (kept negative for {class_name}, tracked): "
                      f"{len(excluded_rows):5d} records, {excluded_rows['patient_id'].nunique():5d} patients "
                      f"-- false-positive rate on these comes once a model/rule exists (Phase 4+), not here")


if __name__ == "__main__":
    main()
