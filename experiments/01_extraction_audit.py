
"""CARDIO: Full extraction audit across DS1 and DS2."""

from collections import Counter

import numpy as np

from config import DS1_RECORDS, DS2_RECORDS
from src.extraction import extract_record


def audit_split(name, record_ids):
    print(f"\n{'=' * 65}")
    print(f"{name} — RECORD-WISE EXTRACTION AUDIT")
    print("=" * 65)

    class_counts = Counter()
    record_counts = {}
    total_windows = 0
    total_boundary_skips = Counter()
    rr_values = []

    for record_id in record_ids:
        result = extract_record(record_id)
        counts = Counter(result["y"].tolist())

        class_counts.update(counts)
        record_counts[record_id] = len(result["y"])
        total_windows += len(result["y"])
        total_boundary_skips.update(result["skipped_boundary"])

        finite_rr = result["rr_seconds"][
            np.isfinite(result["rr_seconds"])
        ]
        rr_values.extend(finite_rr.tolist())

        print(
            f"{record_id}: windows={len(result['y'])}, "
            f"classes={dict(sorted(counts.items()))}, "
            f"boundary_skips={result['skipped_boundary']}"
        )

    print("\nSummary")
    print("-" * 65)
    print(f"Records inspected: {len(record_ids)}")
    print(f"Total windows: {total_windows}")
    print(f"Class counts: {dict(sorted(class_counts.items()))}")
    print(f"Boundary skips: {dict(total_boundary_skips)}")
    print(f"Records with zero windows: "
          f"{[r for r, n in record_counts.items() if n == 0]}")

    if rr_values:
        rr = np.asarray(rr_values)
        print(f"Finite RR values: {len(rr)}")
        print(f"RR min/max (s): {rr.min():.4f} / {rr.max():.4f}")

    return class_counts, record_counts


def main():
    ds1_counts, ds1_records = audit_split("DS1", DS1_RECORDS)
    ds2_counts, ds2_records = audit_split("DS2", DS2_RECORDS)

    print(f"\n{'=' * 65}")
    print("FINAL AUDIT CHECKS")
    print("=" * 65)

    overlap = set(DS1_RECORDS) & set(DS2_RECORDS)
    print(f"DS1/DS2 record overlap: {sorted(overlap)}")
    print(f"DS1 record count: {len(ds1_records)}")
    print(f"DS2 record count: {len(ds2_records)}")
    print(f"DS1 class counts: {dict(sorted(ds1_counts.items()))}")
    print(f"DS2 class counts: {dict(sorted(ds2_counts.items()))}")

    if overlap:
        raise RuntimeError("DS1 and DS2 share records; stop before training.")

    if len(ds1_records) != 22 or len(ds2_records) != 22:
        raise RuntimeError("Unexpected record count in DS1 or DS2.")

    print("\nAudit finished. No dataset files were saved or modified.")


if __name__ == "__main__":
    main()