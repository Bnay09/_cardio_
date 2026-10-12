
"""CARDIO: Create fixed record-wise train/validation/test datasets."""

import numpy as np

from config import (
    DS1_RECORDS,
    DS2_RECORDS,
    DATASET_OUTPUT_DIR,
)
from src.extraction import extract_records


# Fixed validation records selected from DS1 before model training.
VALIDATION_RECORDS = ["201", "203", "209", "223"]


def save_split(name, data, mask=None):
    """Save arrays and metadata without balancing or normalization."""
    if mask is None:
        mask = np.ones(len(data["y"]), dtype=bool)

    output_path = DATASET_OUTPUT_DIR / f"{name}.npz"
    np.savez_compressed(
        output_path,
        X=data["X"][mask],
        y=data["y"][mask],
        record_id=data["record_id"][mask],
        sample_index=data["sample_index"][mask],
        rr_seconds=data["rr_seconds"][mask],
    )
    print(f"Saved {name}: {int(mask.sum())} beats -> {output_path}")


def print_counts(name, labels):
    values, counts = np.unique(labels, return_counts=True)
    print(f"{name} class counts: {dict(zip(values.tolist(), counts.tolist()))}")


def main():
    DATASET_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ds1_set = set(DS1_RECORDS)
    ds2_set = set(DS2_RECORDS)
    validation_set = set(VALIDATION_RECORDS)

    if not validation_set.issubset(ds1_set):
        raise ValueError("Every validation record must belong to DS1.")

    if validation_set & ds2_set:
        raise ValueError("Validation records overlap with DS2.")

    training_records = [
        record for record in DS1_RECORDS
        if record not in validation_set
    ]

    if set(training_records) & validation_set:
        raise RuntimeError("Training and validation records overlap.")

    if set(training_records) & ds2_set:
        raise RuntimeError("Training and test records overlap.")

    print("Extracting DS1 records...")
    ds1 = extract_records(DS1_RECORDS)

    train_mask = np.isin(ds1["record_id"], training_records)
    val_mask = np.isin(ds1["record_id"], VALIDATION_RECORDS)

    print("\nExtracting DS2 records...")
    ds2 = extract_records(DS2_RECORDS)

    print("\nSaving record-wise splits...")
    save_split("train_raw", ds1, train_mask)
    save_split("validation_raw", ds1, val_mask)
    save_split("test_raw", ds2)

    print("\nRecord-wise split summary")
    print("-" * 60)
    print(f"Training records ({len(training_records)}): {training_records}")
    print(f"Validation records ({len(VALIDATION_RECORDS)}): {VALIDATION_RECORDS}")
    print(f"Test records ({len(DS2_RECORDS)}): {DS2_RECORDS}")

    print_counts("Training", ds1["y"][train_mask])
    print_counts("Validation", ds1["y"][val_mask])
    print_counts("Test", ds2["y"])

    # Verify record separation using the actual extracted metadata.
    train_ids = set(ds1["record_id"][train_mask])
    val_ids = set(ds1["record_id"][val_mask])
    test_ids = set(ds2["record_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    print("\nPASS: no record overlap between train, validation, and test.")
    print("No class balancing or normalization has been applied.")


if __name__ == "__main__":
    main()