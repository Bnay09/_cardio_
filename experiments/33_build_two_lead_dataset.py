from collections import Counter
from pathlib import Path

import numpy as np
import wfdb

from config import MITBIH_DIR, SAMPLING_RATE, PRE_SAMPLES, POST_SAMPLES
from config import DS1_RECORDS, DS2_RECORDS
from src.mapping import AAMI_MAPPING

OUT_DIR = Path("outputs/datasets/resnet18_mlii_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VALIDATION_RECORDS = {"201", "203", "209", "223"}
CLASS_TO_ID = {"N": 0, "S": 1, "V": 2}
WINDOW_SIZE = PRE_SAMPLES + POST_SAMPLES
REQUIRED_LEADS = ("MLII", "V1")

splits = {
    "train": [r for r in DS1_RECORDS if r not in VALIDATION_RECORDS],
    "validation": sorted(VALIDATION_RECORDS),
    "test": list(DS2_RECORDS),
}

def extract_two_lead_record(record_id):
    path = MITBIH_DIR / str(record_id)
    header = wfdb.rdheader(str(path))

    if not all(lead in header.sig_name for lead in REQUIRED_LEADS):
        print(f"  SKIP {record_id}: missing MLII or V1")
        return None

    record = wfdb.rdrecord(str(path))
    ann = wfdb.rdann(str(path), "atr")

    if record.fs != SAMPLING_RATE:
        raise ValueError(f"{record_id}: unexpected sampling rate {record.fs}")

    # Select channels by name, not by channel index.
    indices = [record.sig_name.index(lead) for lead in REQUIRED_LEADS]
    signals = record.p_signal[:, indices].astype(np.float32).T
    samples = np.asarray(ann.sample, dtype=np.int64)

    # Match the existing extraction pipeline's RR calculation.
    rr = np.full(len(samples), np.nan, dtype=np.float32)
    if len(samples) > 1:
        rr[1:] = np.diff(samples).astype(np.float32) / float(record.fs)

    X, y, sample_indices, rr_values = [], [], [], []
    skipped_boundary = Counter()

    for i, (sample, symbol) in enumerate(zip(samples, ann.symbol)):
        label = AAMI_MAPPING.get(symbol)
        if label not in CLASS_TO_ID:
            continue

        start = int(sample) - PRE_SAMPLES
        end = int(sample) + POST_SAMPLES

        if start < 0 or end > signals.shape[1]:
            skipped_boundary[label] += 1
            continue

        window = signals[:, start:end]
        if window.shape != (2, WINDOW_SIZE):
            skipped_boundary[label] += 1
            continue

        X.append(window)
        y.append(CLASS_TO_ID[label])
        sample_indices.append(int(sample))
        rr_values.append(float(rr[i]))

    if not X:
        return None

    return {
        "X": np.stack(X).astype(np.float32),
        "y": np.asarray(y, dtype=np.int64),
        "record_id": np.full(len(y), str(record_id), dtype="U3"),
        "sample_index": np.asarray(sample_indices, dtype=np.int64),
        "rr_seconds": np.asarray(rr_values, dtype=np.float32),
        "skipped_boundary": dict(skipped_boundary),
    }

all_record_ids = {}

for split_name, records in splits.items():
    print(f"\n--- {split_name.upper()} ---")
    arrays = {key: [] for key in
              ("X", "y", "record_id", "sample_index", "rr_seconds")}
    eligible_records = []

    for rid in records:
        result = extract_two_lead_record(rid)
        if result is None:
            continue

        eligible_records.append(str(rid))
        for key in arrays:
            arrays[key].append(result[key])

        counts = Counter(
            {name: int(np.sum(result["y"] == idx))
             for name, idx in CLASS_TO_ID.items()}
        )
        print(f"  {rid}: {dict(counts)}; "
              f"boundary skips={result['skipped_boundary']}")

    if not arrays["y"]:
        raise RuntimeError(f"No eligible beats extracted for {split_name}")

    merged = {
        key: np.concatenate(values, axis=0)
        for key, values in arrays.items()
    }

    output_file = OUT_DIR / f"{split_name}_raw.npz"
    np.savez_compressed(
        output_file,
        **merged,
        class_names=np.asarray(["N", "S", "V"]),
        lead_names=np.asarray(REQUIRED_LEADS),
        sampling_rate=np.asarray(SAMPLING_RATE),
    )

    all_record_ids[split_name] = set(eligible_records)
    print(f"Saved: {output_file}")
    print(f"Records: {len(eligible_records)} -> {eligible_records}")
    print(f"X shape: {merged['X'].shape}")
    print(f"Class counts: "
          f"{dict(Counter(merged['y'].tolist()))}")

# Verify no record overlap between splits.
assert all_record_ids["train"].isdisjoint(all_record_ids["validation"])
assert all_record_ids["train"].isdisjoint(all_record_ids["test"])
assert all_record_ids["validation"].isdisjoint(all_record_ids["test"])

print("\nDataset extraction complete.")
print(f"Output directory: {OUT_DIR}")
print("Record overlap check: PASS")
print("Normalization and augmentation have NOT been applied.")
