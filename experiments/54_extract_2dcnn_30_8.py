
from collections import Counter
import json
from pathlib import Path

import numpy as np
import wfdb

from config import (
    PROJECT_ROOT,
    MITBIH_DIR,
    SAMPLING_RATE,
    PRE_SAMPLES,
    POST_SAMPLES,
)
from src.mapping import AAMI_MAPPING

OUT_DIR = PROJECT_ROOT / "outputs" / "2dcnn_30_8_experiment"
SPLIT_PATH = OUT_DIR / "record_split.json"
DATA_DIR = OUT_DIR / "datasets"
DATA_DIR.mkdir(parents=True, exist_ok=True)

LEADS = ("MLII", "V1")
CLASS_TO_ID = {"N": 0, "S": 1, "V": 2}
WINDOW_SIZE = PRE_SAMPLES + POST_SAMPLES

split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))

splits = {
    "train": split["train_records"],
    "validation": split["validation_records"],
    "test": split["test_records"],
}


def extract_record(record_id):
    path = MITBIH_DIR / record_id
    header = wfdb.rdheader(str(path))
    names = [name.strip() for name in header.sig_name]

    if not all(lead in names for lead in LEADS):
        raise ValueError(
            f"{record_id}: required leads {LEADS} unavailable; "
            f"found {names}"
        )

    record = wfdb.rdrecord(str(path))
    ann = wfdb.rdann(str(path), "atr")

    if record.fs != SAMPLING_RATE:
        raise ValueError(
            f"{record_id}: expected {SAMPLING_RATE} Hz, got {record.fs}"
        )

    indices = [names.index(lead) for lead in LEADS]
    signals = record.p_signal[:, indices].astype(np.float32).T

    X, y, samples = [], [], []
    boundary_skips = Counter()

    for sample, symbol in zip(ann.sample, ann.symbol):
        label = AAMI_MAPPING.get(symbol)

        if label not in CLASS_TO_ID:
            continue

        start = int(sample) - PRE_SAMPLES
        end = int(sample) + POST_SAMPLES

        if start < 0 or end > signals.shape[1]:
            boundary_skips[label] += 1
            continue

        window = signals[:, start:end]

        if window.shape != (2, WINDOW_SIZE):
            boundary_skips[label] += 1
            continue

        X.append(window)
        y.append(CLASS_TO_ID[label])
        samples.append(int(sample))

    if not X:
        raise RuntimeError(f"{record_id}: no eligible N/S/V beats found")

    return (
        np.stack(X).astype(np.float32),
        np.asarray(y, dtype=np.int64),
        np.full(len(y), record_id, dtype="U3"),
        np.asarray(samples, dtype=np.int64),
        boundary_skips,
    )


actual_records = {}

for split_name, record_ids in splits.items():
    print(f"\n--- {split_name.upper()} ---")

    X_parts, y_parts, rid_parts, sample_parts = [], [], [], []
    successful_ids = []

    for rid in record_ids:
        X, y, rids, samples, skipped = extract_record(rid)

        X_parts.append(X)
        y_parts.append(y)
        rid_parts.append(rids)
        sample_parts.append(samples)
        successful_ids.append(rid)

        counts = np.bincount(y, minlength=3)
        print(
            f"{rid}: N={counts[0]}, S={counts[1]}, V={counts[2]}, "
            f"boundary skips={dict(skipped)}"
        )

    merged_X = np.concatenate(X_parts)
    merged_y = np.concatenate(y_parts)
    merged_ids = np.concatenate(rid_parts)
    merged_samples = np.concatenate(sample_parts)

    output_path = DATA_DIR / f"{split_name}_raw.npz"
    np.savez_compressed(
        output_path,
        X=merged_X,
        y=merged_y,
        record_id=merged_ids,
        sample_index=merged_samples,
        lead_names=np.asarray(LEADS),
        class_names=np.asarray(["N", "S", "V"]),
        sampling_rate=np.asarray(SAMPLING_RATE),
    )

    actual_records[split_name] = set(successful_ids)

    print(f"Saved: {output_path}")
    print(f"X shape: {merged_X.shape}")
    print(f"Class counts [N, S, V]: "
          f"{np.bincount(merged_y, minlength=3).tolist()}")

assert actual_records["train"].isdisjoint(actual_records["validation"])
assert actual_records["train"].isdisjoint(actual_records["test"])
assert actual_records["validation"].isdisjoint(actual_records["test"])

for name, expected in splits.items():
    assert actual_records[name] == set(expected), (
        f"{name}: extracted record IDs do not match saved split"
    )

print("\nExtraction complete.")
print("Record separation: PASS")
print(f"Dataset directory: {DATA_DIR}")
