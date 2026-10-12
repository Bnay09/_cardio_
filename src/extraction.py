
"""CARDIO: Auditable MIT-BIH ECG beat extraction."""

from collections import Counter

import numpy as np
import wfdb

from config import (
    MITBIH_DIR,
    SAMPLING_RATE,
    LEAD_NAME,
    PRE_SAMPLES,
    POST_SAMPLES,
)
from src.mapping import AAMI_MAPPING


WINDOW_SIZE = PRE_SAMPLES + POST_SAMPLES
EXTRACTABLE_CLASSES = {"N", "S", "V", "F"}


def extract_record(record_id: str) -> dict:
    """
    Extract beat-centered windows from one MIT-BIH record.

    RR intervals are calculated from consecutive annotation sample
    positions before filtering annotations by class. The first
    annotation has no preceding RR interval and receives NaN.

    Returns windows, labels, record IDs, sample indices, RR intervals,
    and audit metadata. Raw signals are not modified.
    """
    record_path = MITBIH_DIR / str(record_id)

    # Load ECG signal and beat annotations.
    signal_record = wfdb.rdrecord(str(record_path))
    annotation = wfdb.rdann(str(record_path), "atr")

    if signal_record.fs != SAMPLING_RATE:
        raise ValueError(
            f"Record {record_id}: expected {SAMPLING_RATE} Hz, "
            f"found {signal_record.fs} Hz."
        )

    # Select MLII by name, not by a hard-coded channel index.
    if LEAD_NAME not in signal_record.sig_name:
        raise ValueError(
            f"Record {record_id}: lead {LEAD_NAME!r} not found. "
            f"Available leads: {signal_record.sig_name}"
        )

    lead_index = signal_record.sig_name.index(LEAD_NAME)
    signal = signal_record.p_signal[:, lead_index].astype(np.float32)

    annotation_samples = np.asarray(
        annotation.sample, dtype=np.int64
    )
    annotation_symbols = annotation.symbol

    # Calculate RR intervals across the full annotation sequence.
    # These are annotation-to-annotation intervals, not yet a
    # clinically filtered normal-to-normal (NN) interval series.
    rr_all = np.full(len(annotation_samples), np.nan, dtype=np.float32)

    if len(annotation_samples) > 1:
        differences = np.diff(annotation_samples).astype(np.float32)
        rr_all[1:] = differences / float(signal_record.fs)

    windows = []
    labels = []
    record_ids = []
    sample_indices = []
    rr_intervals = []

    skipped_unmapped = Counter()
    skipped_boundary = Counter()

    for i, (sample, symbol) in enumerate(
        zip(annotation_samples, annotation_symbols)
    ):
        label = AAMI_MAPPING.get(symbol)

        # Ignore rhythm markers, signal-quality markers, and any
        # annotation symbols not explicitly mapped to a beat class.
        if label is None:
            skipped_unmapped[symbol] += 1
            continue

        # Keep N/S/V for primary experiments and F for secondary
        # analysis. Q is intentionally excluded from these datasets.
        if label not in EXTRACTABLE_CLASSES:
            continue

        start = int(sample) - PRE_SAMPLES
        end = int(sample) + POST_SAMPLES

        # Require a complete window; never pad or wrap at boundaries.
        if start < 0 or end > len(signal):
            skipped_boundary[label] += 1
            continue

        window = signal[start:end]

        if window.size != WINDOW_SIZE:
            skipped_boundary[label] += 1
            continue

        windows.append(window)
        labels.append(label)
        record_ids.append(str(record_id))
        sample_indices.append(int(sample))
        rr_intervals.append(float(rr_all[i]))

    if windows:
        X = np.stack(windows).astype(np.float32, copy=False)
    else:
        X = np.empty((0, WINDOW_SIZE), dtype=np.float32)

    y = np.asarray(labels, dtype="U1")
    record_id_array = np.asarray(record_ids, dtype="U3")
    sample_index_array = np.asarray(sample_indices, dtype=np.int64)
    rr_array = np.asarray(rr_intervals, dtype=np.float32)

    # Internal consistency checks.
    n = len(y)
    if not (
        len(X)
        == len(record_id_array)
        == len(sample_index_array)
        == len(rr_array)
        == n
    ):
        raise RuntimeError(
            f"Record {record_id}: extracted arrays have inconsistent lengths."
        )

    return {
        "X": X,
        "y": y,
        "record_id": record_id_array,
        "sample_index": sample_index_array,
        "rr_seconds": rr_array,
        "lead_name": LEAD_NAME,
        "sampling_rate": float(signal_record.fs),
        "signal_length": int(len(signal)),
        "skipped_boundary": dict(skipped_boundary),
        "skipped_unmapped": dict(skipped_unmapped),
    }


def extract_records(record_ids: list[str]) -> dict:
    """Extract several records and print per-record audit summaries."""
    all_X = []
    all_y = []
    all_record_ids = []
    all_sample_indices = []
    all_rr = []

    total_boundary = Counter()
    total_unmapped = Counter()

    for record_id in record_ids:
        result = extract_record(record_id)

        all_X.append(result["X"])
        all_y.append(result["y"])
        all_record_ids.append(result["record_id"])
        all_sample_indices.append(result["sample_index"])
        all_rr.append(result["rr_seconds"])

        total_boundary.update(result["skipped_boundary"])
        total_unmapped.update(result["skipped_unmapped"])

        counts = Counter(result["y"].tolist())
        print(
            f"Record {record_id}: "
            f"windows={len(result['y'])}, "
            f"classes={dict(sorted(counts.items()))}, "
            f"boundary_skips={result['skipped_boundary']}"
        )

    if not record_ids:
        raise ValueError("No record IDs were supplied.")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    record_id_array = np.concatenate(all_record_ids, axis=0)
    sample_index_array = np.concatenate(all_sample_indices, axis=0)
    rr_array = np.concatenate(all_rr, axis=0)

    print("\nExtraction summary")
    print("-" * 50)
    print(f"X shape: {X.shape}")
    print(f"Class counts: {dict(sorted(Counter(y.tolist()).items()))}")
    print(f"Boundary skips: {dict(total_boundary)}")
    print(f"Unmapped annotation symbols: {dict(total_unmapped)}")
    print(f"RR intervals available: {np.isfinite(rr_array).sum()}/{len(rr_array)}")

    return {
        "X": X,
        "y": y,
        "record_id": record_id_array,
        "sample_index": sample_index_array,
        "rr_seconds": rr_array,
    }


if __name__ == "__main__":
    from config import DS1_RECORDS, DS2_RECORDS

    print("Extracting DS1 records for development...")
    ds1 = extract_records(DS1_RECORDS)

    print("\nExtracting DS2 records for independent testing...")
    ds2 = extract_records(DS2_RECORDS)