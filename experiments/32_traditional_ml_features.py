
"""Two-lead engineered features for traditional binary ECG classifiers."""

from collections import Counter

import numpy as np
import pywt
import wfdb
from scipy.signal import decimate

from config import (
    MITBIH_DIR, DS1_RECORDS, DS2_RECORDS,
    SAMPLING_RATE, PRE_SAMPLES, POST_SAMPLES,
)
from src.mapping import AAMI_MAPPING

from pathlib import Path

OUT = Path("outputs/datasets")
OUT.mkdir(parents=True, exist_ok=True)

VALIDATION_RECORDS = {"201", "203", "209", "223"}
TRAIN_RECORDS = [r for r in DS1_RECORDS if r not in VALIDATION_RECORDS]
SPLITS = {
    "train": TRAIN_RECORDS,
    "validation": sorted(VALIDATION_RECORDS),
    "test": DS2_RECORDS,
}
LEADS = ("MLII", "V5")
WINDOW_SIZE = PRE_SAMPLES + POST_SAMPLES


def features_for_lead(window):
    """162 decimated samples plus fixed-length db4 coefficient summaries."""
    downsampled = decimate(window, 2, zero_phase=True).astype(np.float32)
    coeffs = pywt.wavedec(window, "db4", level=3)

    # Fixed-length summaries: mean, standard deviation, energy,
    # and mean absolute value for each wavelet coefficient array.
    summaries = []
    for c in coeffs:
        summaries.extend([
            np.mean(c), np.std(c),
            np.mean(c ** 2), np.mean(np.abs(c)),
        ])

    return np.concatenate([downsampled, np.asarray(summaries)])


def extract_split(record_ids):
    all_X, all_y, all_ids, all_samples = [], [], [], []
    skipped_leads = []

    for rid in record_ids:
        rec = wfdb.rdrecord(str(MITBIH_DIR / str(rid)))
        ann = wfdb.rdann(str(MITBIH_DIR / str(rid)), "atr")

        if rec.fs != SAMPLING_RATE:
            raise ValueError(f"Unexpected sampling rate in record {rid}")

        # Require both requested leads; never silently substitute a lead.
        if not all(lead in rec.sig_name for lead in LEADS):
            skipped_leads.append((rid, rec.sig_name))
            continue

        signals = [
            rec.p_signal[:, rec.sig_name.index(lead)].astype(np.float32)
            for lead in LEADS
        ]
        samples = np.asarray(ann.sample, dtype=np.int64)

        for i, (sample, symbol) in enumerate(zip(samples, ann.symbol)):
            mapped = AAMI_MAPPING.get(symbol)
            if mapped not in {"N", "S", "V"}:
                continue

            start, end = int(sample) - PRE_SAMPLES, int(sample) + POST_SAMPLES
            if start < 0 or end > len(signals[0]):
                continue

            row = []
            for signal in signals:
                row.extend(features_for_lead(signal[start:end]))

            # Previous annotation-to-annotation interval in seconds.
            prev_rr = (
                (samples[i] - samples[i - 1]) / rec.fs
                if i > 0 else np.nan
            )
            row.append(prev_rr)

            all_X.append(row)
            all_y.append(0 if mapped == "N" else 1)
            all_ids.append(str(rid))
            all_samples.append(int(sample))

        print(f"Processed record {rid}")

    if skipped_leads:
        raise RuntimeError(
            "Some records do not contain both MLII and V5: "
            f"{skipped_leads}. Inspect these records before proceeding."
        )

    X = np.asarray(all_X, dtype=np.float32)
    y = np.asarray(all_y, dtype=np.int64)
    ids = np.asarray(all_ids, dtype="U3")
    indices = np.asarray(all_samples, dtype=np.int64)

    # Replace the first-beat missing RR value with the training-derived
    # median later, rather than estimating it using validation/test data.
    return X, y, ids, indices


def main():
    for name, records in SPLITS.items():
        print(f"\nExtracting {name}: {len(records)} records")
        X, y, ids, indices = extract_split(records)

        np.savez_compressed(
            OUT / f"traditional_{name}_features_raw.npz",
            X=X, y=y, record_id=ids, sample_index=indices,
        )
        print(
            f"Saved {name}: X={X.shape}, "
            f"labels={dict(zip(*np.unique(y, return_counts=True)))}"
        )

    print("\nFeature extraction complete. No models trained; no test evaluation.")


if __name__ == "__main__":
    main()
