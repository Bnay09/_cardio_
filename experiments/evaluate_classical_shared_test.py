from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

DATA = Path("outputs/datasets")
MODEL_DIR = Path("outputs/final_classical_rr_test")
DEEP_TEST = DATA / "resnet18_mlii_v1" / "test_raw.npz"
OUT = Path("outputs/shared_test_classical_evaluation")
OUT.mkdir(parents=True, exist_ok=True)

FS = 360.0
LOCAL_WINDOW = 5
CLASSES = ["N", "S", "V"]
LABEL_MAP = {"N": 0, "S": 1, "V": 2}


def make_rhythm_features(record_ids, sample_indices):
    record_ids = record_ids.astype(str)
    sample_indices = sample_indices.astype(np.float64)

    n = len(record_ids)
    prev_rr = np.full(n, np.nan, dtype=np.float32)
    next_rr = np.full(n, np.nan, dtype=np.float32)
    local_rr = np.full(n, np.nan, dtype=np.float32)

    for record in np.unique(record_ids):
        record_indices = np.flatnonzero(record_ids == record)
        order = record_indices[
            np.argsort(sample_indices[record_indices])
        ]
        samples = sample_indices[order]
        intervals = np.diff(samples) / FS

        if len(intervals) == 0:
            continue

        prev_rr[order[1:]] = intervals
        next_rr[order[:-1]] = intervals

        half_window = max(1, LOCAL_WINDOW // 2)
        for pos in range(len(order)):
            left = max(0, pos - half_window)
            right = min(len(intervals), pos + half_window + 1)
            nearby = intervals[left:right]
            nearby = nearby[np.isfinite(nearby) & (nearby > 0)]
            if len(nearby) > 0:
                local_rr[order[pos]] = np.median(nearby)

    prev_ratio = np.divide(
        prev_rr, local_rr,
        out=np.full(n, np.nan, dtype=np.float32),
        where=np.isfinite(local_rr) & (local_rr > 0),
    )
    next_ratio = np.divide(
        next_rr, local_rr,
        out=np.full(n, np.nan, dtype=np.float32),
        where=np.isfinite(local_rr) & (local_rr > 0),
    )

    return np.column_stack(
        [prev_rr, next_rr, local_rr, prev_ratio, next_ratio]
    ).astype(np.float32)


def main():
    # Load the canonical raw test split.
    with np.load(DATA / "test_raw.npz", allow_pickle=False) as d:
        X = d["X"].astype(np.float32)
        y_text = d["y"].astype(str)
        records = d["record_id"].astype(str)
        samples = d["sample_index"].astype(np.int64)

    keep = np.isin(y_text, CLASSES)
    X = X[keep]
    y_text = y_text[keep]
    records = records[keep]
    samples = samples[keep]

    # Match shared beats against the deep-learning test set.
    with np.load(DEEP_TEST, allow_pickle=False) as d:
        deep_records = d["record_id"].astype(str)
        deep_samples = d["sample_index"].astype(np.int64)
        deep_y = d["y"].astype(int)
        deep_classes = [str(x) for x in d["class_names"]]

    classical_ids = [
        (str(r), int(s)) for r, s in zip(records, samples)
    ]
    deep_ids = {
        (str(r), int(s)): i
        for i, (r, s) in enumerate(zip(deep_records, deep_samples))
    }

    shared_positions = [
        i for i, key in enumerate(classical_ids)
        if key in deep_ids
    ]
    if len(shared_positions) != len(deep_ids):
        raise ValueError(
            f"Shared beats ({len(shared_positions)}) do not match "
            f"deep test size ({len(deep_ids)})."
        )

    # Keep the exact shared beat population and verify labels.
    X = X[shared_positions]
    y_text = y_text[shared_positions]
    records = records[shared_positions]
    samples = samples[shared_positions]

    deep_indices = [
        deep_ids[classical_ids[i]] for i in shared_positions
    ]
    deep_labels = np.array(
        [deep_classes[deep_y[i]] for i in deep_indices]
    )
    if not np.array_equal(y_text, deep_labels):
        raise ValueError("Labels differ on shared test beats.")

    y = np.array([LABEL_MAP[label] for label in y_text], dtype=int)

    # Reconstruct the original 329-feature input.
    rhythm = make_rhythm_features(records, samples)
    X_all = np.concatenate([X, rhythm], axis=1)
    if X_all.shape[1] != 329:
        raise ValueError(f"Expected 329 features, got {X_all.shape[1]}.")

    print("Shared test beats:", len(y))
    print("Feature shape:", X_all.shape)
    print("Test class counts:", dict(zip(*np.unique(y_text, return_counts=True))))
    print("Verified shared labels: yes")

    summary = []
    reports = {}

    models = [
        "RBF_SVM_selected_model.joblib",
        "Random_Forest_selected_model.joblib",
        "MLP_selected_model.joblib",
    ]

    for filename in models:
        saved = joblib.load(MODEL_DIR / filename)
        if int(saved["feature_count"]) != X_all.shape[1]:
            raise ValueError(f"Feature count mismatch in {filename}")

        # Preserve the fitted preprocessing and classifier.
        X_imp = saved["imputer"].transform(X_all)
        X_scaled = saved["scaler"].transform(X_imp)

        start = perf_counter()
        pred = saved["model"].predict(X_scaled)
        elapsed = perf_counter() - start

        family = filename.replace("_selected_model.joblib", "")
        cm = confusion_matrix(y, pred, labels=[0, 1, 2])
        report = classification_report(
            y, pred, labels=[0, 1, 2], target_names=CLASSES,
            output_dict=True, zero_division=0
        )
        reports[family] = {
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }

        summary.append({
            "model": family,
            "n_test_beats": len(y),
            "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
            "N_sensitivity": report["N"]["recall"],
            "S_sensitivity": report["S"]["recall"],
            "V_sensitivity": report["V"]["recall"],
            "predict_ms_per_beat": elapsed / len(y) * 1000,
        })

        print(f"\n{family}")
        print("Confusion matrix (true rows, predicted columns):")
        print(cm)
        print(
            f"Accuracy={summary[-1]['accuracy']:.4f} | "
            f"Macro-F1={summary[-1]['macro_f1']:.4f} | "
            f"S sensitivity={summary[-1]['S_sensitivity']:.4f}"
        )

    pd.DataFrame(summary).to_csv(
        OUT / "shared_test_classical_comparison.csv", index=False
    )
    with open(OUT / "shared_test_classical_reports.json", "w") as f:
        json.dump(reports, f, indent=2)

    print("\nSaved results to:", OUT.resolve())
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
