
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report
)

root = Path(__file__).resolve().parents[1]
data_dir = root / "outputs" / "datasets"
results_dir = root / "outputs" / "results"

# Load saved model and held-out test data; do not train.
saved = joblib.load(
    root / "outputs" / "checkpoints" /
    "binary_rbf_svm_final_candidate.joblib"
)
model = saved["model"]
threshold = float(saved["threshold"])

with np.load(data_dir / "test_binary.npz", allow_pickle=True) as d:
    X_test, y_test = d["X"], d["y"].astype(int)

# Check record-wise separation when metadata is available.
train_path = data_dir / "train_binary_n5000.npz"
if "record_id" in np.load(train_path, allow_pickle=True).files:
    with np.load(train_path, allow_pickle=True) as d:
        train_records = set(map(str, d["record_id"]))
    if "record_id" in np.load(
        data_dir / "test_binary.npz", allow_pickle=True
    ).files:
        with np.load(data_dir / "test_binary.npz", allow_pickle=True) as d:
            test_records = set(map(str, d["record_id"]))
        overlap = train_records & test_records
        if overlap:
            raise ValueError(f"Train/test record overlap: {sorted(overlap)}")

print("Test shape:", X_test.shape)
print("Test class counts [N, abnormal]:", np.bincount(y_test))
print("Saved threshold:", threshold)

start = perf_counter()
scores = model.decision_function(X_test)
pred = (scores >= threshold).astype(int)
elapsed = perf_counter() - start

tn, fp, fn, tp = confusion_matrix(
    y_test, pred, labels=[0, 1]
).ravel()

metrics = {
    "accuracy": accuracy_score(y_test, pred),
    "macro_f1": f1_score(y_test, pred, average="macro"),
    "abnormal_sensitivity": tp / (tp + fn) if tp + fn else 0,
    "normal_specificity": tn / (tn + fp) if tn + fp else 0,
    "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    "threshold": threshold,
    "inference_seconds": elapsed,
    "inference_ms_per_beat": elapsed / len(y_test) * 1000,
}

print("\nFINAL HELD-OUT TEST RESULTS")
for k, v in metrics.items():
    print(f"{k}: {v:.6f}" if isinstance(v, float) else f"{k}: {v}")

print("\nClassification report:")
print(classification_report(
    y_test, pred, labels=[0, 1],
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

results_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame([metrics]).to_csv(
    results_dir / "final_rbf_svm_test_metrics.csv", index=False
)
print("Saved:", results_dir / "final_rbf_svm_test_metrics.csv")
