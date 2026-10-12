
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
RESULTS = ROOT / "outputs" / "results"
CHECKPOINTS = ROOT / "outputs" / "checkpoints"

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

# Load training and validation data only.
train = np.load(DATA / "train_binary_n5000.npz")
val = np.load(DATA / "validation_binary.npz")

X_train = train["X"]
y_train = train["y"].astype(int)
X_val = val["X"]
y_val = val["y"].astype(int)

print("Training:", X_train.shape, np.bincount(y_train))
print("Validation:", X_val.shape, np.bincount(y_val))
print("Test data is NOT loaded.")
print("Positive class: abnormal (S + V)")

# Hyperparameter search.
C_values = [10, 30, 100, 300]
gamma_values = ["scale", 0.0005, 0.001, 0.01]
abnormal_weight_ratios = [1, 1.5, 2, 3, 4, 5]

# Scan decision thresholds for each trained SVM.
thresholds = np.round(np.arange(-0.60, 0.801, 0.05), 2)

total = (
    len(C_values)
    * len(gamma_values)
    * len(abnormal_weight_ratios)
)
completed = 0
rows = []

best_f1 = -1
best_model = None
best_threshold = None
best_metrics = None

overall_start = perf_counter()

for C in C_values:
    for gamma in gamma_values:
        for ratio in abnormal_weight_ratios:
            completed += 1

            model = make_pipeline(
                StandardScaler(),
                SVC(
                    kernel="rbf",
                    C=C,
                    gamma=gamma,
                    class_weight={0: 1.0, 1: ratio},
                    cache_size=512,
                ),
            )

            start = perf_counter()
            model.fit(X_train, y_train)
            train_seconds = perf_counter() - start

            start = perf_counter()
            scores = model.decision_function(X_val)
            inference_seconds = perf_counter() - start

            for threshold in thresholds:
                pred = (scores >= threshold).astype(int)

                tn, fp, fn, tp = confusion_matrix(
                    y_val, pred, labels=[0, 1]
                ).ravel()

                accuracy = accuracy_score(y_val, pred)
                macro_f1 = f1_score(
                    y_val, pred, average="macro", zero_division=0
                )
                sensitivity = tp / (tp + fn) if tp + fn else 0
                specificity = tn / (tn + fp) if tn + fp else 0

                rows.append({
                    "C": C,
                    "gamma": str(gamma),
                    "abnormal_weight": ratio,
                    "threshold": threshold,
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "abnormal_sensitivity": sensitivity,
                    "normal_specificity": specificity,
                    "TN": tn,
                    "FP": fp,
                    "FN": fn,
                    "TP": tp,
                    "training_seconds": train_seconds,
                    "validation_inference_seconds": inference_seconds,
                })

                if macro_f1 > best_f1:
                    best_f1 = macro_f1
                    best_model = model
                    best_threshold = float(threshold)
                    best_metrics = rows[-1].copy()

            print(
                f"[{completed}/{total}] "
                f"C={C}, gamma={gamma}, abnormal_weight={ratio} "
                f"| best Macro-F1 so far={best_f1:.4f}",
                flush=True,
            )

# Save every configuration and threshold result.
results = pd.DataFrame(rows)
csv_path = RESULTS / "final_rbf_svm_search_validation.csv"
results.to_csv(csv_path, index=False)

# Save model AND its selected decision threshold together.
model_path = CHECKPOINTS / "binary_rbf_svm_final_candidate.joblib"
joblib.dump({
    "model": best_model,
    "threshold": best_threshold,
    "selection_metric": "validation_macro_f1",
    "validation_metrics": best_metrics,
}, model_path)

print("\n" + "=" * 65)
print("TOP 10: VALIDATION MACRO-F1")
print("=" * 65)
print(
    results.sort_values("macro_f1", ascending=False)
    .head(10)[[
        "C", "gamma", "abnormal_weight", "threshold",
        "accuracy", "macro_f1", "abnormal_sensitivity",
        "normal_specificity", "FP", "FN"
    ]].to_string(index=False)
)

print("\n" + "=" * 65)
print("TOP 10: ABNORMAL SENSITIVITY")
print("=" * 65)
print(
    results.sort_values(
        ["abnormal_sensitivity", "macro_f1"],
        ascending=False
    ).head(10)[[
        "C", "gamma", "abnormal_weight", "threshold",
        "accuracy", "macro_f1", "abnormal_sensitivity",
        "normal_specificity", "FP", "FN"
    ]].to_string(index=False)
)

print("\n" + "=" * 65)
print("TOP 10: ACCURACY")
print("=" * 65)
print(
    results.sort_values("accuracy", ascending=False)
    .head(10)[[
        "C", "gamma", "abnormal_weight", "threshold",
        "accuracy", "macro_f1", "abnormal_sensitivity",
        "normal_specificity", "FP", "FN"
    ]].to_string(index=False)
)

print("\n" + "=" * 65)
print("BEST BALANCED VALIDATION CANDIDATE")
print("=" * 65)
for key, value in best_metrics.items():
    print(f"{key}: {value}")

print(f"\nConfigurations trained: {total}")
print(f"Thresholds per configuration: {len(thresholds)}")
print(f"Total validation evaluations: {len(results)}")
print(f"Total elapsed seconds: {perf_counter() - overall_start:.1f}")
print("Results saved:", csv_path)
print("Model saved:", model_path)
print("Test data was not loaded or evaluated.")

