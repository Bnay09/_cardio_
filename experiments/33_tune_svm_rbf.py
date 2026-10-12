
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
RESULTS = ROOT / "outputs" / "results"
CHECKPOINTS = ROOT / "outputs" / "checkpoints"

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

# Load training and validation only.
with np.load(DATA / "train_binary_n5000.npz") as d:
    X_train = d["X"].astype(np.float32)
    y_train = d["y"].astype(np.int64)
    groups_train = d["record_id"]

with np.load(DATA / "validation_binary.npz") as d:
    X_val = d["X"].astype(np.float32)
    y_val = d["y"].astype(np.int64)

print("Training:", X_train.shape, np.bincount(y_train))
print("Validation:", X_val.shape, np.bincount(y_val))
print("\nStarting RBF SVM hyperparameter search...")

# A manageable CPU search.
C_values = [0.1, 1, 10, 100]
gamma_values = ["scale", 0.001, 0.01, 0.1]
class_weights = [None, "balanced"]

rows = []
best_model = None
best_score = -1
best_settings = None

for weight in class_weights:
    for c in C_values:
        for gamma in gamma_values:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(
                    kernel="rbf",
                    C=c,
                    gamma=gamma,
                    class_weight=weight,
                    cache_size=512,
                )),
            ])

            start = time.perf_counter()
            model.fit(X_train, y_train)
            train_seconds = time.perf_counter() - start

            start = time.perf_counter()
            pred = model.predict(X_val)
            inference_seconds = time.perf_counter() - start

            tn, fp, fn, tp = confusion_matrix(
                y_val, pred, labels=[0, 1]
            ).ravel()

            accuracy = accuracy_score(y_val, pred)
            macro_f1 = f1_score(
                y_val, pred, average="macro", zero_division=0
            )
            sensitivity = tp / (tp + fn) if tp + fn else 0
            specificity = tn / (tn + fp) if tn + fp else 0

            row = {
                "C": c,
                "gamma": str(gamma),
                "class_weight": str(weight),
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "abnormal_sensitivity": sensitivity,
                "normal_specificity": specificity,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
                "train_seconds": train_seconds,
                "inference_seconds": inference_seconds,
            }
            rows.append(row)

            print(
                f"C={c:<5} gamma={str(gamma):<6} "
                f"weight={str(weight):<8} "
                f"Acc={accuracy:.4f} MacroF1={macro_f1:.4f} "
                f"Sens={sensitivity:.4f} Spec={specificity:.4f}"
            )

            # Select by validation macro-F1.
            if macro_f1 > best_score:
                best_score = macro_f1
                best_model = model
                best_settings = row.copy()

results = pd.DataFrame(rows).sort_values(
    ["macro_f1", "abnormal_sensitivity", "accuracy"],
    ascending=False,
)

csv_path = RESULTS / "svm_rbf_tuning_validation.csv"
results.to_csv(csv_path, index=False)

model_path = CHECKPOINTS / "binary_svm_rbf_tuned.joblib"
joblib.dump(best_model, model_path)

print("\n=== TOP 10 SVM SETTINGS ===")
print(results.head(10).to_string(index=False))

print("\n=== BEST BY VALIDATION MACRO-F1 ===")
print(best_settings)
print("\nSaved tuning results:", csv_path)
print("Saved selected SVM:", model_path)
print("Test dataset was not loaded or used.")
