
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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

train = np.load(DATA / "train_binary_n5000.npz")
val = np.load(DATA / "validation_binary.npz")

X_train, y_train = train["X"], train["y"]
X_val, y_val = val["X"], val["y"]

print("Training:", X_train.shape, np.bincount(y_train))
print("Validation:", X_val.shape, np.bincount(y_val))
print("\nStarting Random Forest hyperparameter search...")

results = []
best_f1 = -1
best_model = None
best_config = None

for n_estimators in [200, 400]:
    for min_samples_leaf in [1, 2, 4]:
        for class_weight in [None, "balanced", "balanced_subsample"]:

            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_features="sqrt",
                min_samples_leaf=min_samples_leaf,
                class_weight=class_weight,
                random_state=42,
                n_jobs=-1,
            )

            start = time.perf_counter()
            model.fit(X_train, y_train)
            train_seconds = time.perf_counter() - start

            start = time.perf_counter()
            predictions = model.predict(X_val)
            inference_seconds = time.perf_counter() - start

            accuracy = accuracy_score(y_val, predictions)
            macro_f1 = f1_score(
                y_val, predictions, average="macro", zero_division=0
            )
            tn, fp, fn, tp = confusion_matrix(
                y_val, predictions, labels=[0, 1]
            ).ravel()

            sensitivity = tp / (tp + fn) if tp + fn else 0
            specificity = tn / (tn + fp) if tn + fp else 0

            row = {
                "n_estimators": n_estimators,
                "min_samples_leaf": min_samples_leaf,
                "class_weight": str(class_weight),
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
            results.append(row)

            print(
                f"Trees={n_estimators:<3} "
                f"leaf={min_samples_leaf} "
                f"weight={str(class_weight):<20} "
                f"Acc={accuracy:.4f} "
                f"MacroF1={macro_f1:.4f} "
                f"Sens={sensitivity:.4f} "
                f"Spec={specificity:.4f}"
            )

            if macro_f1 > best_f1:
                best_f1 = macro_f1
                best_model = model
                best_config = row.copy()

results_df = pd.DataFrame(results).sort_values(
    "macro_f1", ascending=False
)

csv_path = RESULTS / "random_forest_tuning_validation.csv"
model_path = CHECKPOINTS / "binary_random_forest_tuned.joblib"

results_df.to_csv(csv_path, index=False)
joblib.dump(best_model, model_path)

print("\n=== TOP 10 RANDOM FOREST SETTINGS ===")
print(results_df.head(10).to_string(index=False))

print("\n=== BEST BY VALIDATION MACRO-F1 ===")
print(best_config)

print("\nSaved results:", csv_path)
print("Saved model:", model_path)
print("Test dataset was not loaded or used.")
