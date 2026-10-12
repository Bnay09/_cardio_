
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
RESULTS = ROOT / "outputs" / "results"
CHECKPOINTS = ROOT / "outputs" / "checkpoints"

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

train = np.load(DATA / "train_binary_n5000.npz")
val = np.load(DATA / "validation_binary.npz")

X_train, y_train = train["X"], train["y"].astype(int)
X_val, y_val = val["X"], val["y"].astype(int)

print("Train:", X_train.shape, np.bincount(y_train))
print("Validation:", X_val.shape, np.bincount(y_val))
print("Test data is not loaded.")

configs = [
    (3, "uniform"),
    (5, "uniform"),
    (7, "uniform"),
    (11, "uniform"),
    (5, "distance"),
    (7, "distance"),
    (11, "distance"),
]

rows = []
best_f1 = -1
best_model = None

for k, weights in configs:
    print(f"\nTesting k={k}, weights={weights}", flush=True)

    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(
            n_neighbors=k,
            weights=weights,
            metric="euclidean",
            n_jobs=-1,
        ),
    )

    start = perf_counter()
    model.fit(X_train, y_train)
    train_seconds = perf_counter() - start

    start = perf_counter()
    pred = model.predict(X_val)
    inference_seconds = perf_counter() - start

    tn, fp, fn, tp = confusion_matrix(
        y_val, pred, labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_val, pred)
    macro_f1 = f1_score(y_val, pred, average="macro")
    sensitivity = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0

    rows.append({
        "k": k,
        "weights": weights,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "abnormal_sensitivity": sensitivity,
        "normal_specificity": specificity,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "training_seconds": train_seconds,
        "validation_inference_seconds": inference_seconds,
    })

    print(
        f"Accuracy={accuracy:.4f} | Macro-F1={macro_f1:.4f} | "
        f"Sensitivity={sensitivity:.4f} | "
        f"Specificity={specificity:.4f}",
        flush=True,
    )

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        best_model = model
        joblib.dump(
            best_model,
            CHECKPOINTS / "binary_knn_tuned.joblib",
        )

results = pd.DataFrame(rows).sort_values(
    "macro_f1", ascending=False
)
output = RESULTS / "knn_tuning_validation.csv"
results.to_csv(output, index=False)

print("\n=== RESULTS RANKED BY MACRO-F1 ===")
print(results.to_string(index=False))
print("\nBest validation Macro-F1:", round(best_f1, 4))
print("Saved results:", output)
print("Saved model: outputs/checkpoints/binary_knn_tuned.joblib")

