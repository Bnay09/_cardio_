
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
RESULTS = ROOT / "outputs" / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

# Original training pool and fixed validation set only.
pool = np.load(DATA / "train_no_cap.npz")
val = np.load(DATA / "validation_binary.npz")

X_pool, labels = pool["X"], pool["y"]
X_val, y_val = val["X"], val["y"]

# Keep N, S, V; exclude fusion beats F.
eligible = np.isin(labels, ["N", "S", "V"])
X_pool = X_pool[eligible]
labels = labels[eligible]

normal_idx = np.flatnonzero(labels == "N")
abnormal_idx = np.flatnonzero(np.isin(labels, ["S", "V"]))

print("Available normal beats:", len(normal_idx))
print("Available abnormal beats:", len(abnormal_idx))
print("Validation:", X_val.shape, np.bincount(y_val))

# Fixed seed and nested normal samples.
rng = np.random.default_rng(42)
normal_order = rng.permutation(normal_idx)

normal_counts = [2000, 3000, 4000, 5000, 6000, 8000, 10000]
rows = []

for n_normal in normal_counts:
    selected_normal = normal_order[:n_normal]

    selected = np.concatenate([selected_normal, abnormal_idx])
    rng_order = np.random.default_rng(100 + n_normal).permutation(len(selected))
    selected = selected[rng_order]

    X_train = X_pool[selected]
    y_train = np.isin(labels[selected], ["S", "V"]).astype(np.int64)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=100,
            gamma="scale",
            class_weight=None,
            cache_size=512,
        )),
    ])

    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    pred = model.predict(X_val)
    inference_seconds = time.perf_counter() - start

    accuracy = accuracy_score(y_val, pred)
    macro_f1 = f1_score(y_val, pred, average="macro", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(
        y_val, pred, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0

    row = {
        "normal_beats": n_normal,
        "abnormal_beats": len(abnormal_idx),
        "total_training_beats": len(y_train),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "abnormal_sensitivity": sensitivity,
        "normal_specificity": specificity,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "train_seconds": train_seconds,
        "inference_seconds": inference_seconds,
    }
    rows.append(row)

    print(
        f"N={n_normal:5d} | Total={len(y_train):5d} | "
        f"Acc={accuracy:.4f} | MacroF1={macro_f1:.4f} | "
        f"Sens={sensitivity:.4f} | Spec={specificity:.4f} | "
        f"Train={train_seconds:.2f}s"
    )

results = pd.DataFrame(rows)
path = RESULTS / "svm_normal_count_validation.csv"
results.to_csv(path, index=False)

print("\n=== RESULTS SORTED BY MACRO-F1 ===")
print(results.sort_values("macro_f1", ascending=False).to_string(index=False))

print("\nSaved:", path)
print("Test dataset was not loaded or used.")
