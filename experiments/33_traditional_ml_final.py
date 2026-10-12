
"""Final traditional ECG ML comparison. CPU-friendly; test set untouched."""

from pathlib import Path
import csv
import json
import time
import warnings

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix,
)

try:
    from imblearn.combine import SMOTETomek
except ImportError:
    raise SystemExit(
        "Install imbalanced-learn first:\n"
        "python -m pip install imbalanced-learn"
    )

warnings.filterwarnings("ignore", category=UserWarning)

DATA = Path("outputs/datasets")
OUT = Path("outputs/traditional_ml_final")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
RF_THRESHOLD = 0.25


def load_split(name):
    with np.load(DATA / f"traditional_{name}_features_raw.npz") as d:
        return d["X"].copy(), d["y"].copy()


# Load train and validation only. Do not load test in this experiment.
X_train, y_train = load_split("train")
X_val, y_val = load_split("validation")

print("Train:", X_train.shape, np.bincount(y_train))
print("Validation:", X_val.shape, np.bincount(y_val))

# Fit preprocessing on training data only.
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train = scaler.fit_transform(imputer.fit_transform(X_train)).astype(np.float32)
X_val = scaler.transform(imputer.transform(X_val)).astype(np.float32)

joblib.dump(imputer, OUT / "imputer.joblib")
joblib.dump(scaler, OUT / "scaler.joblib")

# SVM: stratified subset to reduce CPU cost.
X_svm, _, y_svm, _ = train_test_split(
    X_train, y_train, train_size=10000,
    stratify=y_train, random_state=SEED,
)

# MLP: resampling is restricted to the training split.
print("\nApplying SMOTE-Tomek to training data...")
sampler = SMOTETomek(random_state=SEED)
X_mlp, y_mlp = sampler.fit_resample(X_train, y_train)
print("MLP balanced training data:", X_mlp.shape, np.bincount(y_mlp))

models = [
    (
        "SVM_RBF",
        SVC(
            kernel="rbf", C=1.0, gamma="scale",
            class_weight="balanced", cache_size=1000,
        ),
        X_svm, y_svm, 0.5,
    ),
    (
        "Random_Forest",
        RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1, random_state=SEED,
        ),
        X_train, y_train, RF_THRESHOLD,
    ),
    (
        "MLP_SMOTE_Tomek",
        MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu", solver="adam",
            batch_size=256, learning_rate_init=0.001,
            max_iter=30, early_stopping=False,
            random_state=SEED,
        ),
        X_mlp, y_mlp, 0.5,
    ),
]

results = []

for name, model, X_fit, y_fit, threshold in models:
    print(f"\nTraining {name} on {len(y_fit)} beats...")
    start = time.perf_counter()
    model.fit(X_fit, y_fit)
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    if name == "Random_Forest":
        probabilities = model.predict_proba(X_val)[:, 1]
        pred = (probabilities >= threshold).astype(np.int64)
    else:
        pred = model.predict(X_val)
    inference_seconds = time.perf_counter() - start

    tn, fp, fn, tp = confusion_matrix(
        y_val, pred, labels=[0, 1]
    ).ravel()

    result = {
        "model": name,
        "training_samples": int(len(y_fit)),
        "threshold": threshold,
        "train_seconds": round(train_seconds, 3),
        "inference_ms_per_beat": round(
            1000 * inference_seconds / len(y_val), 4
        ),
        "accuracy": round(accuracy_score(y_val, pred), 4),
        "macro_f1": round(
            f1_score(y_val, pred, average="macro", zero_division=0), 4
        ),
        "abnormal_precision": round(
            precision_score(y_val, pred, pos_label=1, zero_division=0), 4
        ),
        "abnormal_sensitivity": round(
            recall_score(y_val, pred, pos_label=1, zero_division=0), 4
        ),
        "normal_specificity": round(
            tn / (tn + fp) if tn + fp else 0, 4
        ),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }

    results.append(result)
    print(json.dumps(result, indent=2))
    joblib.dump(model, OUT / f"{name}.joblib")

    np.savetxt(
        OUT / f"{name}_validation_predictions.csv",
        np.column_stack([y_val, pred]),
        delimiter=",", header="true_label,predicted_label",
        comments="", fmt="%d",
    )

    if name == "Random_Forest":
        np.save(
            OUT / "random_forest_feature_importance.npy",
            model.feature_importances_,
        )

with open(OUT / "validation_results.json", "w") as f:
    json.dump(results, f, indent=2)

with open(OUT / "validation_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=[k for k in results[0] if k != "confusion_matrix"]
    )
    writer.writeheader()
    for row in results:
        writer.writerow({k: v for k, v in row.items()
                         if k != "confusion_matrix"})

print(f"\nAll results saved to: {OUT}")
print("Validation evaluation complete. Test set was not loaded.")
