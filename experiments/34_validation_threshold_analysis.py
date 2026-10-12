
"""Validation-only threshold analysis for traditional ECG classifiers."""

from pathlib import Path
import csv
import json

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    precision_recall_curve,
)

DATA = Path("outputs/datasets")
MODEL_DIR = Path("outputs/traditional_ml_final")
OUT = Path("outputs/traditional_ml_threshold_analysis")
OUT.mkdir(parents=True, exist_ok=True)

MIN_SPECIFICITY = 0.90

# Load validation only. Never load the test set in this script.
with np.load(DATA / "traditional_validation_features_raw.npz") as d:
    X_val = d["X"].copy()
    y_val = d["y"].copy()

imputer = joblib.load(MODEL_DIR / "imputer.joblib")
scaler = joblib.load(MODEL_DIR / "scaler.joblib")

X_val = scaler.transform(imputer.transform(X_val)).astype(np.float32)

models = {
    "SVM_RBF": {
        "model": joblib.load(MODEL_DIR / "SVM_RBF.joblib"),
        "baseline": 0.0,  # SVM decision_function default boundary
        "score_type": "decision_function",
    },
    "Random_Forest": {
        "model": joblib.load(MODEL_DIR / "Random_Forest.joblib"),
        "baseline": 0.25,
        "score_type": "probability",
    },
    "MLP_SMOTE_Tomek": {
        "model": joblib.load(MODEL_DIR / "MLP_SMOTE_Tomek.joblib"),
        "baseline": 0.5,
        "score_type": "probability",
    },
}


def evaluate(scores, threshold):
    pred = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        y_val, pred, labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_val, pred)),
        "macro_f1": float(
            f1_score(y_val, pred, average="macro", zero_division=0)
        ),
        "abnormal_precision": float(
            precision_score(y_val, pred, zero_division=0)
        ),
        "abnormal_sensitivity": float(
            recall_score(y_val, pred, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "tn": int(tn), "fp": int(fp),
        "fn": int(fn), "tp": int(tp),
    }


summary = []

for name, info in models.items():
    model = info["model"]

    if info["score_type"] == "decision_function":
        scores = model.decision_function(X_val)
    else:
        scores = model.predict_proba(X_val)[:, 1]

    # Save the full precision-recall curve.
    precision, recall, pr_thresholds = precision_recall_curve(
        y_val, scores
    )
    with open(OUT / f"{name}_precision_recall.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["threshold", "precision", "recall"])
        for i, threshold in enumerate(pr_thresholds):
            writer.writerow([threshold, precision[i], recall[i]])
        writer.writerow(["", precision[-1], recall[-1]])

    # Evaluate a reproducible grid of candidate thresholds.
    grid = np.quantile(scores, np.linspace(0, 1, 1001))
    candidates = np.unique(np.concatenate([
        grid,
        [info["baseline"], np.nextafter(np.max(scores), np.inf)],
    ]))

    rows = [evaluate(scores, t) for t in candidates]
    with open(OUT / f"{name}_threshold_sweep.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    baseline = evaluate(scores, info["baseline"])
    eligible = [
        row for row in rows
        if row["specificity"] >= MIN_SPECIFICITY
    ]

    best = max(
        eligible,
        key=lambda row: (
            row["macro_f1"],
            row["specificity"],
            row["abnormal_precision"],
        ),
    )

    summary.append({
        "model": name,
        "minimum_specificity": MIN_SPECIFICITY,
        "baseline": baseline,
        "selected": best,
        "score_type": info["score_type"],
    })

    pred = (scores >= best["threshold"]).astype(np.int64)
    np.savetxt(
        OUT / f"{name}_selected_validation_predictions.csv",
        np.column_stack([y_val, pred]),
        delimiter=",",
        header="true_label,predicted_label",
        comments="",
        fmt="%d",
    )

    print(f"\n{name}")
    print("Baseline:", json.dumps(baseline, indent=2))
    print("Best threshold under specificity constraint:",
          json.dumps(best, indent=2))

with open(OUT / "threshold_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nSaved threshold analysis to: {OUT}")
print("Validation only. Test data was not loaded.")
