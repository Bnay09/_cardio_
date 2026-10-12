
from pathlib import Path
import time
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_auc_score, average_precision_score
)

D = Path("outputs/datasets")
O = Path("outputs/mlp_final_evaluation_v1")
O.mkdir(parents=True, exist_ok=True)

# Freeze the model selected using validation results
bundle = joblib.load(
    "outputs/mlp_hyperparameter_tuning_v1/"
    "MLP_a0.0001_lr0.001.joblib"
)
threshold = float(bundle["threshold"])

# Load test data for final evaluation only
with np.load(D / "traditional_test_features_raw.npz") as d:
    X_test, y_test = d["X"].copy(), d["y"].copy()

# Apply training-fitted preprocessing
X_test = bundle["scaler"].transform(
    bundle["imputer"].transform(X_test)
).astype(np.float32)

model = bundle["model"]

# Measure inference time
start = time.perf_counter()
scores = model.predict_proba(X_test)[:, 1]
inference_seconds = time.perf_counter() - start

pred = (scores >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, pred, labels=[0, 1]
).ravel()

results = {
    "model": "MLP_128_64",
    "threshold": threshold,
    "test_samples": len(y_test),
    "accuracy": accuracy_score(y_test, pred),
    "macro_f1": f1_score(y_test, pred, average="macro"),
    "normal_f1": f1_score(
        y_test, pred, pos_label=0, zero_division=0
    ),
    "abnormal_f1": f1_score(
        y_test, pred, pos_label=1, zero_division=0
    ),
    "sensitivity": tp / max(tp + fn, 1),
    "specificity": tn / max(tn + fp, 1),
    "roc_auc": roc_auc_score(y_test, scores),
    "average_precision": average_precision_score(y_test, scores),
    "TN": int(tn), "FP": int(fp),
    "FN": int(fn), "TP": int(tp),
    "inference_seconds": inference_seconds,
    "ms_per_beat": 1000 * inference_seconds / len(y_test),
    "model_parameters": sum(
        w.size for w in model.coefs_
    ) + sum(b.size for b in model.intercepts_),
}

pd.DataFrame([results]).to_csv(O / "test_metrics.csv", index=False)
pd.DataFrame({
    "y_true": y_test,
    "score": scores,
    "y_pred": pred,
}).to_csv(O / "test_predictions.csv", index=False)

with open(O / "classification_report.txt", "w") as f:
    f.write(classification_report(
        y_test, pred,
        labels=[0, 1],
        target_names=["Normal", "Abnormal"],
        digits=4,
        zero_division=0,
    ))

print("\n=== FINAL TEST RESULTS ===")
for k, v in results.items():
    print(f"{k}: {v}")

print("\nClassification report:")
print(classification_report(
    y_test, pred,
    labels=[0, 1],
    target_names=["Normal", "Abnormal"],
    digits=4,
    zero_division=0,
))
print("\nSaved to:", O)
