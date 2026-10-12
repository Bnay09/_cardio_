
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    confusion_matrix
)

DATA = Path("outputs/datasets")
OLD = Path("outputs/traditional_ml_final")
NEW = Path("outputs/traditional_ml_tuning_v1")

with np.load(DATA / "traditional_validation_features_raw.npz") as d:
    Xv, yv = d["X"].copy(), d["y"].copy()

imputer = joblib.load(OLD / "imputer.joblib")
scaler = joblib.load(OLD / "scaler.joblib")
Xv_old = scaler.transform(imputer.transform(Xv)).astype(np.float32)

models = [
    ("Original SVM", joblib.load(OLD / "SVM_RBF.joblib"),
     Xv_old, 0.0, "decision"),
    ("Tuned SVM", joblib.load(NEW / "selected_model.joblib"),
     Xv, None, "decision"),
]

# Load the selected threshold for the tuned model.
import json
threshold = json.loads(
    (NEW / "selected_threshold.json").read_text()
)["threshold"]

rows = []
for name, model, features, fixed_threshold, score_type in models:
    score = (
        model.decision_function(features)
        if hasattr(model, "decision_function")
        else model.predict_proba(features)[:, 1]
    )
    if fixed_threshold is None:
        fixed_threshold = threshold

    pred = (score >= fixed_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        yv, pred, labels=[0, 1]
    ).ravel()

    rows.append({
        "model": name,
        "threshold": fixed_threshold,
        "accuracy": accuracy_score(yv, pred),
        "macro_f1": f1_score(yv, pred, average="macro"),
        "abnormal_precision": precision_score(
            yv, pred, zero_division=0
        ),
        "abnormal_sensitivity": recall_score(
            yv, pred, zero_division=0
        ),
        "specificity": tn / (tn + fp),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    })

print(pd.DataFrame(rows).round(4).to_string(index=False))
