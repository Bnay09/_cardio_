
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
RESULTS = ROOT / "outputs" / "results"

val = np.load(DATA / "validation_binary.npz")
X_val, y_val = val["X"], val["y"]

model_path = ROOT / "outputs" / "checkpoints" / "binary_svm_rbf_tuned.joblib"
model = joblib.load(model_path)

print("Validation:", X_val.shape, np.bincount(y_val))
print("Model:", model_path.name)
print("Test data is not loaded.")

# For binary SVC, positive decision scores indicate class 1 (abnormal).
scores = model.decision_function(X_val)

rows = []
for threshold in np.arange(-0.50, 0.801, 0.05):
    pred = (scores >= threshold).astype(np.int64)

    accuracy = accuracy_score(y_val, pred)
    macro_f1 = f1_score(y_val, pred, average="macro", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(
        y_val, pred, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0

    rows.append({
        "threshold": round(float(threshold), 3),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "abnormal_sensitivity": sensitivity,
        "normal_specificity": specificity,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    })

results = pd.DataFrame(rows)
out = RESULTS / "svm_threshold_validation.csv"
results.to_csv(out, index=False)

print("\n=== TOP 10 BY MACRO-F1 ===")
print(results.sort_values("macro_f1", ascending=False).head(10).to_string(index=False))

print("\n=== TOP 10 BY ABNORMAL SENSITIVITY ===")
print(
    results.sort_values("abnormal_sensitivity", ascending=False)
    .head(10).to_string(index=False)
)

print("\n=== TOP 10 BY ACCURACY ===")
print(results.sort_values("accuracy", ascending=False).head(10).to_string(index=False))

print("\nSaved:", out)
