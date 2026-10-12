
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import confusion_matrix, f1_score

O = Path("outputs/mlp_hyperparameter_tuning_v1")
MODEL = O / "MLP_a0.0001_lr0.001.joblib"
PRED = O / "MLP_a0.0001_lr0.001_validation.csv"

bundle = joblib.load(MODEL)
df = pd.read_csv(PRED)

y = df["y_true"].to_numpy().astype(int)
scores = df["score"].to_numpy()

rows = []

for target in [0.90, 0.92, 0.95]:
    # Find thresholds that satisfy the specificity target
    candidates = np.unique(scores)
    best = None

    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()

        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)

        if specificity < target:
            continue

        macro = f1_score(y, pred, average="macro")
        abnormal_f1 = f1_score(
            y, pred, pos_label=1, zero_division=0
        )

        row = {
            "target_specificity": target,
            "threshold": float(threshold),
            "macro_f1": macro,
            "abnormal_f1": abnormal_f1,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        }

        if best is None or macro > best["macro_f1"]:
            best = row

    if best is not None:
        rows.append(best)

result = pd.DataFrame(rows)
result.to_csv(O / "threshold_analysis.csv", index=False)

print("\n=== THRESHOLD COMPARISON ===")
print(result.to_string(index=False))
print("\nSaved:", O / "threshold_analysis.csv")
