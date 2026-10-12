
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

O = Path("outputs/mlp_hyperparameter_tuning_v1")
P = O / "MLP_a0.0001_lr0.001_validation.csv"
OUT = O / "score_diagnostics.txt"

df = pd.read_csv(P)
y = df["y_true"].to_numpy().astype(int)
s = df["score"].to_numpy()

normal = s[y == 0]
abnormal = s[y == 1]
threshold = 0.4136758745

print("=== SCORE SEPARATION ===")
print(f"ROC-AUC: {roc_auc_score(y, s):.4f}")
print(f"Average precision: {average_precision_score(y, s):.4f}")

for name, scores in [
    ("Normal", normal),
    ("Abnormal", abnormal),
]:
    print(f"\n{name}: n={len(scores)}")
    print(f"Mean:   {scores.mean():.4f}")
    print(f"Median: {np.median(scores):.4f}")
    for q in [10, 25, 50, 75, 90]:
        print(f"{q}th percentile: {np.percentile(scores, q):.4f}")

print("\n=== SCORE OVERLAP AT CURRENT THRESHOLD ===")
print(f"Threshold: {threshold:.6f}")
print(
    "Abnormal beats scoring below threshold:",
    f"{100*np.mean(abnormal < threshold):.2f}%"
)
print(
    "Normal beats scoring at/above threshold:",
    f"{100*np.mean(normal >= threshold):.2f}%"
)

print("\n=== SENSITIVITY/SPECIFICITY TRADE-OFF ===")
rows = []
for target in [0.90, 0.92, 0.95]:
    candidates = np.unique(s)
    best = None

    for t in candidates:
        pred = (s >= t).astype(int)
        tn = np.sum((y == 0) & (pred == 0))
        fp = np.sum((y == 0) & (pred == 1))
        fn = np.sum((y == 1) & (pred == 0))
        tp = np.sum((y == 1) & (pred == 1))

        spec = tn / max(tn + fp, 1)
        sens = tp / max(tp + fn, 1)
        if spec < target:
            continue

        f1_normal = 2*tn / max(2*tn + fp + fn, 1)
        f1_abnormal = 2*tp / max(2*tp + fp + fn, 1)
        macro = (f1_normal + f1_abnormal) / 2

        row = {
            "target_spec": target,
            "threshold": t,
            "macro_f1": macro,
            "sensitivity": sens,
            "specificity": spec,
            "FN": fn,
            "FP": fp,
        }
        if best is None or macro > best["macro_f1"]:
            best = row

    if best:
        rows.append(best)

result = pd.DataFrame(rows)
print(result.to_string(index=False))

with open(OUT, "w", encoding="utf-8") as f:
    f.write("ROC-AUC: " + str(roc_auc_score(y, s)) + "\n")
    f.write("Average precision: " + str(
        average_precision_score(y, s)
    ) + "\n\n")
    f.write(result.to_string(index=False))

print("\nSaved diagnostics to:", OUT)
