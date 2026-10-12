from pathlib import Path
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, confusion_matrix, f1_score

DATA = Path("outputs/datasets")
OUT = Path("outputs/abnormal_weight_experiment_v1")
OUT.mkdir(parents=True, exist_ok=True)

tr = np.load(DATA / "traditional_train_features_raw.npz")
va = np.load(DATA / "traditional_validation_features_raw.npz")

X, y = tr["X"], tr["y"]
Xv, yv = va["X"], va["y"]

idx, _ = train_test_split(
    np.arange(len(y)), train_size=10000,
    stratify=y, random_state=42
)

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
A = scaler.fit_transform(imputer.fit_transform(X)).astype(np.float32)
B = scaler.transform(imputer.transform(Xv)).astype(np.float32)

counts = np.bincount(y[idx], minlength=2)
base = len(idx) / (2 * counts)
weights = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
results = []

for factor in weights:
    cw = {0: float(base[0]), 1: float(base[1] * factor)}
    print(f"\nAbnormal weight multiplier: {factor}")

    model = SVC(
        kernel="rbf", C=1.0, gamma="scale",
        class_weight=cw, cache_size=1000
    )

    start = time.perf_counter()
    model.fit(A[idx], y[idx])
    seconds = time.perf_counter() - start
    scores = model.decision_function(B)

    fpr, tpr, thresholds = roc_curve(yv, scores)
    n0, n1 = np.bincount(yv, minlength=2)
    fp, tp = fpr * n0, tpr * n1
    tn, fn = n0 - fp, n1 - tp

    f1_pos = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    macro = (f1_pos + f1_neg) / 2
    valid = (1 - fpr) >= 0.90

    candidates = np.where(valid)[0]
    best = candidates[np.argmax(macro[valid])]
    threshold = float(thresholds[best])
    pred = (scores >= threshold).astype(int)

    tn2, fp2, fn2, tp2 = confusion_matrix(
        yv, pred, labels=[0, 1]
    ).ravel()

    row = {
        "abnormal_weight_multiplier": factor,
        "threshold": threshold,
        "macro_f1": f1_score(yv, pred, average="macro"),
        "abnormal_f1": f1_score(yv, pred, pos_label=1),
        "sensitivity": tp2 / max(tp2 + fn2, 1),
        "specificity": tn2 / max(tn2 + fp2, 1),
        "TN": tn2, "FP": fp2, "FN": fn2, "TP": tp2,
        "train_seconds": round(seconds, 2),
    }
    results.append(row)
    print(row)

    joblib.dump(
        {"imputer": imputer, "scaler": scaler, "model": model,
         "threshold": threshold, "class_weight": cw},
        OUT / f"svm_weight_{factor}.joblib"
    )

pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)
print("\n=== RESULTS ===")
print(pd.DataFrame(results).to_string(index=False))
print(f"\nSaved to {OUT}")
