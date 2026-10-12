from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix
)
from sklearn.metrics import roc_curve

DATA = Path("outputs/datasets")
OUT = Path("outputs/traditional_ml_feature_ablation_v1")
OUT.mkdir(parents=True, exist_ok=True)

tr = np.load(DATA / "traditional_train_features_raw.npz")
va = np.load(DATA / "traditional_validation_features_raw.npz")

X_train, y_train = tr["X"], tr["y"]
X_val, y_val = va["X"], va["y"]

# One identical stratified subset for all feature sets.
idx, _ = train_test_split(
    np.arange(len(y_train)),
    train_size=10000,
    stratify=y_train,
    random_state=42,
)

# 178 features per lead; final column is RR.
feature_sets = {
    "both_leads_rr": (list(range(357)),),
    "MLII_rr": (list(range(178)) + [356],),
    "MLII_only": (list(range(178)),),
}

results = []

for name, (cols,) in feature_sets.items():
    print(f"\nRunning {name}...")
    cols = np.asarray(cols, dtype=int)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    A = imputer.fit_transform(X_train[:, cols])
    B = imputer.transform(X_val[:, cols])
    A = scaler.fit_transform(A).astype(np.float32)
    B = scaler.transform(B).astype(np.float32)

    model = SVC(
        kernel="rbf", C=1.0, gamma="scale",
        class_weight="balanced", cache_size=1000
    )

    start = time.perf_counter()
    model.fit(A[idx], y_train[idx])
    train_seconds = time.perf_counter() - start

    scores = model.decision_function(B)
    fpr, tpr, thresholds = roc_curve(y_val, scores)

    # Choose the validation threshold with best macro-F1
    # among thresholds achieving at least 90% specificity.
    n0, n1 = np.bincount(y_val, minlength=2)
    fp = np.rint(fpr * n0)
    tp = np.rint(tpr * n1)
    tn, fn = n0 - fp, n1 - tp

    f1_pos = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    macro = (f1_pos + f1_neg) / 2
    valid = (1 - fpr) >= 0.90

    if not valid.any():
        raise RuntimeError("No threshold meets 90% specificity.")

    candidates = np.where(valid)[0]
    best = candidates[np.argmax(macro[valid])]
    threshold = float(thresholds[best])

    pred = (scores >= threshold).astype(int)
    tn2, fp2, fn2, tp2 = confusion_matrix(
        y_val, pred, labels=[0, 1]
    ).ravel()

    row = {
        "feature_set": name,
        "n_features": len(cols),
        "threshold": threshold,
        "accuracy": accuracy_score(y_val, pred),
        "macro_f1": f1_score(y_val, pred, average="macro"),
        "abnormal_f1": f1_score(y_val, pred, pos_label=1),
        "sensitivity": tp2 / max(tp2 + fn2, 1),
        "specificity": tn2 / max(tn2 + fp2, 1),
        "TN": int(tn2), "FP": int(fp2),
        "FN": int(fn2), "TP": int(tp2),
        "train_seconds": round(train_seconds, 2),
    }
    results.append(row)

    joblib.dump(
        {"imputer": imputer, "scaler": scaler, "model": model,
         "columns": cols, "threshold": threshold},
        OUT / f"{name}.joblib"
    )
    pd.DataFrame({
        "y_true": y_val, "score": scores, "y_pred": pred
    }).to_csv(OUT / f"{name}_validation_predictions.csv", index=False)

    print(row)

df = pd.DataFrame(results)
df.to_csv(OUT / "results.csv", index=False)
print("\n=== FEATURE ABLATION RESULTS ===")
print(df.to_string(index=False))
print(f"\nSaved results to {OUT}")
