
from pathlib import Path
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_curve, confusion_matrix, f1_score
from imblearn.combine import SMOTETomek

D = Path("outputs/datasets")
O = Path("outputs/mlp_hyperparameter_tuning_v1")
O.mkdir(parents=True, exist_ok=True)

# Load training and validation data only
with np.load(D / "traditional_train_features_raw.npz") as d:
    X, y = d["X"].copy(), d["y"].copy()
with np.load(D / "traditional_validation_features_raw.npz") as d:
    V, vy = d["X"].copy(), d["y"].copy()

# Same stratified 20,000-beat subset
idx, _ = train_test_split(
    np.arange(len(y)), train_size=20000,
    stratify=y, random_state=42
)

# Same preprocessing strategy
imp = SimpleImputer(strategy="median")
sc = StandardScaler()
A = sc.fit_transform(imp.fit_transform(X[idx])).astype(np.float32)
B = sc.transform(imp.transform(V)).astype(np.float32)

print("Training subset:", A.shape, np.bincount(y[idx]))
print("Balancing training subset only...")

A_bal, y_bal = SMOTETomek(random_state=42).fit_resample(A, y[idx])
A_bal = A_bal.astype(np.float32)

print("Balanced data:", A_bal.shape, np.bincount(y_bal))

# Tune only learning rate and L2 regularization
configs = [
    (alpha, lr)
    for alpha in [1e-5, 1e-4, 1e-3]
    for lr in [0.0005, 0.001, 0.002]
]

rows = []
n0, n1 = np.bincount(vy, minlength=2)
best_macro = -1
best_bundle = None

for alpha, lr in configs:
    name = f"MLP_a{alpha:g}_lr{lr:g}"
    print(f"\nTraining {name}...")

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        batch_size=256,
        learning_rate_init=lr,
        alpha=alpha,
        max_iter=50,
        early_stopping=False,
        random_state=42,
    )

    start = time.perf_counter()
    model.fit(A_bal, y_bal)
    train_seconds = time.perf_counter() - start

    scores = model.predict_proba(B)[:, 1]
    fpr, tpr, thresholds = roc_curve(vy, scores)

    # Select threshold for macro-F1 with specificity >= 90%
    fp, tp = fpr * n0, tpr * n1
    tn, fn = n0 - fp, n1 - tp

    f1p = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1n = 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    macro = (f1p + f1n) / 2

    valid = np.where((1 - fpr) >= 0.90)[0]
    best_idx = valid[np.argmax(macro[valid])]
    threshold = float(thresholds[best_idx])

    pred = (scores >= threshold).astype(int)
    tn2, fp2, fn2, tp2 = confusion_matrix(
        vy, pred, labels=[0, 1]
    ).ravel()

    macro_f1 = f1_score(vy, pred, average="macro")
    row = {
        "model": name,
        "alpha": alpha,
        "learning_rate": lr,
        "threshold": threshold,
        "macro_f1": macro_f1,
        "abnormal_f1": f1_score(
            vy, pred, pos_label=1, zero_division=0
        ),
        "sensitivity": tp2 / max(tp2 + fn2, 1),
        "specificity": tn2 / max(tn2 + fp2, 1),
        "TN": int(tn2), "FP": int(fp2),
        "FN": int(fn2), "TP": int(tp2),
        "train_seconds": round(train_seconds, 2),
        "iterations": int(model.n_iter_),
        "converged": model.n_iter_ < model.max_iter,
    }
    rows.append(row)
    print(row)

    bundle = {
        "imputer": imp,
        "scaler": sc,
        "model": model,
        "threshold": threshold,
        "features": 357,
        "alpha": alpha,
        "learning_rate": lr,
    }

    # Save each model separately
    joblib.dump(bundle, O / f"{name}.joblib")

    pd.DataFrame({
        "y_true": vy,
        "score": scores,
        "y_pred": pred,
    }).to_csv(O / f"{name}_validation.csv", index=False)

    if macro_f1 > best_macro:
        best_macro = macro_f1
        best_bundle = bundle
        best_row = row.copy()

# Save complete results and best model
df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
df.to_csv(O / "results.csv", index=False)

if best_bundle is not None:
    joblib.dump(best_bundle, O / "best_mlp.joblib")
    pd.DataFrame([best_row]).to_csv(O / "best_result.csv", index=False)

print("\n=== TOP MLP CONFIGURATIONS ===")
print(df.head(5).to_string(index=False))
print("\n=== BEST CONFIGURATION ===")
print(best_row)
print("\nSaved to:", O)
