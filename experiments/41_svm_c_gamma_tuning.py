from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, confusion_matrix, f1_score

D = Path("outputs/datasets")
O = Path("outputs/svm_c_gamma_v1")
O.mkdir(parents=True, exist_ok=True)

tr = np.load(D / "traditional_train_features_raw.npz")
va = np.load(D / "traditional_validation_features_raw.npz")
X, y, V, vy = tr["X"], tr["y"], va["X"], va["y"]

idx, _ = train_test_split(
    np.arange(len(y)), train_size=10000,
    stratify=y, random_state=42
)
imp = SimpleImputer(strategy="median")
sc = StandardScaler()
A = sc.fit_transform(imp.fit_transform(X)).astype(np.float32)
B = sc.transform(imp.transform(V)).astype(np.float32)

configs = [
    (0.5, "scale"), (1, "scale"), (2, "scale"),
    (5, "scale"), (1, 0.001), (2, 0.001),
    (5, 0.001), (1, 0.0003), (2, 0.0003),
    (5, 0.0003),
]
rows = []
n0, n1 = np.bincount(vy, minlength=2)

for C, gamma in configs:
    print(f"\nC={C}, gamma={gamma}")
    model = SVC(
        kernel="rbf", C=C, gamma=gamma,
        class_weight="balanced", cache_size=1000
    )
    start = time.perf_counter()
    model.fit(A[idx], y[idx])
    elapsed = time.perf_counter() - start
    scores = model.decision_function(B)

    fpr, tpr, th = roc_curve(vy, scores)
    fp, tp = fpr*n0, tpr*n1
    tn, fn = n0-fp, n1-tp
    f1p = 2*tp / np.maximum(2*tp+fp+fn, 1)
    f1n = 2*tn / np.maximum(2*tn+fp+fn, 1)
    macro = (f1p+f1n)/2
    valid = (1-fpr) >= 0.90
    candidates = np.where(valid)[0]
    best = candidates[np.argmax(macro[valid])]
    threshold = float(th[best])
    pred = (scores >= threshold).astype(int)
    tn2, fp2, fn2, tp2 = confusion_matrix(
        vy, pred, labels=[0, 1]
    ).ravel()

    row = {
        "C": C, "gamma": str(gamma), "threshold": threshold,
        "macro_f1": f1_score(vy, pred, average="macro"),
        "abnormal_f1": f1_score(vy, pred, pos_label=1),
        "sensitivity": tp2/max(tp2+fn2, 1),
        "specificity": tn2/max(tn2+fp2, 1),
        "TN": tn2, "FP": fp2, "FN": fn2, "TP": tp2,
        "seconds": round(elapsed, 2),
    }
    rows.append(row)
    print(row)

pd.DataFrame(rows).to_csv(O / "results.csv", index=False)
print("\n=== RESULTS SORTED BY MACRO-F1 ===")
print(pd.DataFrame(rows).sort_values(
    ["macro_f1", "sensitivity"], ascending=False
).to_string(index=False))
print(f"\nSaved to {O}")
