
"""CPU-friendly traditional ML tuning. Never loads test data."""

from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    confusion_matrix,
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.combine import SMOTETomek

SEED = 42
MIN_SPEC = 0.90
DATA = Path("outputs/datasets")
OUT = Path("outputs/traditional_ml_tuning_v1")
OUT.mkdir(parents=True, exist_ok=True)


def load(name):
    with np.load(DATA / f"traditional_{name}_features_raw.npz") as d:
        return {k: d[k].copy() for k in d.files}


tr = load("train")
va = load("validation")  # Test data is deliberately not loaded.
X, y, groups = tr["X"], tr["y"], tr["record_id"]
Xv, yv = va["X"], va["y"]

print("Train:", X.shape, np.bincount(y))
print("Validation:", Xv.shape, np.bincount(yv))

# Hold out entire training records for internal model selection.
splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.22, random_state=SEED
)
itr, isc = next(splitter.split(X, y, groups))
Xa, ya, ga = X[itr], y[itr], groups[itr]
Xs, ys = X[isc], y[isc]

print("Inner training records:", len(np.unique(ga)))
print("Inner scoring records:", len(np.unique(groups[isc])))


def make_model(kind, params):
    if kind == "SVM":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf", class_weight="balanced",
                cache_size=1000, **params
            )),
        ])

    if kind == "RF":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=250, class_weight="balanced_subsample",
                n_jobs=-1, random_state=SEED, **params
            )),
        ])

    return ImbPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("balance", SMOTETomek(random_state=SEED)),
        ("model", MLPClassifier(
            solver="adam", max_iter=35, early_stopping=True,
            random_state=SEED, **params
        )),
    ])


candidates = [
    ("SVM", {"C": 1, "gamma": "scale"}),
    ("SVM", {"C": 5, "gamma": "scale"}),
    ("SVM", {"C": 5, "gamma": 0.001}),
    ("RF", {"max_depth": None, "min_samples_leaf": 1}),
    ("RF", {"max_depth": 20, "min_samples_leaf": 2}),
    ("RF", {"max_depth": 30, "min_samples_leaf": 3}),
    ("MLP", {"hidden_layer_sizes": (128, 64), "alpha": 0.001}),
    ("MLP", {"hidden_layer_sizes": (64, 32), "alpha": 0.01}),
]


def scores(model, features):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    return model.decision_function(features)


def choose_threshold(y_true, score):
    best = None
    # Thresholds are chosen only from the scoring split or validation.
    thresholds = np.unique(np.quantile(score, np.linspace(0, 1, 301)))
    for threshold in thresholds:
        pred = (score >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_true, pred, labels=[0, 1]
        ).ravel()
        spec = tn / max(tn + fp, 1)
        if spec < MIN_SPEC:
            continue
        mf1 = f1_score(y_true, pred, average="macro", zero_division=0)
        candidate = (mf1, threshold, pred, tn, fp, fn, tp, spec)
        if best is None or mf1 > best[0]:
            best = candidate
    return best


# For SVM, cap the inner training set to control CPU time.
def fit_inner(kind, params):
    if kind == "SVM" and len(ya) > 10000:
        ix, _, _, _ = train_test_split(
            np.arange(len(ya)), ya, train_size=10000,
            stratify=ya, random_state=SEED
        )
        xf, yf = Xa[ix], ya[ix]
    else:
        xf, yf = Xa, ya

    model = make_model(kind, params)
    start = time.perf_counter()
    model.fit(xf, yf)
    elapsed = time.perf_counter() - start
    return model, elapsed


rows = []
for i, (kind, params) in enumerate(candidates, 1):
    print(f"\n[{i}/{len(candidates)}] {kind}: {params}", flush=True)
    try:
        model, elapsed = fit_inner(kind, params)
        result = choose_threshold(ys, scores(model, Xs))

        if result is None:
            print("No threshold met specificity constraint.")
            continue

        mf1, threshold, pred, tn, fp, fn, tp, spec = result
        row = {
            "model": kind,
            "params": json.dumps(params),
            "inner_macro_f1": mf1,
            "inner_specificity": spec,
            "inner_sensitivity": tp / max(tp + fn, 1),
            "inner_threshold": threshold,
            "inner_train_seconds": elapsed,
        }
        rows.append(row)
        print(
            f"Macro-F1={mf1:.4f} | specificity={spec:.4f} | "
            f"sensitivity={row['inner_sensitivity']:.4f} | "
            f"time={elapsed:.1f}s"
        )
    except Exception as e:
        print(f"Candidate failed: {e}")

if not rows:
    raise RuntimeError("No candidate met the specificity constraint.")

results = pd.DataFrame(rows).sort_values(
    ["inner_macro_f1", "inner_sensitivity"], ascending=False
)
results.to_csv(OUT / "inner_tuning_results.csv", index=False)
print("\nInner ranking:\n", results.to_string(index=False))

# Refit the selected configuration on all training records.
best = results.iloc[0]
kind = best["model"]
params = json.loads(best["params"])
final_model = make_model(kind, params)

if kind == "SVM" and len(y) > 10000:
    ix, _, _, _ = train_test_split(
        np.arange(len(y)), y, train_size=10000,
        stratify=y, random_state=SEED
    )
    final_model.fit(X[ix], y[ix])
else:
    final_model.fit(X, y)

# Choose operating threshold on validation only.
val_score = scores(final_model, Xv)
selected = choose_threshold(yv, val_score)
if selected is None:
    raise RuntimeError("No validation threshold met specificity >= 90%.")

mf1, threshold, pred, tn, fp, fn, tp, spec = selected
report = {
    "model": kind,
    "params": params,
    "threshold": float(threshold),
    "validation_accuracy": float(accuracy_score(yv, pred)),
    "validation_macro_f1": float(mf1),
    "validation_abnormal_precision": float(
        precision_score(yv, pred, zero_division=0)
    ),
    "validation_abnormal_sensitivity": float(
        recall_score(yv, pred, zero_division=0)
    ),
    "validation_specificity": float(spec),
    "validation_confusion_matrix_TN_FP_FN_TP": [int(tn), int(fp), int(fn), int(tp)],
    "note": "Validation-selected threshold; not an unbiased final test estimate."
}

joblib.dump(final_model, OUT / "selected_model.joblib")
(OUT / "selected_threshold.json").write_text(
    json.dumps(report, indent=2)
)
pd.DataFrame({
    "true_label": yv,
    "score": val_score,
    "predicted_label": pred,
    "record_id": va["record_id"],
}).to_csv(OUT / "validation_predictions.csv", index=False)

print("\nSELECTED MODEL:", json.dumps(report, indent=2))
print("\nSaved to:", OUT.resolve())
