
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
RESULTS = ROOT / "outputs" / "results"
CHECKPOINTS = ROOT / "outputs" / "checkpoints"
RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

train = np.load(DATA / "train_binary_smote_final.npz")
val = np.load(DATA / "validation_binary.npz")

X_train = train["X"].astype(np.float32)
y_train = train["y"].astype(np.int64)
X_val = val["X"].astype(np.float32)
y_val = val["y"].astype(np.int64)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight=None,
        cache_size=512
    ))
])

print("Training RBF-SVM on CPU...")
start = time.perf_counter()
model.fit(X_train, y_train)
train_time = time.perf_counter() - start

start = time.perf_counter()
pred = model.predict(X_val)
infer_time = time.perf_counter() - start

cm = confusion_matrix(y_val, pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

metrics = {
    "model": "RBF-SVM",
    "accuracy": accuracy_score(y_val, pred),
    "macro_f1": f1_score(y_val, pred, average="macro"),
    "abnormal_sensitivity": tp / (tp + fn) if tp + fn else 0,
    "normal_specificity": tn / (tn + fp) if tn + fp else 0,
    "train_seconds": train_time,
    "inference_ms_per_beat": infer_time / len(y_val) * 1000,
    "TN": tn, "FP": fp, "FN": fn, "TP": tp
}

joblib.dump(model, CHECKPOINTS / "binary_svm_rbf_final.joblib")
pd.DataFrame([metrics]).to_csv(
    RESULTS / "binary_svm_rbf_validation.csv", index=False
)

print(pd.Series(metrics))
print("\nValidation classification report:")
print(classification_report(
    y_val, pred, target_names=["Normal", "Abnormal"],
    zero_division=0
))
print("\nSaved model and validation metrics.")
print("Test set was not used.")
