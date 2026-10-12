
from pathlib import Path
import json, time, warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    average_precision_score, roc_curve, precision_recall_curve
)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
TRAD = ROOT / "outputs" / "traditional_ml_final"
MLP_PATH = ROOT / "outputs" / "mlp_hyperparameter_tuning_v1" / "MLP_a0.0001_lr0.001.joblib"
OUT = ROOT / "models" / "final_test_evaluation"
OUT.mkdir(parents=True, exist_ok=True)

# Load the same held-out test set for all three models.
with np.load(DATA / "traditional_test_features_raw.npz") as d:
    X_raw, y = d["X"].copy(), d["y"].astype(int)

if X_raw.ndim != 2 or len(X_raw) != len(y):
    raise ValueError(f"Unexpected test shapes: X={X_raw.shape}, y={y.shape}")
if not set(np.unique(y)).issubset({0, 1}):
    raise ValueError("Expected binary labels: 0=Normal, 1=Abnormal")

print("Test shape:", X_raw.shape)
print("Labels [Normal, Abnormal]:", np.bincount(y, minlength=2))

# Saved training-fitted preprocessing for the traditional SVM and RF.
imputer = joblib.load(TRAD / "imputer.joblib")
scaler = joblib.load(TRAD / "scaler.joblib")
X_trad = scaler.transform(imputer.transform(X_raw)).astype(np.float32)

svm = joblib.load(TRAD / "SVM_RBF.joblib")
rf = joblib.load(TRAD / "Random_Forest.joblib")

# The selected MLP bundle contains its own preprocessing and threshold.
bundle = joblib.load(MLP_PATH)
mlp = bundle["model"]
mlp_threshold = float(bundle["threshold"])
X_mlp = bundle["scaler"].transform(
    bundle["imputer"].transform(X_raw)
).astype(np.float32)

models = [
    {
        "name": "RBF_SVM",
        "model": svm,
        "X": X_trad,
        "score_fn": lambda m, X: m.decision_function(X),
        "threshold": 0.0,  # SVC default decision boundary
        "artifact": TRAD / "SVM_RBF.joblib",
        "complexity": lambda m: int(m.support_vectors_.shape[0]),
        "complexity_name": "support_vectors"
    },
    {
        "name": "Random_Forest",
        "model": rf,
        "X": X_trad,
        "score_fn": lambda m, X: m.predict_proba(X)[:, 1],
        "threshold": 0.25,  # threshold defined in the original experiment
        "artifact": TRAD / "Random_Forest.joblib",
        "complexity": lambda m: int(sum(t.tree_.node_count for t in m.estimators_)),
        "complexity_name": "total_tree_nodes"
    },
    {
        "name": "MLP",
        "model": mlp,
        "X": X_mlp,
        "score_fn": lambda m, X: m.predict_proba(X)[:, 1],
        "threshold": mlp_threshold,
        "artifact": MLP_PATH,
        "complexity": lambda m: int(
            sum(w.size for w in m.coefs_) +
            sum(b.size for b in m.intercepts_)
        ),
        "complexity_name": "trainable_parameters"
    }
]

rows = []
all_curves = {}

for cfg in models:
    name, model, X = cfg["name"], cfg["model"], cfg["X"]
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)

    # Measure inference on CPU, without including plotting or file I/O.
    score = None
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        score = np.asarray(cfg["score_fn"](model, X)).reshape(-1)
        times.append(time.perf_counter() - t0)

    pred = (score >= cfg["threshold"]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    row = {
        "model": name,
        "test_samples": len(y),
        "features": X.shape[1],
        "threshold": cfg["threshold"],
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "abnormal_precision": precision_score(y, pred, zero_division=0),
        "abnormal_sensitivity": tp / (tp + fn) if tp + fn else 0,
        "normal_specificity": tn / (tn + fp) if tn + fp else 0,
        "roc_auc": roc_auc_score(y, score),
        "average_precision": average_precision_score(y, score),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "inference_seconds_median_of_3": float(np.median(times)),
        "inference_ms_per_beat": float(np.median(times) * 1000 / len(y)),
        "artifact_size_MB": cfg["artifact"].stat().st_size / (1024**2),
        cfg["complexity_name"]: cfg["complexity"](model)
    }
    rows.append(row)
    all_curves[name] = score

    pd.DataFrame({
        "y_true": y, "score": score, "y_pred": pred
    }).to_csv(folder / "test_predictions.csv", index=False)

    with open(folder / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(
            y, pred, labels=[0, 1],
            target_names=["Normal", "Abnormal"],
            digits=4, zero_division=0
        ))

    # Confusion matrix image
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Normal", "Abnormal"],
        yticklabels=["Normal", "Abnormal"],
        xlabel="Predicted label", ylabel="True label",
        title=f"{name}: Confusion Matrix"
    )
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", dpi=220)
    plt.close(fig)

    # ROC and precision-recall curves
    fpr, tpr, _ = roc_curve(y, score)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, label=f"AUC = {row['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", label="Chance")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title=f"{name}: ROC Curve")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(folder / "roc_curve.png", dpi=220)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y, score)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(recall, precision,
            label=f"Average precision = {row['average_precision']:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision",
           title=f"{name}: Precision-Recall Curve")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(folder / "precision_recall_curve.png", dpi=220)
    plt.close(fig)

    pd.DataFrame([row]).to_csv(folder / "test_metrics.csv", index=False)
    print(f"\n{name}")
    print(json.dumps(row, indent=2))

# Consolidated metrics
df = pd.DataFrame(rows)
df.to_csv(OUT / "classical_models_test_comparison.csv", index=False)
with open(OUT / "classical_models_test_comparison.json", "w") as f:
    json.dump(rows, f, indent=2)

# Comparison plots
for metric, label, filename in [
    ("accuracy", "Accuracy", "accuracy_comparison.png"),
    ("macro_f1", "Macro-F1", "macro_f1_comparison.png"),
    ("abnormal_sensitivity", "Abnormal Sensitivity", "sensitivity_comparison.png"),
    ("normal_specificity", "Normal Specificity", "specificity_comparison.png"),
    ("inference_ms_per_beat", "Inference (ms/beat)", "inference_time_comparison.png"),
    ("artifact_size_MB", "Saved artifact size (MB)", "model_size_comparison.png")
]:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(df["model"], df[metric])
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set_ylabel(label)
    ax.set_title(f"Classical Models: {label}")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=220)
    plt.close(fig)

# Overlay ROC curves for direct comparison
fig, ax = plt.subplots(figsize=(6.5, 5))
for name, score in all_curves.items():
    fpr, tpr, _ = roc_curve(y, score)
    auc = roc_auc_score(y, score)
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], "--", label="Chance")
ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
       title="RBF-SVM vs Random Forest vs MLP: ROC")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "combined_roc_comparison.png", dpi=220)
plt.close(fig)

print("\n=== FINAL CLASSICAL MODEL TEST COMPARISON ===")
print(df.to_string(index=False))
print("\nAll reports and images saved to:", OUT)
