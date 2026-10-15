from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path.cwd()
OUT = ROOT / "Final_Results" / "Confusion_Matrices"
OUT.mkdir(parents=True, exist_ok=True)

CLASSICAL = ROOT / "outputs" / "classical_twolead_controlled_v1"
MODEL_ROOT = ROOT / "outputs" / "models"

TASKS = {
    "binary": {
        "labels": [0, 1],
        "names": ["Normal (N)", "Abnormal (S+V)"],
        "files": {
            "RBF_SVM": CLASSICAL / "binary_RBF_SVM_predictions.csv",
            "Random_Forest": CLASSICAL / "binary_Random_Forest_predictions.csv",
            "MLP": CLASSICAL / "binary_MLP_predictions.csv",
        },
        "folders": {
            "2D_CNN_STFT": "binary_2dcnn_stft_v1",
            "InceptionTime": "binary_inceptiontime_2lead_v1",
            "ResNet18_1D": "binary_resnet18_2lead_v1",
            "BiLSTM": "binary_bilstm_2lead_v1",
        },
    },
    "three_class": {
        "labels": [0, 1, 2],
        "names": ["N", "S", "V"],
        "files": {
            "RBF_SVM": CLASSICAL / "three_class_RBF_SVM_predictions.csv",
            "Random_Forest": CLASSICAL / "three_class_Random_Forest_predictions.csv",
            "MLP": CLASSICAL / "three_class_MLP_predictions.csv",
        },
        "folders": {
            "2D_CNN_STFT": "cnn2d_stft_mlii_v1",
            "InceptionTime": "inceptiontime_mlii_v1",
            "ResNet18_1D": "resnet18_mlii_v1",
            "BiLSTM": "multiclass_bilstm_2lead_v1",
        },
    },
}

summary = []

def save_matrix(model, task, matrix, names):
    stem = f"{task}_{model}"
    pd.DataFrame(
        matrix,
        index=[f"True_{n}" for n in names],
        columns=[f"Pred_{n}" for n in names],
    ).to_csv(OUT / f"{stem}_counts.csv")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{model.replace('_', ' ')} - {task.replace('_', ' ').title()}")

    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j, i, f"{matrix[i, j]:,}",
                ha="center", va="center",
                color="white" if matrix[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stem

for task, cfg in TASKS.items():
    labels, names = cfg["labels"], cfg["names"]

    for model, path in cfg["files"].items():
        if not path.exists():
            print(f"WARNING: Missing prediction file: {path}")
            continue

        df = pd.read_csv(path)
        y_true = df["true_label"].astype(int)
        y_pred = df["predicted_label"].astype(int)
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        stem = save_matrix(model, task, matrix, names)

        report = classification_report(
            y_true, y_pred,
            labels=labels,
            target_names=names,
            output_dict=True,
            zero_division=0,
        )
        summary.append({
            "task": task,
            "model": model,
            "test_beats": len(df),
            "accuracy": report["accuracy"],
            "macro_f1": report["macro avg"]["f1-score"],
            "matrix_csv": f"{stem}_counts.csv",
        })

    for model, folder in cfg["folders"].items():
        metrics_path = MODEL_ROOT / folder / "test_metrics.json"
        if not metrics_path.exists():
            print(f"WARNING: Missing metrics file: {metrics_path}")
            continue

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        matrix = (
            metrics.get("test_confusion_matrix")
            or metrics.get("confusion_matrix_rows_true_cols_pred")
            or metrics.get("confusion_matrix")
        )

        if matrix is None:
            print(f"WARNING: No saved confusion matrix in {metrics_path}")
            continue

        import numpy as np
        matrix = np.asarray(matrix, dtype=int)
        if matrix.shape != (len(labels), len(labels)):
            print(f"WARNING: Unexpected matrix shape for {model}/{task}: {matrix.shape}")
            continue

        stem = save_matrix(model, task, matrix, names)
        total = int(matrix.sum())

        summary.append({
            "task": task,
            "model": model,
            "test_beats": total,
            "accuracy": float(matrix.trace() / total) if total else None,
            "macro_f1": metrics.get("test_macro_f1"),
            "matrix_csv": f"{stem}_counts.csv",
        })

summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUT / "confusion_matrix_audit.csv", index=False)

print("\n========== COMPLETED ==========")
print(f"Output folder: {OUT}")
print(f"Matrices generated: {len(summary_df)}")
if not summary_df.empty:
    print(summary_df.to_string(index=False))
