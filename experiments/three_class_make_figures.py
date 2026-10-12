
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize

# =====================================================
# CONFIGURATION
# =====================================================
OUT = Path("models/3_classes_final_test_evaluation")
CLASSES = ["N", "S", "V"]
MODELS = ["RBF_SVM", "Random_Forest", "MLP"]

OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "savefig.dpi": 300,
})


def save_model_figures(name, folder):
    file = folder / "test_predictions.csv"

    if not file.exists():
        raise FileNotFoundError(
            f"Missing {file}. Run the test-evaluation program first."
        )

    df = pd.read_csv(file)

    required = {
        "y_true", "y_pred", "score_N", "score_S", "score_V"
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"{file} is missing columns: {sorted(missing)}")

    y_true = df["y_true"].to_numpy(dtype=int)
    y_pred = df["y_pred"].to_numpy(dtype=int)
    scores = df[["score_N", "score_S", "score_V"]].to_numpy()

    y_binary = label_binarize(y_true, classes=[0, 1, 2])

    # 1. Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm)
    ax.set_title(f"{name.replace('_', ' ')} — Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)

    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:,}",
                    ha="center", va="center", fontsize=9)

    fig.colorbar(im, ax=ax, label="Number of beats")
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # 2. One-vs-rest ROC curves
    fig, ax = plt.subplots(figsize=(6, 5))

    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_binary[:, i], scores[:, i])
        class_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{cls} (AUC={class_auc:.3f})")

    ax.plot([0, 1], [0, 1], "--", label="Chance")
    ax.set_title(f"{name.replace('_', ' ')} — ROC Curves")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(folder / "roc_curve.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Precision-recall curves
    fig, ax = plt.subplots(figsize=(6, 5))

    for i, cls in enumerate(CLASSES):
        precision, recall, _ = precision_recall_curve(
            y_binary[:, i], scores[:, i]
        )
        ap = average_precision_score(y_binary[:, i], scores[:, i])
        ax.plot(recall, precision, label=f"{cls} (AP={ap:.3f})")

    ax.set_title(f"{name.replace('_', ' ')} — Precision-Recall")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        folder / "precision_recall_curve.png", bbox_inches="tight"
    )
    plt.close(fig)

    print(f"Figures saved for {name}")


def save_comparison(results, column, title, ylabel, filename,
                    percent=False):
    values = results[column].to_numpy(dtype=float)
    names = results["model"].tolist()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(names, values)

    labels = [
        f"{v * 100:.2f}%" if percent else f"{v:.4f}"
        for v in values
    ]
    ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    if percent:
        ax.set_ylim(0, max(1.05, max(values) * 1.15))

    fig.tight_layout()
    fig.savefig(OUT / filename, bbox_inches="tight")
    plt.close(fig)


def main():
    # Generate each model's individual figures
    for name in MODELS:
        folder = OUT / name

        if not folder.exists():
            raise FileNotFoundError(
                f"Missing model results folder: {folder}"
            )

        save_model_figures(name, folder)

    # Load test metrics saved by Program 1
    metrics_files = [
        OUT / name / "test_metrics.csv"
        for name in MODELS
    ]

    for file in metrics_files:
        if not file.exists():
            raise FileNotFoundError(
                f"Missing {file}. Run the test-evaluation program first."
            )

    results = pd.concat(
        [pd.read_csv(file) for file in metrics_files],
        ignore_index=True,
    )

    results.to_csv(
        OUT / "classical_models_test_comparison.csv", index=False
    )

    # Overall comparison figures
    comparisons = [
        ("accuracy", "Test Accuracy Comparison",
         "Accuracy", "accuracy_comparison.png", True),
        ("macro_f1", "Macro-F1 Comparison",
         "Macro-F1", "macro_f1_comparison.png", False),
        ("macro_sensitivity", "Macro Sensitivity Comparison",
         "Sensitivity", "sensitivity_comparison.png", True),
        ("macro_specificity", "Macro Specificity Comparison",
         "Specificity", "specificity_comparison.png", True),
        ("inference_ms_per_beat", "Inference Latency Comparison",
         "Milliseconds per beat", "inference_time_comparison.png", False),
        ("model_size_mb", "Saved Model Size Comparison",
         "Model size (MB)", "model_size_comparison.png", False),
    ]

    for column, title, ylabel, filename, percent in comparisons:
        if column in results.columns:
            save_comparison(
                results, column, title, ylabel, filename, percent
            )

    # Combined micro-average ROC comparison
    fig, ax = plt.subplots(figsize=(7, 5))

    for name in MODELS:
        df = pd.read_csv(OUT / name / "test_predictions.csv")
        y_true = df["y_true"].to_numpy(dtype=int)
        scores = df[["score_N", "score_S", "score_V"]].to_numpy()
        y_binary = label_binarize(y_true, classes=[0, 1, 2])

        fpr, tpr, _ = roc_curve(y_binary.ravel(), scores.ravel())
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")

    ax.plot([0, 1], [0, 1], "--", label="Chance")
    ax.set_title("Combined Micro-Average ROC Comparison")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "combined_roc_comparison.png", bbox_inches="tight")
    plt.close(fig)

    print("\nAll three-class figures generated successfully.")
    print(f"Output folder: {OUT.resolve()}")


if __name__ == "__main__":
    main()
