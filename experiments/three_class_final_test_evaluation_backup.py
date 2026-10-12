
from pathlib import Path
from time import perf_counter
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

# ==========================================================
# CONFIGURATION
# ==========================================================
DATA = Path("outputs/datasets")

VALIDATION_FILE = Path(
    "outputs/rr_feature_imbalance_experiment/validation_candidates.csv"
)

OUT = Path("models/3_classes_final_test_evaluation")

CLASSES = ["N", "S", "V"]
LABEL_MAP = {"N": 0, "S": 1, "V": 2}
SEED = 42
FS = 360.0
LOCAL_WINDOW = 5

RESAMPLING = {
    "moderate": {0: 8000, 1: 2500, 2: 3000},
    "strong": {0: 8000, 1: 5000, 2: 5000},
}

FAMILIES = {
    "RBF_SVM": "RBF_SVM_OvR",
    "Random_Forest": "Random_Forest",
    "MLP": "MLP",
}

OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "savefig.dpi": 300,
})


# ==========================================================
# RR FEATURE EXTRACTION
# ==========================================================
def make_rhythm_features(record_ids, sample_indices):
    record_ids = record_ids.astype(str)
    sample_indices = sample_indices.astype(np.float64)

    n = len(record_ids)

    prev_rr = np.full(n, np.nan, dtype=np.float32)
    next_rr = np.full(n, np.nan, dtype=np.float32)
    local_rr = np.full(n, np.nan, dtype=np.float32)

    for record in np.unique(record_ids):
        record_indices = np.flatnonzero(record_ids == record)
        order = record_indices[
            np.argsort(sample_indices[record_indices])
        ]

        intervals = np.diff(sample_indices[order]) / FS

        if len(intervals) == 0:
            continue

        prev_rr[order[1:]] = intervals
        next_rr[order[:-1]] = intervals

        half_window = max(1, LOCAL_WINDOW // 2)

        for pos in range(len(order)):
            left = max(0, pos - half_window)
            right = min(len(intervals), pos + half_window + 1)

            nearby = intervals[left:right]
            nearby = nearby[np.isfinite(nearby) & (nearby > 0)]

            if len(nearby):
                local_rr[order[pos]] = np.median(nearby)

    prev_ratio = np.divide(
        prev_rr,
        local_rr,
        out=np.full(n, np.nan, dtype=np.float32),
        where=np.isfinite(local_rr) & (local_rr > 0),
    )

    next_ratio = np.divide(
        next_rr,
        local_rr,
        out=np.full(n, np.nan, dtype=np.float32),
        where=np.isfinite(local_rr) & (local_rr > 0),
    )

    return np.column_stack([
        prev_rr,
        next_rr,
        local_rr,
        prev_ratio,
        next_ratio,
    ]).astype(np.float32)


def load_split(filename):
    path = DATA / filename

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        required = {"X", "y", "record_id", "sample_index"}
        missing = required - set(data.files)

        if missing:
            raise ValueError(
                f"{filename} is missing arrays: {sorted(missing)}"
            )

        X = data["X"].astype(np.float32)
        labels = data["y"].astype(str)
        record_ids = data["record_id"].astype(str)
        sample_indices = data["sample_index"].astype(np.float64)

    if not (
        len(X) == len(labels)
        == len(record_ids) == len(sample_indices)
    ):
        raise ValueError(f"Array lengths do not match in {filename}")

    rhythm = make_rhythm_features(record_ids, sample_indices)
    X = np.concatenate([X, rhythm], axis=1)

    keep = np.isin(labels, CLASSES)
    X = X[keep]
    y = np.array(
        [LABEL_MAP[label] for label in labels[keep]],
        dtype=np.int64,
    )

    return X, y


# ==========================================================
# TRAINING RESAMPLING
# ==========================================================
def resample_training(X, y, targets):
    rng = np.random.default_rng(SEED)
    chosen = []

    for cls in range(3):
        available = np.flatnonzero(y == cls)

        if len(available) == 0:
            raise ValueError(f"No training samples for class {cls}")

        target = targets[cls]
        indices = rng.choice(
            available,
            size=target,
            replace=(target > len(available)),
        )
        chosen.append(indices)

    indices = np.concatenate(chosen)
    rng.shuffle(indices)

    return X[indices], y[indices]


# ==========================================================
# MODEL DEFINITIONS
# ==========================================================
def build_model(family, setting):
    if family == "RBF_SVM":
        return OneVsRestClassifier(
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight=(
                    "balanced" if setting == "class_weighted" else None
                ),
                cache_size=1000,
            ),
            n_jobs=1,
        )

    if family == "Random_Forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_features="log2",
            min_samples_leaf=2,
            class_weight=(
                "balanced_subsample"
                if setting == "class_weighted"
                else None
            ),
            random_state=SEED,
            n_jobs=-1,
        )

    if family == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=60,
            early_stopping=False,
            random_state=SEED,
            verbose=False,
        )

    raise ValueError(f"Unknown model family: {family}")


# ==========================================================
# SCORES FOR ROC AND PRECISION-RECALL
# ==========================================================
def get_class_scores(model, X):
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
    else:
        raise ValueError("Model cannot produce ROC/PR scores.")

    scores = np.asarray(scores)

    if scores.ndim != 2 or scores.shape[1] != len(CLASSES):
        raise ValueError(
            f"Expected score matrix (n_samples, 3), got {scores.shape}"
        )

    return scores


# ==========================================================
# SAVE INDIVIDUAL MODEL FIGURES
# ==========================================================
def save_model_figures(model_name, y_true, y_pred, scores, folder):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    # Confusion matrix: counts
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm)

    ax.set_title(f"{model_name.replace('_', ' ')} Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)

    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center", fontsize=9,
            )

    fig.colorbar(image, ax=ax, label="Number of beats")
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # Multiclass ROC: one-vs-rest curves
    y_binary = label_binarize(y_true, classes=[0, 1, 2])

    fig, ax = plt.subplots(figsize=(6, 5))

    for i, class_name in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_binary[:, i], scores[:, i])
        class_auc = auc(fpr, tpr)
        ax.plot(
            fpr, tpr,
            label=f"{class_name} (AUC={class_auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    ax.set_title(f"{model_name.replace('_', ' ')} ROC Curves")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(folder / "roc_curve.png", bbox_inches="tight")
    plt.close(fig)

    # Multiclass precision-recall curves
    fig, ax = plt.subplots(figsize=(6, 5))

    for i, class_name in enumerate(CLASSES):
        precision, recall, _ = precision_recall_curve(
            y_binary[:, i], scores[:, i]
        )
        ap = average_precision_score(y_binary[:, i], scores[:, i])
        ax.plot(
            recall, precision,
            label=f"{class_name} (AP={ap:.3f})",
        )

    ax.set_title(
        f"{model_name.replace('_', ' ')} Precision-Recall Curves"
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        folder / "precision_recall_curve.png",
        bbox_inches="tight",
    )
    plt.close(fig)


# ==========================================================
# MAIN EVALUATION
# ==========================================================
def main():
    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(
            f"Validation ranking not found: {VALIDATION_FILE}"
        )

    ranking = pd.read_csv(VALIDATION_FILE)

    required_columns = {
        "model",
        "setting",
        "validation_macro_f1",
        "validation_S_recall",
        "selection_score",
    }

    missing = required_columns - set(ranking.columns)
    if missing:
        raise ValueError(
            f"Validation CSV is missing columns: {sorted(missing)}"
        )

    selected = {}

    for family, ranking_name in FAMILIES.items():
        candidates = ranking[ranking["model"] == ranking_name]

        if candidates.empty:
            raise ValueError(f"No candidates found for {ranking_name}")

        selected[family] = candidates.sort_values(
            "selection_score", ascending=False
        ).iloc[0]

    print("\nSELECTED CONFIGURATIONS — VALIDATION ONLY")
    for family, row in selected.items():
        print(
            f"{family}: {row['setting']} | "
            f"Validation Macro-F1={row['validation_macro_f1']:.4f} | "
            f"Validation S sensitivity={row['validation_S_recall']:.4f}"
        )

    print("\nLoading training split...", flush=True)
    X_train_raw, y_train = load_split("train_raw.npz")

    print("Loading held-out test split...", flush=True)
    X_test_raw, y_test = load_split("test_raw.npz")

    if X_train_raw.shape[1] != 329 or X_test_raw.shape[1] != 329:
        raise ValueError("Expected 329 features per beat.")

    print("Training counts:", dict(zip(
        CLASSES, np.bincount(y_train, minlength=3)
    )))
    print("Test counts:", dict(zip(
        CLASSES, np.bincount(y_test, minlength=3)
    )))

    # Fit preprocessing only on training data.
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train_raw)
    X_test_imp = imputer.transform(X_test_raw)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_imp).astype(np.float32)
    X_test = scaler.transform(X_test_imp).astype(np.float32)

    summary_rows = []
    all_reports = {}
    combined_scores = {}

    for family, selected_row in selected.items():
        setting = str(selected_row["setting"])
        model_folder = OUT / family
        model_folder.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 65)
        print(f"FINAL TEST: {family} | {setting}")
        print("=" * 65, flush=True)

        X_fit = X_train
        y_fit = y_train

        if setting in ("moderate_resampling", "strong_resampling"):
            level = (
                "moderate"
                if setting == "moderate_resampling"
                else "strong"
            )
            X_fit, y_fit = resample_training(
                X_train, y_train, RESAMPLING[level]
            )

            print(
                "Resampled counts:",
                dict(zip(CLASSES, np.bincount(y_fit, minlength=3))),
            )

        model = build_model(family, setting)

        sample_weight = None
        if family == "MLP" and setting == "class_weighted":
            sample_weight = compute_sample_weight(
                class_weight="balanced",
                y=y_fit,
            )

        start = perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)

            if sample_weight is None:
                model.fit(X_fit, y_fit)
            else:
                model.fit(
                    X_fit, y_fit, sample_weight=sample_weight
                )

        train_seconds = perf_counter() - start

        start = perf_counter()
        y_pred = model.predict(X_test)
        inference_seconds = perf_counter() - start

        scores = get_class_scores(model, X_test)
        combined_scores[family] = scores

        accuracy = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(
            y_test, y_pred, average="macro",
            labels=[0, 1, 2], zero_division=0,
        )
        weighted_f1 = f1_score(
            y_test, y_pred, average="weighted",
            labels=[0, 1, 2], zero_division=0,
        )

        report_text = classification_report(
            y_test, y_pred,
            labels=[0, 1, 2],
            target_names=CLASSES,
            zero_division=0,
        )
        report = classification_report(
            y_test, y_pred,
            labels=[0, 1, 2],
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        )

        (model_folder / "classification_report.txt").write_text(
            report_text, encoding="utf-8"
        )

        # One-vs-rest class sensitivity and specificity.
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        sensitivities = {}
        specificities = {}

        for i, class_name in enumerate(CLASSES):
            tp = cm[i, i]
            fn = cm[i, :].sum() - tp
            fp = cm[:, i].sum() - tp
            tn = cm.sum() - tp - fn - fp

            sensitivities[class_name] = (
                float(tp / (tp + fn)) if tp + fn else 0.0
            )
            specificities[class_name] = (
                float(tn / (tn + fp)) if tn + fp else 0.0
            )

        # Save the complete test predictions and class scores.
        predictions = pd.DataFrame({
            "y_true": y_test,
            "y_pred": y_pred,
            "true_label": [CLASSES[i] for i in y_test],
            "predicted_label": [CLASSES[i] for i in y_pred],
            "score_N": scores[:, 0],
            "score_S": scores[:, 1],
            "score_V": scores[:, 2],
        })
        predictions.to_csv(
            model_folder / "test_predictions.csv", index=False
        )

        # Save confusion matrix as CSV as well.
        pd.DataFrame(
            cm,
            index=["True_N", "True_S", "True_V"],
            columns=["Pred_N", "Pred_S", "Pred_V"],
        ).to_csv(model_folder / "confusion_matrix.csv")

        # Save the model and preprocessing objects.
        model_path = model_folder / "selected_model.joblib"
        joblib.dump({
            "model": model,
            "imputer": imputer,
            "scaler": scaler,
            "selected_setting": setting,
            "feature_count": 329,
            "classes": CLASSES,
            "sampling_rate_hz": FS,
        }, model_path)

        model_size_mb = model_path.stat().st_size / (1024 ** 2)

        # Generate individual figures.
        save_model_figures(
            family, y_test, y_pred, scores, model_folder
        )

        metrics = {
            "model": family,
            "selected_setting": setting,
            "test_samples": int(len(y_test)),
            "accuracy": float(accuracy),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "macro_sensitivity": float(
                np.mean(list(sensitivities.values()))
            ),
            "macro_specificity": float(
                np.mean(list(specificities.values()))
            ),
            "N_sensitivity": sensitivities["N"],
            "S_sensitivity": sensitivities["S"],
            "V_sensitivity": sensitivities["V"],
            "N_specificity": specificities["N"],
            "S_specificity": specificities["S"],
            "V_specificity": specificities["V"],
            "train_seconds": float(train_seconds),
            "inference_seconds": float(inference_seconds),
            "inference_ms_per_beat": float(
                inference_seconds / len(y_test) * 1000
            ),
            "model_size_mb": float(model_size_mb),
            "validation_macro_f1": float(
                selected_row["validation_macro_f1"]
            ),
            "validation_S_sensitivity": float(
                selected_row["validation_S_recall"]
            ),
            "validation_selection_score": float(
                selected_row["selection_score"]
            ),
        }

        pd.DataFrame([metrics]).to_csv(
            model_folder / "test_metrics.csv", index=False
        )

        all_reports[family] = {
            "metrics": metrics,
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "class_sensitivities": sensitivities,
            "class_specificities": specificities,
        }

        summary_rows.append(metrics)

        print(report_text)
        print("Confusion matrix:")
        print(cm)
        print(f"Model size: {model_size_mb:.3f} MB")
        print(f"Training time: {train_seconds:.2f} s")
        print(f"Inference per beat: "
              f"{inference_seconds / len(y_test) * 1000:.4f} ms")

    # ======================================================
    # OVERALL COMPARISON FILES
    # ======================================================
    results = pd.DataFrame(summary_rows)
    results.to_csv(
        OUT / "classical_models_test_comparison.csv", index=False
    )

    with open(
        OUT / "classical_models_test_comparison.json", "w",
        encoding="utf-8",
    ) as f:
        json.dump(all_reports, f, indent=2)

    # ======================================================
    # OVERALL COMPARISON FIGURES
    # ======================================================
    model_names = results["model"].tolist()

    def comparison_bar(column, title, ylabel, filename, percent=False):
        values = results[column].to_numpy(dtype=float)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        bars = ax.bar(model_names, values)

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

    comparison_bar(
        "accuracy", "Test Accuracy Comparison",
        "Accuracy", "accuracy_comparison.png", True
    )
    comparison_bar(
        "macro_f1", "Macro-F1 Comparison",
        "Macro-F1", "macro_f1_comparison.png"
    )
    comparison_bar(
        "macro_sensitivity", "Macro Sensitivity Comparison",
        "Macro sensitivity", "sensitivity_comparison.png", True
    )
    comparison_bar(
        "macro_specificity", "Macro Specificity Comparison",
        "Macro specificity", "specificity_comparison.png", True
    )
    comparison_bar(
        "inference_ms_per_beat", "Inference Latency Comparison",
        "Milliseconds per beat", "inference_time_comparison.png"
    )
    comparison_bar(
        "model_size_mb", "Saved Model Size Comparison",
        "Model size (MB)", "model_size_comparison.png"
    )

    # Combined multiclass ROC: micro-average per model.
    y_binary = label_binarize(y_test, classes=[0, 1, 2])

    fig, ax = plt.subplots(figsize=(7, 5))

    for family, scores in combined_scores.items():
        fpr, tpr, _ = roc_curve(
            y_binary.ravel(), scores.ravel()
        )
        ax.plot(
            fpr, tpr,
            label=f"{family} (AUC={auc(fpr, tpr):.3f})",
        )

    ax.plot([0, 1], [0, 1], "--", label="Chance")
    ax.set_title("Combined Micro-Average ROC Comparison")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        OUT / "combined_roc_comparison.png", bbox_inches="tight"
    )
    plt.close(fig)

    print("\n" + "=" * 75)
    print("THREE-CLASS FINAL TEST EVALUATION COMPLETE")
    print("=" * 75)
    print(results.to_string(index=False))
    print(f"\nAll results saved in: {OUT.resolve()}")


if __name__ == "__main__":
    main()
