from pathlib import Path
from time import perf_counter
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ----------------------------------------------------------
# Configuration
# ----------------------------------------------------------
DATA = Path("outputs/datasets")
OUT = Path("outputs/tuned_3class_evaluation")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V"]
LABEL_MAP = {"N": 0, "S": 1, "V": 2}
SEED = 42

# Training data only: downsample N and resample S/V.
RESAMPLING = {
    "moderate": {0: 8000, 1: 2500, 2: 3000},
    "strong":   {0: 8000, 1: 5000, 2: 5000},
}


# ----------------------------------------------------------
# Load data and retain only N/S/V
# ----------------------------------------------------------
def load_split(filename):
    with np.load(DATA / filename, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        labels = data["y"].astype(str)

    keep = np.isin(labels, CLASSES)
    X = X[keep]

    y = np.array(
        [LABEL_MAP[label] for label in labels[keep]],
        dtype=np.int64,
    )

    return X, y


# ----------------------------------------------------------
# Training-only random resampling
# ----------------------------------------------------------
def resample_training(X, y, targets, seed):
    rng = np.random.default_rng(seed)
    selected = []

    for cls in [0, 1, 2]:
        available = np.flatnonzero(y == cls)

        if len(available) == 0:
            raise ValueError(f"No training samples found for class {cls}.")

        target = targets[cls]

        chosen = rng.choice(
            available,
            size=target,
            replace=(target > len(available)),
        )
        selected.append(chosen)

    indices = np.concatenate(selected)
    rng.shuffle(indices)

    return X[indices], y[indices]


# ----------------------------------------------------------
# Validation score
# ----------------------------------------------------------
def evaluate_metrics(y_true, y_pred):
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    )

    s_recall = report["S"]["recall"]

    # Prioritize balanced performance while giving S detection
    # additional importance.
    selection_score = 0.7 * macro_f1 + 0.3 * s_recall

    return report, macro_f1, s_recall, selection_score


# ----------------------------------------------------------
# Main experiment
# ----------------------------------------------------------
def main():
    print("Loading training and validation datasets...")

    X_train, y_train = load_split("train_raw.npz")
    X_val, y_val = load_split("validation_raw.npz")

    print("Training counts N/S/V:", np.bincount(y_train, minlength=3))
    print("Validation counts N/S/V:", np.bincount(y_val, minlength=3))

    # Fit scaler on training data only.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)

    candidates = []
    selected_models = {}

    # ------------------------------------------------------
    # 1. One-vs-Rest RBF-SVM
    # ------------------------------------------------------
    print("\nTraining One-vs-Rest RBF-SVM...")
    print("This model may take considerable time on CPU.")

    svm = OneVsRestClassifier(
        SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            cache_size=1000,
        ),
        n_jobs=1,
    )

    start = perf_counter()
    svm.fit(X_train_scaled, y_train)
    svm_seconds = perf_counter() - start

    val_pred = svm.predict(X_val_scaled)

    _, macro_f1, s_recall, score = evaluate_metrics(
        y_val, val_pred
    )

    candidates.append({
        "model": "RBF_SVM_OvR",
        "setting": "balanced",
        "validation_macro_f1": macro_f1,
        "validation_S_recall": s_recall,
        "selection_score": score,
        "train_seconds": svm_seconds,
    })

    selected_models["RBF_SVM_OvR"] = {
        "model": svm,
        "scaler": scaler,
        "setting": "balanced",
        "selection_score": score,
    }

    print(
        f"Validation Macro-F1={macro_f1:.4f}; "
        f"S recall={s_recall:.4f}; "
        f"training time={svm_seconds:.1f}s"
    )

    # ------------------------------------------------------
    # 2. Random Forest
    # ------------------------------------------------------
    for setting, targets in RESAMPLING.items():
        print(f"\nTraining Random Forest ({setting})...")

        X_bal, y_bal = resample_training(
            X_train, y_train, targets, SEED
        )

        print("Resampled counts N/S/V:", np.bincount(y_bal, minlength=3))

        model = RandomForestClassifier(
            n_estimators=200,
            max_features="log2",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        )

        start = perf_counter()
        model.fit(X_bal, y_bal)
        train_seconds = perf_counter() - start

        val_pred = model.predict(X_val)

        _, macro_f1, s_recall, score = evaluate_metrics(
            y_val, val_pred
        )

        candidates.append({
            "model": "Random_Forest",
            "setting": setting,
            "validation_macro_f1": macro_f1,
            "validation_S_recall": s_recall,
            "selection_score": score,
            "train_seconds": train_seconds,
        })

        print(
            f"Validation Macro-F1={macro_f1:.4f}; "
            f"S recall={s_recall:.4f}; "
            f"training time={train_seconds:.1f}s"
        )

        old = selected_models.get("Random_Forest")

        if old is None or score > old["selection_score"]:
            selected_models["Random_Forest"] = {
                "model": model,
                "scaler": None,
                "setting": setting,
                "selection_score": score,
            }

    # ------------------------------------------------------
    # 3. MLP
    # ------------------------------------------------------
    for setting, targets in RESAMPLING.items():
        print(f"\nTraining MLP ({setting})...")

        X_bal, y_bal = resample_training(
            X_train, y_train, targets, SEED
        )

        X_bal_scaled = scaler.transform(X_bal).astype(np.float32)

        print("Resampled counts N/S/V:", np.bincount(y_bal, minlength=3))

        model = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=80,
            early_stopping=False,
            random_state=SEED,
            verbose=False,
        )

        start = perf_counter()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(X_bal_scaled, y_bal)

        train_seconds = perf_counter() - start

        val_pred = model.predict(X_val_scaled)

        _, macro_f1, s_recall, score = evaluate_metrics(
            y_val, val_pred
        )

        candidates.append({
            "model": "MLP",
            "setting": setting,
            "validation_macro_f1": macro_f1,
            "validation_S_recall": s_recall,
            "selection_score": score,
            "train_seconds": train_seconds,
        })

        print(
            f"Validation Macro-F1={macro_f1:.4f}; "
            f"S recall={s_recall:.4f}; "
            f"training time={train_seconds:.1f}s"
        )

        old = selected_models.get("MLP")

        if old is None or score > old["selection_score"]:
            selected_models["MLP"] = {
                "model": model,
                "scaler": scaler,
                "setting": setting,
                "selection_score": score,
            }

    # ------------------------------------------------------
    # Save validation comparison and selected models
    # ------------------------------------------------------
    candidate_df = pd.DataFrame(candidates)
    candidate_df.to_csv(
        OUT / "validation_candidates.csv",
        index=False,
    )

    print("\nVALIDATION COMPARISON")
    print(candidate_df.to_string(index=False))

    for name, item in selected_models.items():
        joblib.dump(item, OUT / f"{name}_selected.joblib")
        print(f"Saved selected {name}: {item['setting']}")

    # ------------------------------------------------------
    # Final test evaluation: only after model selection
    # ------------------------------------------------------
    print("\nLoading held-out test set for final evaluation...")

    X_test, y_test = load_split("test_raw.npz")
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    print("Test counts N/S/V:", np.bincount(y_test, minlength=3))

    final_rows = []

    for name, item in selected_models.items():
        model = item["model"]

        X_eval = (
            X_test
            if item["scaler"] is None
            else X_test_scaled
        )

        start = perf_counter()
        pred = model.predict(X_eval)
        inference_seconds = perf_counter() - start

        report = classification_report(
            y_test,
            pred,
            labels=[0, 1, 2],
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        )

        cm = confusion_matrix(
            y_test,
            pred,
            labels=[0, 1, 2],
        )

        accuracy = accuracy_score(y_test, pred)
        macro_f1 = f1_score(
            y_test,
            pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )

        print(f"\n{'=' * 55}")
        print(f"FINAL TEST: {name}")