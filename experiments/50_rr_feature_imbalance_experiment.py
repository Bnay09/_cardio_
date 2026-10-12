
from pathlib import Path
from time import perf_counter
import inspect
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

# ==========================================================
# Configuration
# ==========================================================
DATA = Path("outputs/datasets")
OUT = Path("outputs/rr_feature_imbalance_experiment")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V"]
LABEL_MAP = {"N": 0, "S": 1, "V": 2}
FS = 360.0
SEED = 42

# Random resampling is performed on TRAIN only.
# Moderate and strong configurations.
RESAMPLING = {
    "moderate": {0: 8000, 1: 2500, 2: 3000},
    "strong":   {0: 8000, 1: 5000, 2: 5000},
}

# Local RR reference: median of nearby RR intervals.
# This is retrospective analysis and may use future intervals.
LOCAL_WINDOW = 5


# ==========================================================
# Rhythm features, computed separately within each record
# ==========================================================
def make_rhythm_features(record_ids, sample_indices):
    """
    Returns five features for every beat:
      1. preceding RR interval
      2. succeeding RR interval
      3. local median RR interval
      4. preceding RR / local median RR
      5. succeeding RR / local median RR

    Never calculates an RR interval across record boundaries.
    """
    record_ids = record_ids.astype(str)
    sample_indices = sample_indices.astype(np.float64)

    n = len(record_ids)
    prev_rr = np.full(n, np.nan, dtype=np.float32)
    next_rr = np.full(n, np.nan, dtype=np.float32)
    local_rr = np.full(n, np.nan, dtype=np.float32)

    for record in np.unique(record_ids):
        original_idx = np.flatnonzero(record_ids == record)

        order = original_idx[
            np.argsort(sample_indices[original_idx])
        ]

        samples = sample_indices[order]
        intervals = np.diff(samples) / FS

        if len(intervals) == 0:
            continue

        # Beat i's preceding RR is interval i-1.
        prev_rr[order[1:]] = intervals

        # Beat i's succeeding RR is interval i.
        next_rr[order[:-1]] = intervals

        # Local median uses intervals near the beat,
        # but only intervals from this record.
        half_window = max(1, LOCAL_WINDOW // 2)

        for pos in range(len(order)):
            left = max(0, pos - half_window)
            right = min(len(intervals), pos + half_window + 1)

            nearby = intervals[left:right]
            nearby = nearby[
                np.isfinite(nearby) & (nearby > 0)
            ]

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

    rhythm = np.column_stack([
        prev_rr,
        next_rr,
        local_rr,
        prev_ratio,
        next_ratio,
    ]).astype(np.float32)

    return rhythm


# ==========================================================
# Load one split and construct waveform + rhythm features
# ==========================================================
def load_split(filename):
    with np.load(DATA / filename, allow_pickle=False) as data:
        required = {"X", "y", "record_id", "sample_index"}
        missing = required - set(data.files)

        if missing:
            raise ValueError(
                f"{filename} is missing required arrays: {missing}"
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

    # 324 waveform samples + 5 rhythm features = 329 features.
    X_all = np.concatenate([X, rhythm], axis=1)

    keep = np.isin(labels, CLASSES)
    X_all = X_all[keep]

    y = np.array(
        [LABEL_MAP[label] for label in labels[keep]],
        dtype=np.int64,
    )

    return X_all, y


# ==========================================================
# Training-only resampling
# ==========================================================
def resample_training(X, y, targets, seed=SEED):
    rng = np.random.default_rng(seed)
    chosen_indices = []

    for cls in [0, 1, 2]:
        available = np.flatnonzero(y == cls)

        if len(available) == 0:
            raise ValueError(f"No training samples for class {cls}")

        target = targets[cls]

        selected = rng.choice(
            available,
            size=target,
            replace=(target > len(available)),
        )

        chosen_indices.append(selected)

    indices = np.concatenate(chosen_indices)
    rng.shuffle(indices)

    return X[indices], y[indices]


# ==========================================================
# Validation metric and model-selection score
# ==========================================================
def evaluate_validation(y_true, y_pred):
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

    # Balanced overall performance plus S-class detection.
    score = 0.7 * macro_f1 + 0.3 * s_recall

    return macro_f1, s_recall, score


# ==========================================================
# Fit a candidate and evaluate on VALIDATION only
# ==========================================================
def fit_candidate(
    name,
    setting,
    model,
    X_fit,
    y_fit,
    X_val,
    y_val,
    sample_weight=None,
):
    print(f"\nTraining {name} | {setting} ...", flush=True)

    start = perf_counter()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)

        if sample_weight is None:
            model.fit(X_fit, y_fit)
        else:
            model.fit(
                X_fit,
                y_fit,
                sample_weight=sample_weight,
            )

    train_seconds = perf_counter() - start

    # This stage never uses test data.
    val_pred = model.predict(X_val)

    macro_f1, s_recall, score = evaluate_validation(
        y_val, val_pred
    )

    row = {
        "model": name,
        "setting": setting,
        "validation_macro_f1": macro_f1,
        "validation_S_recall": s_recall,
        "selection_score": score,
        "train_seconds": train_seconds,
    }

    print(
        f"Validation Macro-F1={macro_f1:.4f} | "
        f"S recall={s_recall:.4f} | "
        f"score={score:.4f} | "
        f"training={train_seconds:.1f}s",
        flush=True,
    )

    return row, model


# ==========================================================
# Main
# ==========================================================
def main():
    print("Loading training and validation data...", flush=True)

    X_train_raw, y_train = load_split("train_raw.npz")
    X_val_raw, y_val = load_split("validation_raw.npz")

    print("Train N/S/V:", np.bincount(y_train, minlength=3))
    print("Validation N/S/V:", np.bincount(y_val, minlength=3))
    print("Features per beat:", X_train_raw.shape[1])

    # Fit imputer and scaler on TRAIN only.
    imputer = SimpleImputer(strategy="median")

    X_train_imp = imputer.fit_transform(X_train_raw)
    X_val_imp = imputer.transform(X_val_raw)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_imp).astype(np.float32)
    X_val = scaler.transform(X_val_imp).astype(np.float32)

    candidates = []
    fitted_models = {}

    # ------------------------------------------------------
    # 1. Class-weighted RBF-SVM: all original training data
    # ------------------------------------------------------
    svm_weighted = OneVsRestClassifier(
        SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            cache_size=1000,
        ),
        n_jobs=1,
    )

    row, model = fit_candidate(
        "RBF_SVM_OvR",
        "class_weighted",
        svm_weighted,
        X_train,
        y_train,
        X_val,
        y_val,
    )

    candidates.append(row)
    fitted_models["RBF_SVM_OvR_class_weighted"] = model

    # ------------------------------------------------------
    # 2. SVM with moderate training-only resampling
    # ------------------------------------------------------
    X_mod, y_mod = resample_training(
        X_train, y_train, RESAMPLING["moderate"]
    )

    print(
        "Moderate resampled counts:",
        np.bincount(y_mod, minlength=3),
    )

    svm_resampled = OneVsRestClassifier(
        SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight=None,
            cache_size=1000,
        ),
        n_jobs=1,
    )

    row, model = fit_candidate(
        "RBF_SVM_OvR",
        "moderate_resampling",
        svm_resampled,
        X_mod,
        y_mod,
        X_val,
        y_val,
    )

    candidates.append(row)
    fitted_models["RBF_SVM_OvR_moderate_resampling"] = model

    # ------------------------------------------------------
    # 3. Class-weighted Random Forest
    # ------------------------------------------------------
    rf_weighted = RandomForestClassifier(
        n_estimators=200,
        max_features="log2",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    )

    row, model = fit_candidate(
        "Random_Forest",
        "class_weighted",
        rf_weighted,
        X_train,
        y_train,
        X_val,
        y_val,
    )

    candidates.append(row)
    fitted_models["Random_Forest_class_weighted"] = model

    # ------------------------------------------------------
    # 4. Random Forest with moderate and strong resampling
    # ------------------------------------------------------
    for setting in ["moderate", "strong"]:
        X_bal, y_bal = resample_training(
            X_train, y_train, RESAMPLING[setting]
        )

        print(
            f"{setting} RF resampled counts:",
            np.bincount(y_bal, minlength=3),
        )

        rf = RandomForestClassifier(
            n_estimators=200,
            max_features="log2",
            min_samples_leaf=2,
            class_weight=None,
            random_state=SEED,
            n_jobs=-1,
        )

        row, model = fit_candidate(
            "Random_Forest",
            f"{setting}_resampling",
            rf,
            X_bal,
            y_bal,
            X_val,
            y_val,
        )

        candidates.append(row)
        fitted_models[f"Random_Forest_{setting}_resampling"] = model

    # ------------------------------------------------------
    # 5. MLP: class-weighted training, if supported
    # ------------------------------------------------------
    mlp_supports_sample_weight = (
        "sample_weight" in inspect.signature(MLPClassifier.fit).parameters
    )

    if mlp_supports_sample_weight:
        mlp_weighted = MLPClassifier(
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

        weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train,
        )

        row, model = fit_candidate(
            "MLP",
            "class_weighted",
            mlp_weighted,
            X_train,
            y_train,
            X_val,
            y_val,
            sample_weight=weights,
        )

        candidates.append(row)
        fitted_models["MLP_class_weighted"] = model

    else:
        print(
            "\nSkipping class-weighted MLP: this scikit-learn version "
            "does not support sample_weight in MLPClassifier.fit."
        )

    # ------------------------------------------------------
    # 6. MLP with moderate and strong training resampling
    # ------------------------------------------------------
    for setting in ["moderate", "strong"]:
        X_bal, y_bal = resample_training(
            X_train, y_train, RESAMPLING[setting]
        )

        print(
            f"{setting} MLP resampled counts:",
            np.bincount(y_bal, minlength=3),
        )

        mlp = MLPClassifier(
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

        row, model = fit_candidate(
            "MLP",
            f"{setting}_resampling",
            mlp,
            X_bal,
            y_bal,
            X_val,
            y_val,
        )

        candidates.append(row)
        fitted_models[f"MLP_{setting}_resampling"] = model

    # ------------------------------------------------------
    # Select ONE configuration using validation results only
    # ------------------------------------------------------
    results = pd.DataFrame(candidates)
    results = results.sort_values(
        "selection_score", ascending=False
    ).reset_index(drop=True)

    results.to_csv(
        OUT / "validation_candidates.csv",
        index=False,
    )

    print("\nVALIDATION RANKING")
    print(results.to_string(index=False))

    best_row = results.iloc[0]
    best_key = f"{best_row['model']}_{best_row['setting']}"
    best_model = fitted_models[best_key]

    print("\nSELECTED CONFIGURATION")
    print("Model:", best_row["model"])
    print("Setting:", best_row["setting"])
    print("Validation Macro-F1:", round(
        float(best_row["validation_macro_f1"]), 4
    ))
    print("Validation S recall:", round(
        float(best_row["validation_S_recall"]), 4
    ))
    print("Selection score:", round(
        float(best_row["selection_score"]), 4
    ))

    # Save the selected model and training-fitted preprocessing.
    bundle = {
        "model": best_model,
        "imputer": imputer,
        "scaler": scaler,
        "selected_model": str(best_row["model"]),
        "selected_setting": str(best_row["setting"]),
        "feature_count": int(X_train.shape[1]),
        "feature_description": [
            "324 raw ECG samples",
            "preceding RR interval",
            "succeeding RR interval",
            "local median RR interval",
            "preceding RR / local median RR",
            "succeeding RR / local median RR",
        ],
        "sampling_rate_hz": FS,
    }

    joblib.dump(bundle, OUT / "selected_validation_model.joblib")

    with open(OUT / "selected_validation_configuration.json", "w") as f:
        json.dump(
            {
                "model": str(best_row["model"]),
                "setting": str(best_row["setting"]),
                "validation_macro_f1": float(
                    best_row["validation_macro_f1"]
                ),
                "validation_S_recall": float(
                    best_row["validation_S_recall"]
                ),
                "selection_score": float(best_row["selection_score"]),
                "test_evaluated_after_selection": True,
            },
            f,
            indent=2,
        )

    # ------------------------------------------------------
    # Load test data ONLY after model selection is finished.
    # Evaluate the single selected configuration once.
    # ------------------------------------------------------
    print("\nLoading held-out test set for final evaluation...", flush=True)

    X_test_raw, y_test = load_split("test_raw.npz")

    X_test_imp = imputer.transform(X_test_raw)
    X_test = scaler.transform(X_test_imp).astype(np.float32)

    print("Test N/S/V:", np.bincount(y_test, minlength=3))

    start = perf_counter()
    test_pred = best_model.predict(X_test)
    inference_seconds = perf_counter() - start

    test_report = classification_report(
        y_test,
        test_pred,
        labels=[0, 1, 2],
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_test,
        test_pred,
        labels=[0, 1, 2],
    )

    test_accuracy = accuracy_score(y_test, test_pred)
    test_macro_f1 = f1_score(
        y_test,
        test_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    )

    print("\n" + "=" * 60)
    print("FINAL HELD-OUT TEST RESULTS")
    print("Model:", best_row["model"])
    print("Setting:", best_row["setting"])
    print(f"Accuracy: {test_accuracy:.4f}")
    print(f"Macro-F1: {test_macro_f1:.4f}")
    print(f"N sensitivity: {test_report['N']['recall']:.4f}")
    print(f"S sensitivity: {test_report['S']['recall']:.4f}")
    print(f"V sensitivity: {test_report['V']['recall']:.4f}")
    print(f"Inference time: {inference_seconds:.2f} seconds")
    print(
        f"Average inference: "
        f"{inference_seconds / len(y_test) * 1000:.4f} ms/beat"
    )

    print("\nClass-wise report:")
    print(classification_report(
        y_test,
        test_pred,
        labels=[0, 1, 2],
        target_names=CLASSES,
        zero_division=0,
    ))

    print("Confusion matrix (true rows, predicted columns):")
    print(cm)

    with open(OUT / "selected_model_test_report.json", "w") as f:
        json.dump(test_report, f, indent=2)

    pd.DataFrame(
        cm,
        index=[f"True_{c}" for c in CLASSES],
        columns=[f"Pred_{c}" for c in CLASSES],
    ).to_csv(OUT / "selected_model_test_confusion_matrix.csv")

    final_summary = pd.DataFrame([{
        "model": str(best_row["model"]),
        "setting": str(best_row["setting"]),
        "validation_macro_f1": float(best_row["validation_macro_f1"]),
        "validation_S_recall": float(best_row["validation_S_recall"]),
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1,
        "test_N_recall": test_report["N"]["recall"],
        "test_S_recall": test_report["S"]["recall"],
        "test_V_recall": test_report["V"]["recall"],
        "test_inference_seconds": inference_seconds,
        "test_ms_per_beat": inference_seconds / len(y_test) * 1000,
    }])

    final_summary.to_csv(
        OUT / "selected_model_final_test.csv",
        index=False,
    )

    print(f"\nExperiment complete. Results: {OUT.resolve()}")
    print("Validation ranking: validation_candidates.csv")
    print("Final test result: selected_model_final_test.csv")


if __name__ == "__main__":
    main()
