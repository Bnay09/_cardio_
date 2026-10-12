from pathlib import Path
from time import perf_counter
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
    classification_report,
    confusion_matrix,
)

# ==========================================================
# CONFIGURATION
# ==========================================================
DATA = Path("outputs/datasets")
VALIDATION_FILE = Path(
    "outputs/rr_feature_imbalance_experiment/validation_candidates.csv"
)
OUT = Path("outputs/final_classical_rr_test")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V"]
LABEL_MAP = {"N": 0, "S": 1, "V": 2}

FS = 360.0
SEED = 42
LOCAL_WINDOW = 5

RESAMPLING = {
    "moderate": {0: 8000, 1: 2500, 2: 3000},
    "strong": {0: 8000, 1: 5000, 2: 5000},
}


# ==========================================================
# RR FEATURES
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

        samples = sample_indices[order]
        intervals = np.diff(samples) / FS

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

            if len(nearby) > 0:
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

    return np.column_stack(
        [prev_rr, next_rr, local_rr, prev_ratio, next_ratio]
    ).astype(np.float32)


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
    X_all = np.concatenate([X, rhythm], axis=1)

    keep = np.isin(labels, CLASSES)
    X_all = X_all[keep]

    y = np.array(
        [LABEL_MAP[label] for label in labels[keep]],
        dtype=np.int64,
    )

    return X_all, y


# ==========================================================
# RESAMPLE TRAINING DATA ONLY
# ==========================================================
def resample_training(X, y, targets):
    rng = np.random.default_rng(SEED)
    chosen = []

    for cls in [0, 1, 2]:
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
# BUILD MODEL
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
# MAIN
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

    family_names = {
        "RBF_SVM": "RBF_SVM_OvR",
        "Random_Forest": "Random_Forest",
        "MLP": "MLP",
    }

    selected = {}

    for family, ranking_name in family_names.items():
        candidates = ranking[ranking["model"] == ranking_name]

        if candidates.empty:
            raise ValueError(
                f"No validation candidates found for {ranking_name}"
            )

        selected[family] = candidates.sort_values(
            "selection_score", ascending=False
        ).iloc[0]

    print("\nSELECTED CONFIGURATIONS — VALIDATION ONLY")
    for family, row in selected.items():
        print(
            f"{family}: {row['setting']} | "
            f"Macro-F1={row['validation_macro_f1']:.4f} | "
            f"S sensitivity={row['validation_S_recall']:.4f} | "
            f"score={row['selection_score']:.4f}"
        )

    print("\nLoading training data...", flush=True)
    X_train_raw, y_train = load_split("train_raw.npz")

    print("Loading held-out test data...", flush=True)
    X_test_raw, y_test = load_split("test_raw.npz")

    print("\nTraining counts:", dict(zip(
        CLASSES, np.bincount(y_train, minlength=3)
    )))
    print("Test counts:", dict(zip(
        CLASSES, np.bincount(y_test, minlength=3)
    )))

    if X_train_raw.shape[1] != 329 or X_test_raw.shape[1] != 329:
        raise ValueError(
            "Expected 329 features (324 ECG + 5 RR features)."
        )

    # Fit preprocessing using training data only.
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train_raw)
    X_test_imp = imputer.transform(X_test_raw)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_imp).astype(np.float32)
    X_test = scaler.transform(X_test_imp).astype(np.float32)

    results = []
    reports = {}

    for family, selected_row in selected.items():
        setting = str(selected_row["setting"])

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
                X_train,
                y_train,
                RESAMPLING[level],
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
                    X_fit,
                    y_fit,
                    sample_weight=sample_weight,
                )

        train_seconds = perf_counter() - start

        start = perf_counter()
        y_pred = model.predict(X_test)
        inference_seconds = perf_counter() - start

        accuracy = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(
            y_test, y_pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )
        weighted_f1 = f1_score(
            y_test, y_pred,
            labels=[0, 1, 2],
            average="weighted",
            zero_division=0,
        )

        report = classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2],
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        )

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

        print(f"Test samples: {len(y_test)}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")
        print(f"Weighted-F1: {weighted_f1:.4f}")
        print(f"N sensitivity: {report['N']['recall']:.4f}")
        print(f"S sensitivity: {report['S']['recall']:.4f}")
        print(f"V sensitivity: {report['V']['recall']:.4f}")
        print(f"Training time: {train_seconds:.2f} seconds")
        print(f"Inference time: {inference_seconds:.2f} seconds")
        print(
            "Inference per beat: "
            f"{inference_seconds / len(y_test) * 1000:.4f} ms"
        )

        print("\nClassification report:")
        print(classification_report(
            y_test,
            y_pred,
            labels=[0, 1, 2],
            target_names=CLASSES,
            zero_division=0,
        ))

        print("Confusion matrix (true rows, predicted columns):")
        print(cm)

        pd.DataFrame(
            cm,
            index=["True_N", "True_S", "True_V"],
            columns=["Pred_N", "Pred_S", "Pred_V"],
        ).to_csv(OUT / f"{family}_confusion_matrix.csv")

        joblib.dump(
            {
                "model": model,
                "imputer": imputer,
                "scaler": scaler,
                "selected_setting": setting,
                "feature_count": 329,
                "classes": CLASSES,
                "sampling_rate_hz": FS,
            },
            OUT / f"{family}_selected_model.joblib",
        )

        reports[family] = {
            "setting": setting,
            "validation_macro_f1": float(
                selected_row["validation_macro_f1"]
            ),
            "validation_S_recall": float(
                selected_row["validation_S_recall"]
            ),
            "validation_selection_score": float(
                selected_row["selection_score"]
            ),
            "test_accuracy": float(accuracy),
            "test_macro_f1": float(macro_f1),
            "test_weighted_f1": float(weighted_f1),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "train_seconds": float(train_seconds),
            "inference_seconds": float(inference_seconds),
            "inference_ms_per_beat": float(
                inference_seconds / len(y_test) * 1000
            ),
        }

        results.append({
            "model": family,
            "selected_setting": setting,
            "validation_macro_f1": float(
                selected_row["validation_macro_f1"]
            ),
            "validation_S_sensitivity": float(
                selected_row["validation_S_recall"]
            ),
            "test_samples": len(y_test),
            "test_accuracy": accuracy,
            "test_macro_f1": macro_f1,
            "test_weighted_f1": weighted_f1,
            "N_sensitivity": report["N"]["recall"],
            "S_sensitivity": report["S"]["recall"],
            "V_sensitivity": report["V"]["recall"],
            "train_seconds": train_seconds,
            "inference_seconds": inference_seconds,
            "inference_ms_per_beat": (
                inference_seconds / len(y_test) * 1000
            ),
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        OUT / "final_classical_test_comparison.csv",
        index=False,
    )

    with open(OUT / "final_classical_test_reports.json", "w") as f:
        json.dump(reports, f, indent=2)

    print("\n" + "=" * 85)
    print("FINAL CLASSICAL RR-FEATURE HELD-OUT TEST COMPARISON")
    print("=" * 85)
    print(results_df.to_string(index=False))
    print(f"\nResults saved to: {OUT.resolve()}")


if __name__ == "__main__":
    main()