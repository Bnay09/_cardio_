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
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

DATA = Path("outputs/datasets/resnet18_mlii_v1")
OUT = Path("outputs/classical_twolead_controlled_v1")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
CLASS_NAMES = ["N", "S", "V"]


def load_split(split):
    filename = "test_raw.npz" if split == "test" else f"{split}_raw.npz"

    with np.load(DATA / filename, allow_pickle=False) as d:
        X = d["X"].astype(np.float32)
        y3 = d["y"].astype(np.int64)
        records = d["record_id"].astype(str)
        samples = d["sample_index"].astype(np.int64)

    if X.ndim != 3 or X.shape[1:] != (2, 324):
        raise ValueError(f"Unexpected ECG shape in {filename}: {X.shape}")

    if len(X) != len(y3) or len(records) != len(y3):
        raise ValueError(f"Array length mismatch in {filename}")

    # Flatten both leads: 2 x 324 = 648 features.
    X = X.reshape(len(X), 648)

    return X, y3, records, samples


def build_model(family, weighted):
    if family == "RBF_SVM":
        return SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced" if weighted else None,
            cache_size=1000,
        )

    if family == "Random_Forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample" if weighted else None,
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
        )

    raise ValueError(f"Unknown model: {family}")


def fit_model(model, family, X, y, weighted):
    sample_weight = None

    if weighted and family == "MLP":
        sample_weight = compute_sample_weight("balanced", y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if sample_weight is None:
            model.fit(X, y)
        else:
            model.fit(X, y, sample_weight=sample_weight)

    return model


def evaluate_task(task_name, train_data, val_data, test_data, classes):
    X_train_raw, y3_train, _, _ = train_data
    X_val_raw, y3_val, _, _ = val_data
    X_test_raw, y3_test, test_records, test_samples = test_data

    if task_name == "binary":
        convert = lambda y: (y != 0).astype(np.int64)
        labels = [0, 1]
        names = ["N", "Abnormal_SV"]
    else:
        convert = lambda y: y
        labels = [0, 1, 2]
        names = CLASS_NAMES

    y_train = convert(y3_train)
    y_val = convert(y3_val)
    y_test = convert(y3_test)

    # Fit all preprocessing using training data only.
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train_raw)
    X_val = imputer.transform(X_val_raw)
    X_test = imputer.transform(X_test_raw)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    results = []

    for family in ["RBF_SVM", "Random_Forest", "MLP"]:
        for weighted in [False, True]:
            setting = "class_weighted" if weighted else "ordinary"

            print(
                f"\n[{task_name}] {family} | {setting}",
                flush=True,
            )

            model = build_model(family, weighted)

            start = perf_counter()
            fit_model(model, family, X_train, y_train, weighted)
            train_seconds = perf_counter() - start

            start = perf_counter()
            val_pred = model.predict(X_val)
            val_seconds = perf_counter() - start

            val_macro_f1 = f1_score(
                y_val, val_pred, labels=labels,
                average="macro", zero_division=0
            )

            print(
                f"Validation Macro-F1={val_macro_f1:.4f}; "
                f"train={train_seconds:.1f}s; "
                f"validation inference={val_seconds:.1f}s",
                flush=True,
            )

            results.append({
                "task": task_name,
                "model": family,
                "setting": setting,
                "validation_macro_f1": float(val_macro_f1),
                "train_seconds": float(train_seconds),
                "validation_seconds": float(val_seconds),
                "model_object": model,
            })

    # Choose one configuration per model family using validation Macro-F1.
    selected = {}
    for family in ["RBF_SVM", "Random_Forest", "MLP"]:
        candidates = [r for r in results if r["model"] == family]
        selected[family] = max(
            candidates, key=lambda r: r["validation_macro_f1"]
        )

    summary = []

    for family, choice in selected.items():
        model = choice["model_object"]
        setting = choice["setting"]

        print(
            f"\nFINAL TEST [{task_name}] {family} | {setting}",
            flush=True,
        )

        start = perf_counter()
        y_pred = model.predict(X_test)
        inference_seconds = perf_counter() - start

        report = classification_report(
            y_test,
            y_pred,
            labels=labels,
            target_names=names,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, y_pred, labels=labels)

        row = {
            "task": task_name,
            "model": family,
            "selected_setting": setting,
            "validation_macro_f1": choice["validation_macro_f1"],
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_macro_f1": f1_score(
                y_test, y_pred, labels=labels,
                average="macro", zero_division=0
            ),
            "test_weighted_f1": f1_score(
                y_test, y_pred, labels=labels,
                average="weighted", zero_division=0
            ),
            "train_seconds": choice["train_seconds"],
            "test_inference_seconds": inference_seconds,
            "test_inference_ms_per_beat":
                inference_seconds / len(y_test) * 1000,
            "test_samples": len(y_test),
        }

        for name in names:
            row[f"{name}_precision"] = report[name]["precision"]
            row[f"{name}_recall"] = report[name]["recall"]
            row[f"{name}_f1"] = report[name]["f1-score"]

        summary.append(row)

        print(f"Accuracy: {row['test_accuracy']:.4f}")
        print(f"Macro-F1: {row['test_macro_f1']:.4f}")
        print(f"Weighted-F1: {row['test_weighted_f1']:.4f}")
        print(f"Test inference: {inference_seconds:.2f}s")
        print(pd.DataFrame(
            cm, index=[f"True_{n}" for n in names],
            columns=[f"Pred_{n}" for n in names]
        ))

        pd.DataFrame(
            cm,
            index=[f"True_{n}" for n in names],
            columns=[f"Pred_{n}" for n in names],
        ).to_csv(OUT / f"{task_name}_{family}_confusion_matrix.csv")

        pd.DataFrame({
            "record_id": test_records,
            "sample_index": test_samples,
            "true_label": y_test,
            "predicted_label": y_pred,
        }).to_csv(OUT / f"{task_name}_{family}_predictions.csv", index=False)

        joblib.dump({
            "model": model,
            "imputer": imputer,
            "scaler": scaler,
            "selected_setting": setting,
            "feature_count": 648,
            "input_shape": [2, 324],
            "leads": ["MLII", "V1"],
            "task": task_name,
            "classes": names,
            "sampling_rate_hz": 360,
        }, OUT / f"{task_name}_{family}.joblib")

        with open(OUT / f"{task_name}_{family}_report.json", "w") as f:
            json.dump(report, f, indent=2)

    return summary


def main():
    print("Loading verified shared datasets...", flush=True)
    train = load_split("train")
    val = load_split("validation")
    test = load_split("test")

    for name, data in [
        ("TRAIN", train), ("VALIDATION", val), ("TEST", test)
    ]:
        _, y, records, _ = data
        print(
            f"{name}: beats={len(y)}, records={len(np.unique(records))}, "
            f"N/S/V={np.bincount(y, minlength=3).tolist()}",
            flush=True,
        )

    train_records = set(train[2])
    val_records = set(val[2])
    test_records = set(test[2])

    if (train_records & val_records or
        train_records & test_records or
        val_records & test_records):
        raise ValueError("Record overlap detected between splits.")

    results = []
    results.extend(evaluate_task("binary", train, val, test, [0, 1]))
    results.extend(evaluate_task("three_class", train, val, test, [0, 1, 2]))

    summary = pd.DataFrame(results)
    summary.to_csv(OUT / "test_metrics.csv", index=False)

    print("\nALL EXPERIMENTS COMPLETED")
    print(summary[[
        "task", "model", "selected_setting",
        "validation_macro_f1", "test_accuracy", "test_macro_f1"
    ]].to_string(index=False))
    print(f"\nSaved results to: {OUT.resolve()}")


if __name__ == "__main__":
    main()
