
from pathlib import Path
from time import perf_counter
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

DATA = Path("outputs/datasets")
OUT = Path("outputs/final_3class_evaluation")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V"]
LABEL_TO_INT = {"N": 0, "S": 1, "V": 2}
SEED = 42


def load_split(filename):
    with np.load(DATA / filename, allow_pickle=False) as d:
        X = d["X"].astype(np.float32)
        labels = d["y"].astype(str)

    keep = np.isin(labels, CLASSES)
    X = X[keep]
    y = np.array([LABEL_TO_INT[v] for v in labels[keep]], dtype=np.int64)

    return X, y


def main():
    print("Loading raw ECG splits...")
    X_train, y_train = load_split("train_raw.npz")
    X_val, y_val = load_split("validation_raw.npz")
    X_test, y_test = load_split("test_raw.npz")

    print(f"Train: {X_train.shape}, counts={np.bincount(y_train)}")
    print(f"Val:   {X_val.shape}, counts={np.bincount(y_val)}")
    print(f"Test:  {X_test.shape}, counts={np.bincount(y_test)}")

    # Fit scaling using training data only.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    models = {
        "RBF_SVM": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                cache_size=1000,
            ),
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        ),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(256, 128),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size=256,
                learning_rate_init=1e-3,
                max_iter=100,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10,
                random_state=SEED,
                verbose=True,
            ),
        ),
    }

    # Evaluate each model on validation first, then final test.
    # The held-out test set is not used for fitting or model selection.
    summary = []

    for name, model in models.items():
        print(f"\n{'=' * 60}\nTraining {name}")
        start = perf_counter()
        model.fit(X_train, y_train)
        train_seconds = perf_counter() - start

        val_pred = model.predict(X_val)
        val_macro_f1 = f1_score(
            y_val, val_pred, labels=[0, 1, 2],
            average="macro", zero_division=0
        )
        print(f"Validation macro-F1: {val_macro_f1:.4f}")

        start = perf_counter()
        test_pred = model.predict(X_test)
        inference_seconds = perf_counter() - start

        report = classification_report(
            y_test, test_pred,
            labels=[0, 1, 2],
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, test_pred, labels=[0, 1, 2])

        print(f"\n{name} — final test results")
        print(f"Accuracy:  {accuracy_score(y_test, test_pred):.4f}")
        print(f"Macro-F1:  {f1_score(y_test, test_pred, average='macro', zero_division=0):.4f}")
        print(classification_report(
            y_test, test_pred,
            labels=[0, 1, 2],
            target_names=CLASSES,
            zero_division=0,
        ))
        print("Confusion matrix (rows=true N/S/V, columns=predicted N/S/V):")
        print(cm)

        model_path = OUT / f"{name}.joblib"
        joblib.dump({"model": model, "scaler": scaler}, model_path)

        with open(OUT / f"{name}_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        pd.DataFrame(
            cm,
            index=[f"True_{c}" for c in CLASSES],
            columns=[f"Pred_{c}" for c in CLASSES],
        ).to_csv(OUT / f"{name}_confusion_matrix.csv")

        summary.append({
            "model": name,
            "validation_macro_f1": val_macro_f1,
            "test_accuracy": accuracy_score(y_test, test_pred),
            "test_macro_f1": f1_score(
                y_test, test_pred, average="macro", zero_division=0
            ),
            "test_N_recall": report["N"]["recall"],
            "test_S_recall": report["S"]["recall"],
            "test_V_recall": report["V"]["recall"],
            "train_seconds": train_seconds,
            "test_inference_seconds": inference_seconds,
            "test_ms_per_beat": inference_seconds / len(X_test) * 1000,
            "model_file": str(model_path),
        })

        print(f"Saved model and report under {OUT}")

    pd.DataFrame(summary).to_csv(OUT / "final_comparison.csv", index=False)
    print("\nFinal comparison:")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nAll outputs saved to: {OUT.resolve()}")


if __name__ == "__main__":
    main()
