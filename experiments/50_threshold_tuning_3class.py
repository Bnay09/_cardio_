
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

DATA = Path("outputs/datasets")
MODELS = Path("outputs/tuned_3class_evaluation")
OUT = Path("outputs/threshold_tuning_3class")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V"]
LABEL_MAP = {"N": 0, "S": 1, "V": 2}


def load_split(filename):
    with np.load(DATA / filename, allow_pickle=False) as d:
        X = d["X"].astype(np.float32)
        labels = d["y"].astype(str)

    keep = np.isin(labels, CLASSES)
    X = X[keep]
    y = np.array([LABEL_MAP[v] for v in labels[keep]], dtype=np.int64)
    return X, y


def get_X(model_bundle, X):
    scaler = model_bundle.get("scaler")
    return scaler.transform(X).astype(np.float32) if scaler is not None else X


def predict_with_s_threshold(probabilities, threshold):
    # Start with the model's normal prediction, then allow S to
    # override it when its probability exceeds the selected threshold.
    pred = probabilities.argmax(axis=1)
    s_mask = probabilities[:, 1] >= threshold
    pred[s_mask] = 1
    return pred


def evaluate(y, pred):
    report = classification_report(
        y, pred, labels=[0, 1, 2],
        target_names=CLASSES, output_dict=True, zero_division=0,
    )
    macro_f1 = f1_score(y, pred, average="macro", zero_division=0)
    s_recall = report["S"]["recall"]
    # Prefer macro-F1, with a meaningful contribution from S recall.
    score = 0.7 * macro_f1 + 0.3 * s_recall
    return report, macro_f1, s_recall, score


def main():
    print("Loading validation data...")
    X_val, y_val = load_split("validation_raw.npz")

    model_names = ["RBF_SVM", "Random_Forest", "MLP"]
    bundles = {}
    candidates = []

    # Select thresholds on validation only.
    thresholds = np.arange(0.05, 0.951, 0.025)

    for name in model_names:
        path = MODELS / f"{name}_selected.joblib"
        bundle = joblib.load(path)
        bundles[name] = bundle

        model = bundle["model"]
        Xv = get_X(bundle, X_val)

        if not hasattr(model, "predict_proba"):
            print(f"Skipping {name}: no predict_proba available.")
            continue

        print(f"\nSearching S thresholds for {name}...")
        probs = model.predict_proba(Xv)

        # Default threshold is also a candidate.
        best = None

        for threshold in thresholds:
            pred = predict_with_s_threshold(probs, threshold)
            report, macro_f1, s_recall, score = evaluate(y_val, pred)

            row = {
                "model": name,
                "S_threshold": float(threshold),
                "validation_macro_f1": macro_f1,
                "validation_S_recall": s_recall,
                "validation_accuracy": accuracy_score(y_val, pred),
                "selection_score": score,
            }
            candidates.append(row)

            # Optimize validation score; tie-break by S recall.
            rank = (score, s_recall, macro_f1)
            if best is None or rank > best["rank"]:
                best = {"rank": rank, **row}

        print(
            f"Selected threshold={best['S_threshold']:.3f}; "
            f"validation Macro-F1={best['validation_macro_f1']:.4f}; "
            f"S recall={best['validation_S_recall']:.4f}"
        )

    pd.DataFrame(candidates).to_csv(
        OUT / "validation_thresholds.csv", index=False
    )

    # Freeze selected thresholds before loading the test set.
    best_thresholds = {}
    candidate_df = pd.DataFrame(candidates)
    for name in model_names:
        subset = candidate_df[candidate_df["model"] == name]
        if subset.empty:
            continue
        best_row = subset.sort_values(
            ["selection_score", "validation_S_recall", "validation_macro_f1"],
            ascending=False,
        ).iloc[0]
        best_thresholds[name] = float(best_row["S_threshold"])

    with open(OUT / "selected_thresholds.json", "w") as f:
        json.dump(best_thresholds, f, indent=2)

    print("\nLoading test data for final evaluation...")
    X_test, y_test = load_split("test_raw.npz")
    print("Test counts N/S/V:", np.bincount(y_test))

    final_rows = []

    for name, threshold in best_thresholds.items():
        bundle = bundles[name]
        model = bundle["model"]
        Xt = get_X(bundle, X_test)
        probabilities = model.predict_proba(Xt)
        pred = predict_with_s_threshold(probabilities, threshold)

        report, macro_f1, s_recall, score = evaluate(y_test, pred)
        cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])

        print(f"\n{'=' * 55}\nFINAL TEST: {name}")
        print(f"Selected S threshold: {threshold:.3f}")
        print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")
        print(classification_report(
            y_test, pred, labels=[0, 1, 2],
            target_names=CLASSES, zero_division=0,
        ))
        print("Confusion matrix (true rows, predicted columns):")
        print(cm)

        with open(OUT / f"{name}_test_report.json", "w") as f:
            json.dump(report, f, indent=2)

        pd.DataFrame(
            cm,
            index=[f"True_{c}" for c in CLASSES],
            columns=[f"Pred_{c}" for c in CLASSES],
        ).to_csv(OUT / f"{name}_test_confusion_matrix.csv")

        final_rows.append({
            "model": name,
            "S_threshold": threshold,
            "test_accuracy": accuracy_score(y_test, pred),
            "test_macro_f1": macro_f1,
            "test_N_recall": report["N"]["recall"],
            "test_S_recall": report["S"]["recall"],
            "test_V_recall": report["V"]["recall"],
        })

    results = pd.DataFrame(final_rows)
    results.to_csv(OUT / "final_comparison.csv", index=False)
    print("\nFINAL COMPARISON")
    print(results.to_string(index=False))
    print(f"\nSaved to: {OUT.resolve()}")


if __name__ == "__main__":
    main()
