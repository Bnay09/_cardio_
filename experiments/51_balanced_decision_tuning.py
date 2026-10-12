
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

DATA = Path("outputs/datasets")
MODEL_DIR = Path("outputs/tuned_3class_evaluation")
OUT = Path("outputs/balanced_decision_tuning")
OUT.mkdir(parents=True, exist_ok=True)

NAMES = ["N", "S", "V"]
LABELS = [0, 1, 2]
MIN_N_RECALL = 0.80


def load_data(filename):
    with np.load(DATA / filename, allow_pickle=False) as d:
        X = d["X"].astype(np.float32)
        labels = d["y"].astype(str)

    keep = np.isin(labels, NAMES)
    X = X[keep]
    y = np.array([NAMES.index(v) for v in labels[keep]])
    return X, y


def prepare_X(bundle, X):
    scaler = bundle.get("scaler")
    return scaler.transform(X) if scaler is not None else X


def metrics(y, pred):
    macro = f1_score(y, pred, average="macro", zero_division=0)
    recalls = recall_score(
        y, pred, labels=LABELS, average=None, zero_division=0
    )
    # S detection matters, but Macro-F1 remains the main component.
    score = 0.7 * macro + 0.3 * recalls[1]

    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": macro,
        "N_recall": recalls[0],
        "S_recall": recalls[1],
        "V_recall": recalls[2],
        "selection_score": score,
    }


def main():
    X_val, y_val = load_data("validation_raw.npz")
    bundles = {}
    selected = {}
    all_rows = []

    # Tune using validation data only.
    for name in ["RBF_SVM", "Random_Forest", "MLP"]:
        bundle = joblib.load(MODEL_DIR / f"{name}_selected.joblib")
        bundles[name] = bundle
        model = bundle["model"]
        Xv = prepare_X(bundle, X_val)

        candidates = []

        if name == "RBF_SVM":
            # SVC has no predict_proba; adjust its decision scores.
            scores = model.decision_function(Xv)
            gaps = np.max(scores[:, [0, 2]], axis=1) - scores[:, 1]

            # Candidate offsets derived exclusively from validation scores.
            offsets = np.unique(np.quantile(gaps, np.linspace(0, 1, 101)))
            offsets = np.unique(np.append(offsets, 0.0))

            for offset in offsets:
                adjusted = scores.copy()
                adjusted[:, 1] += offset
                pred = adjusted.argmax(axis=1)
                row = {
                    "model": name,
                    "adjustment": float(offset),
                    **metrics(y_val, pred),
                }
                candidates.append((row, pred))

        else:
            probs = model.predict_proba(Xv)

            # Give S a relative score boost, not an absolute probability cutoff.
            boosts = [1, 1.25, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]

            for boost in boosts:
                adjusted = probs.copy()
                adjusted[:, 1] *= boost
                pred = adjusted.argmax(axis=1)
                row = {
                    "model": name,
                    "adjustment": float(boost),
                    **metrics(y_val, pred),
                }
                candidates.append((row, pred))

        for row, _ in candidates:
            all_rows.append(row)

        eligible = [
            row for row, _ in candidates
            if row["N_recall"] >= MIN_N_RECALL
        ]

        if eligible:
            best = max(
                eligible,
                key=lambda r: (
                    r["selection_score"],
                    r["macro_f1"],
                    r["S_recall"],
                ),
            )
            constraint_met = True
        else:
            # Do not hide failure if no candidate preserves N sensitivity.
            best = max(
                [row for row, _ in candidates],
                key=lambda r: (
                    r["selection_score"],
                    r["macro_f1"],
                    r["N_recall"],
                ),
            )
            constraint_met = False

        selected[name] = {
            "adjustment": best["adjustment"],
            "constraint_met": constraint_met,
            "validation_metrics": best,
        }

        print(f"\n{name} — VALIDATION")
        print("Adjustment:", best["adjustment"])
        print("N recall >= 0.80 constraint met:", constraint_met)
        for key, value in best.items():
            if key not in ("model", "adjustment"):
                print(f"{key}: {value:.4f}")

    pd.DataFrame(all_rows).to_csv(
        OUT / "validation_candidates.csv", index=False
    )
    with open(OUT / "selected_adjustments.json", "w") as f:
        json.dump(selected, f, indent=2)

    # Thresholds/settings are now frozen. Load test data only now.
    X_test, y_test = load_data("test_raw.npz")
    final_rows = []

    print("\nTest counts N/S/V:", np.bincount(y_test))

    for name, choice in selected.items():
        bundle = bundles[name]
        model = bundle["model"]
        Xt = prepare_X(bundle, X_test)
        adjustment = choice["adjustment"]

        if name == "RBF_SVM":
            scores = model.decision_function(Xt)
            scores[:, 1] += adjustment
            pred = scores.argmax(axis=1)
        else:
            probs = model.predict_proba(Xt)
            probs[:, 1] *= adjustment
            pred = probs.argmax(axis=1)

        result = metrics(y_test, pred)
        cm = confusion_matrix(y_test, pred, labels=LABELS)

        print(f"\n{'=' * 48}\nFINAL TEST: {name}")
        print("Adjustment:", adjustment)
        for key, value in result.items():
            print(f"{key}: {value:.4f}")

        print(classification_report(
            y_test, pred, labels=LABELS,
            target_names=NAMES, zero_division=0,
        ))
        print("Confusion matrix (true rows, predicted columns):")
        print(cm)

        final_rows.append({
            "model": name,
            "adjustment": adjustment,
            **{f"test_{k}": v for k, v in result.items()},
        })

        pd.DataFrame(
            cm,
            index=[f"True_{c}" for c in NAMES],
            columns=[f"Pred_{c}" for c in NAMES],
        ).to_csv(OUT / f"{name}_confusion_matrix.csv")

    results = pd.DataFrame(final_rows)
    results.to_csv(OUT / "final_test_comparison.csv", index=False)

    print("\nFINAL TEST COMPARISON")
    print(results.to_string(index=False))
    print("\nSaved to:", OUT.resolve())


if __name__ == "__main__":
    main()
