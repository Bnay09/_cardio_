from pathlib import Path
import ast
import numpy as np
import pandas as pd

root = Path("outputs/results")
records = []

def add_file(filename, strategy_fn, metric_map):
    path = root / filename
    if not path.exists():
        print("MISSING:", filename)
        return

    df = pd.read_csv(path)
    for _, r in df.iterrows():
        item = {
            "source_file": filename,
            "strategy": strategy_fn(r),
            "seed": r.get("seed", np.nan),
            "accuracy": np.nan,
            "macro_f1": np.nan,
            "N_sensitivity": np.nan,
            "S_sensitivity": np.nan,
            "V_sensitivity": np.nan,
            "abnormal_sensitivity": np.nan,
            "parameters": r.get("parameters", np.nan),
            "training_seconds": r.get("training_seconds", np.nan),
            "n_train": r.get("train_samples", np.nan),
        }

        for target, source in metric_map.items():
            if source in r.index and pd.notna(r[source]):
                item[target] = r[source]

        # Read sensitivity values from stored recall arrays if available.
        recall = r.get("class_recall", None)
        if isinstance(recall, str):
            try:
                vals = ast.literal_eval(recall)
                names = (
                    ["N_sensitivity", "S_sensitivity", "V_sensitivity"]
                    if len(vals) == 3
                    else ["N_sensitivity", "abnormal_sensitivity"]
                )
                for name, value in zip(names, vals):
                    item[name] = float(value)
            except (ValueError, SyntaxError):
                pass

        # Compute per-class metrics from the confusion matrix when parseable.
        cm_text = r.get("confusion_matrix", None)
        if isinstance(cm_text, str):
            try:
                cm = np.asarray(ast.literal_eval(cm_text), dtype=float)
                if cm.ndim == 2 and cm.shape[0] == cm.shape[1]:
                    tp = np.diag(cm)
                    recall_vals = tp / np.maximum(cm.sum(axis=1), 1)
                    precision_vals = tp / np.maximum(cm.sum(axis=0), 1)
                    f1_vals = (
                        2 * precision_vals * recall_vals
                        / np.maximum(precision_vals + recall_vals, 1e-12)
                    )
                    item["accuracy"] = tp.sum() / max(cm.sum(), 1)
                    item["micro_f1"] = item["accuracy"]
                    item["class_precision"] = str(np.round(precision_vals, 5).tolist())
                    item["class_f1"] = str(np.round(f1_vals, 5).tolist())
            except (ValueError, SyntaxError):
                pass

        # Standard metric columns take precedence when present.
        if "best_val_accuracy" in r.index and pd.notna(r["best_val_accuracy"]):
            item["accuracy"] = r["best_val_accuracy"]
        elif "val_accuracy" in r.index and pd.notna(r["val_accuracy"]):
            item["accuracy"] = r["val_accuracy"]

        if "best_val_macro_f1" in r.index and pd.notna(r["best_val_macro_f1"]):
            item["macro_f1"] = r["best_val_macro_f1"]
        elif "val_macro_f1" in r.index and pd.notna(r["val_macro_f1"]):
            item["macro_f1"] = r["val_macro_f1"]

        item["micro_f1"] = item["accuracy"]
        records.append(item)

# Three-class strategy comparison.
add_file(
    "imbalance_strategy_comparison.csv",
    lambda r: str(r.get("strategy", "unknown")),
    {
        "accuracy": "best_val_accuracy",
        "macro_f1": "best_val_macro_f1",
        "N_sensitivity": "N_sensitivity",
        "S_sensitivity": "S_sensitivity",
        "V_sensitivity": "V_sensitivity",
    },
)

add_file(
    "cnn_k_sampling_results.csv",
    lambda r: f"global_K={int(r['k'])}",
    {
        "accuracy": "best_val_accuracy",
        "macro_f1": "best_val_macro_f1",
        "N_sensitivity": "best_N_sensitivity",
        "S_sensitivity": "best_S_sensitivity",
        "V_sensitivity": "best_V_sensitivity",
    },
)

add_file(
    "cnn_s_weight_sweep_results.csv",
    lambda r: f"S_weight={r['S_weight_multiplier']}x",
    {
        "accuracy": "best_val_accuracy",
        "macro_f1": "best_val_macro_f1",
        "N_sensitivity": "N_sensitivity",
        "S_sensitivity": "S_sensitivity",
        "V_sensitivity": "V_sensitivity",
    },
)

add_file(
    "cnn_rr_feature_comparison.csv",
    lambda r: str(r["condition"]),
    {
        "accuracy": "best_val_accuracy",
        "macro_f1": "best_val_macro_f1",
        "N_sensitivity": "N_sensitivity",
        "S_sensitivity": "S_sensitivity",
        "V_sensitivity": "V_sensitivity",
    },
)

for filename in [
    "main_cnn_3class_validation.csv",
    "main_cnn_k10000_3class_validation.csv",
]:
    add_file(
        filename,
        lambda r, f=filename: (
            "full_data" if "k10000" not in f else "global_K=10000"
        ),
        {"accuracy": "val_accuracy", "macro_f1": "val_macro_f1"},
    )

if not records:
    raise SystemExit("No records loaded.")

out = pd.DataFrame(records)
out_path = root / "master_3class_seed_results.csv"
out.to_csv(out_path, index=False)

# Aggregate per strategy, retaining source file to avoid merging
# experiments that used different training protocols.
summary = (
    out.groupby(["source_file", "strategy"], dropna=False)
    .agg(
        seeds=("seed", "nunique"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        N_sensitivity_mean=("N_sensitivity", "mean"),
        S_sensitivity_mean=("S_sensitivity", "mean"),
        V_sensitivity_mean=("V_sensitivity", "mean"),
        training_seconds_mean=("training_seconds", "mean"),
        parameters=("parameters", "first"),
    )
    .reset_index()
)

summary_path = root / "master_3class_strategy_summary.csv"
summary.to_csv(summary_path, index=False)

print("\nMASTER SUMMARY")
print(summary.round(4).to_string(index=False))
print("\nSaved:", out_path)
print("Saved:", summary_path)
