from pathlib import Path
import ast
import numpy as np
import pandas as pd

path = Path("outputs/results/combined_validation_results.csv")
df = pd.read_csv(path)

if "dataset" not in df.columns:
    df["dataset"] = "full_data"
df["dataset"] = df["dataset"].fillna("full_data")

rows = []

for (dataset, task), group in df.groupby(["dataset", "task"]):
    recalls = [ast.literal_eval(x) for x in group["class_recall"]]
    recalls = np.asarray(recalls, dtype=float)

    row = {
        "dataset": dataset,
        "task": task,
        "n_seeds": len(group),
        "accuracy_mean": group["val_accuracy"].mean(),
        "accuracy_std": group["val_accuracy"].std(ddof=1),
        "macro_f1_mean": group["val_macro_f1"].mean(),
        "macro_f1_std": group["val_macro_f1"].std(ddof=1),
        "parameters": int(group["parameters"].iloc[0]),
        "training_seconds_mean": group["training_seconds"].mean(),
    }

    names = ["N_recall", "S_recall", "V_recall"] if task == "3class" else ["N_recall", "abnormal_recall"]
    for i, name in enumerate(names):
        row[name + "_mean"] = recalls[:, i].mean()
        row[name + "_std"] = recalls[:, i].std(ddof=1)

    rows.append(row)

summary = pd.DataFrame(rows)
out = Path("outputs/results/aggregate_validation_summary.csv")
summary.to_csv(out, index=False)

print(summary.round(4).to_string(index=False))
print(f"\nSaved: {out}")
