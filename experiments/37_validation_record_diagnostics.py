
import numpy as np
import pandas as pd

pred = pd.read_csv(
    "outputs/traditional_ml_tuning_v1/validation_predictions.csv"
)

with np.load(
    "outputs/datasets/traditional_validation_features_raw.npz",
    allow_pickle=True
) as d:
    meta = pd.DataFrame({
        "record_id": d["record_id"].astype(str),
        "true_label": d["y"],
        "lead_names": d["lead_names"],
        "rr_seconds": d["rr_seconds"],
    })

# Preserve original validation row order; do not merge on record IDs.
if len(pred) != len(meta):
    raise ValueError(
        f"Row count mismatch: predictions={len(pred)}, metadata={len(meta)}"
    )

df = pred.copy()
df["record_id"] = meta["record_id"].to_numpy()
df["lead_names"] = meta["lead_names"].to_numpy()
df["rr_seconds"] = meta["rr_seconds"].to_numpy()

if not np.array_equal(df["true_label"].to_numpy(), meta["true_label"].to_numpy()):
    raise ValueError("Prediction labels and validation labels are out of order.")

print("\nLEAD COMBINATIONS BY RECORD")
print(pd.crosstab(df["record_id"], df["lead_names"]).to_string())

print("\nCLASS DISTRIBUTION BY RECORD")
print(pd.crosstab(df["record_id"], df["true_label"]).to_string())

print("\nPREDICTION SCORES BY RECORD AND TRUE CLASS")
print(df.groupby(["record_id", "true_label"])["score"].agg(
    ["count", "mean", "median", "min", "max"]
).round(4).to_string())

print("\nRR INTERVALS BY RECORD")
print(df.groupby("record_id")["rr_seconds"].agg(
    ["mean", "median", "std"]
).round(4).to_string())
