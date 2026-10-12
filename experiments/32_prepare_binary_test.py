
from pathlib import Path
import numpy as np

root = Path("outputs/datasets")

# Load the already-created, record-wise held-out test split.
with np.load(root / "test_raw.npz", allow_pickle=True) as data:
    test = {key: data[key] for key in data.files}

labels = test["y"]

# Apply exactly the same N versus S+V mapping as the other splits.
keep = np.isin(labels, ["N", "S", "V"])
indices = np.flatnonzero(keep)

if len(indices) == 0:
    raise ValueError(
        "No N/S/V labels found. Inspect test_raw.npz labels before proceeding."
    )

test_out = {key: value[indices] for key, value in test.items()}

selected_labels = labels[indices]
test_out["y"] = (selected_labels != "N").astype(np.int64)

output_path = root / "test_binary.npz"
np.savez_compressed(output_path, **test_out)

# Report dataset composition and record metadata.
y = test_out["y"]
print("\nSaved:", output_path)
print("ECG shape:", test_out["X"].shape)
print("Labels shape:", y.shape)
print("Normal beats:", int((y == 0).sum()))
print("Abnormal beats (S+V):", int((y == 1).sum()))
print("Total retained beats:", len(y))

if "record_id" in test_out:
    records = sorted(set(str(r) for r in test_out["record_id"]))
    print("Test records:", records)

print("\nLabel mapping: N=0, S/V=1")
print("No model was trained or evaluated.")
