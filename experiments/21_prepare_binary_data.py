from pathlib import Path
import numpy as np

root = Path("outputs/datasets")
rng = np.random.default_rng(42)

def load_data(filename):
    with np.load(root / filename, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}

def save_binary(data, filename):
    labels = data["y"]
    keep = np.isin(labels, ["N", "S", "V"])
    indices = np.flatnonzero(keep)

    y_text = labels[indices]
    y = (y_text != "N").astype(np.int64)

    output = {key: data[key][indices] for key in data}
    output["y"] = y
    np.savez_compressed(root / filename, **output)

    print(f"\n{filename}")
    print("Shape:", output["X"].shape)
    print("N:", int((y == 0).sum()))
    print("Abnormal:", int((y == 1).sum()))

# Prepare training data: randomly select 5,000 N beats,
# retain all S and V beats.
train = load_data("train_nsv_no_cap.npz")
labels = train["y"]

n_indices = np.flatnonzero(labels == "N")
abnormal_indices = np.flatnonzero(np.isin(labels, ["S", "V"]))

if len(n_indices) < 5000:
    raise ValueError("Fewer than 5,000 normal training beats.")
if len(abnormal_indices) == 0:
    raise ValueError("No S/V training beats found.")

selected_n = rng.choice(n_indices, size=5000, replace=False)
selected = np.concatenate([selected_n, abnormal_indices])
rng.shuffle(selected)

train_out = {key: train[key][selected] for key in train}
train_out["y"] = (
    train_out["y"] != "N"
).astype(np.int64)

np.savez_compressed(root / "train_binary_n5000.npz", **train_out)

print("\ntrain_binary_n5000.npz")
print("Shape:", train_out["X"].shape)
print("N:", int((train_out["y"] == 0).sum()))
print("Abnormal:", int((train_out["y"] == 1).sum()))

# Prepare validation data without downsampling.
validation = load_data("validation_raw.npz")
save_binary(validation, "validation_binary.npz")

print("\nLabel mapping: N=0, Abnormal (S+V)=1")
print("Test data was not modified.")
