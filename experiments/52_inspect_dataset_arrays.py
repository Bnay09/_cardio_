
from pathlib import Path
import numpy as np

ROOT = Path("outputs/datasets")

files = [
    "train_raw.npz",
    "validation_raw.npz",
    "test_raw.npz",
    "traditional_train_features_raw.npz",
]

for filename in files:
    path = ROOT / filename
    print(f"\n{'=' * 55}\n{filename}")

    with np.load(path, allow_pickle=True) as data:
        for key in data.files:
            arr = data[key]
            print(f"{key}: shape={arr.shape}, dtype={arr.dtype}")

            if key.lower() in ("y", "labels", "label"):
                values, counts = np.unique(arr.astype(str), return_counts=True)
                print("  Class counts:", dict(zip(values, counts)))

            if "feature" in key.lower() and arr.ndim == 1:
                print("  Feature names:", arr[:20])
