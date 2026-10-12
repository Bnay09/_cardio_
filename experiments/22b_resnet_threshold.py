
from pathlib import Path
import runpy

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "outputs/checkpoints/binary_resnet18_1d_best.pt"
VALIDATION = ROOT / "outputs/datasets/validation_binary.npz"

# Reuse the exact architecture used for training.
namespace = runpy.run_path(str(ROOT / "experiments/22_binary_resnet18.py"))
ResNet18_1D = namespace["ResNet18_1D"]

checkpoint = torch.load(CHECKPOINT, map_location="cpu")
data = np.load(VALIDATION)

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)

# Use training-set normalization statistics saved in the checkpoint.
X = (X - checkpoint["normalization_mean"]) / checkpoint["normalization_std"]
X = torch.from_numpy(X[:, None, :])

model = ResNet18_1D(
    width_multiplier=checkpoint["width_multiplier"]
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Predict probabilities in batches to limit CPU memory use.
probabilities = []

with torch.no_grad():
    for start in range(0, len(X), 128):
        logits = model(X[start:start + 128])
        probabilities.extend(
            torch.softmax(logits, dim=1)[:, 1].numpy()
        )

probabilities = np.asarray(probabilities)

def report(threshold):
    predictions = (probabilities >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(
            y, predictions, average="macro", zero_division=0
        ),
        "abnormal_precision": precision_score(
            y, predictions, zero_division=0
        ),
        "abnormal_sensitivity": recall_score(
            y, predictions, zero_division=0
        ),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "tn": int(tn),
        "tp": int(tp),
    }

default = report(0.50)
results = [report(float(t)) for t in np.arange(0.30, 0.801, 0.01)]
best = max(results, key=lambda r: r["macro_f1"])

print("\n--- Default threshold: 0.50 ---")
for key, value in default.items():
    print(f"{key}: {value}")

print("\n--- Best validation macro-F1 threshold ---")
for key, value in best.items():
    print(f"{key}: {value}")

print("\n--- Threshold comparison ---")
print("threshold | macro-F1 | abnormal precision | abnormal sensitivity | FP")
for r in results:
    if abs(r["threshold"] - 0.50) < 0.005 or abs(
        r["threshold"] - best["threshold"]
    ) < 0.005:
        print(
            f'{r["threshold"]:.2f} | {r["macro_f1"]:.4f} | '
            f'{r["abnormal_precision"]:.4f} | '
            f'{r["abnormal_sensitivity"]:.4f} | '
            f'{r["false_positives"]}'
        )
