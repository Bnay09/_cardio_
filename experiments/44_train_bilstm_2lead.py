import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    confusion_matrix, classification_report
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "outputs/datasets/resnet18_mlii_v1"
BINARY_DIR = ROOT / "outputs/datasets/binary_2lead_v1"

SEED = 42
EPOCHS = 15
BATCH_SIZE = 128
PATIENCE = 4
LR = 1e-3
NOISE_STD = 0.01
DEVICE = torch.device("cpu")

parser = argparse.ArgumentParser()
parser.add_argument("--task", choices=["multiclass", "binary"], required=True)
args = parser.parse_args()

NUM_CLASSES = 3 if args.task == "multiclass" else 2
CLASS_NAMES = ["N", "S", "V"] if NUM_CLASSES == 3 else ["N", "S+V"]
OUT_DIR = ROOT / "outputs/models" / f"{args.task}_bilstm_2lead_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def load_split(name):
    with np.load(RAW_DIR / f"{name}_raw.npz") as raw:
        X = raw["X"].astype(np.float32, copy=True)
        y_raw = raw["y"].astype(np.int64, copy=True)
        record_id = raw["record_id"].copy()

    if args.task == "binary":
        with np.load(BINARY_DIR / f"{name}.npz") as binary:
            y = binary["y"].astype(np.int64, copy=True)
    else:
        y = y_raw

    if len(X) != len(y):
        raise ValueError(f"{name}: ECG and label counts do not match.")
    if X.ndim != 3 or X.shape[1:] != (2, 324):
        raise ValueError(f"{name}: unexpected ECG shape {X.shape}.")
    if not set(np.unique(y)).issubset(set(range(NUM_CLASSES))):
        raise ValueError(f"{name}: invalid class labels.")

    return {"X": X, "y": y, "record_id": record_id}


train = load_split("train")
val = load_split("validation")
test = load_split("test")

for name, data in [("Train", train), ("Validation", val), ("Test", test)]:
    counts = np.bincount(data["y"], minlength=NUM_CLASSES)
    print(f"{name}: X={data['X'].shape}, class counts={counts.tolist()}")

# Verify that no record occurs in more than one split.
sets = [set(d["record_id"].tolist()) for d in (train, val, test)]
assert sets[0].isdisjoint(sets[1])
assert sets[0].isdisjoint(sets[2])
assert sets[1].isdisjoint(sets[2])
print("Record-wise separation: verified.")

# Normalize using training data only, separately for each lead.
mean = train["X"].mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
std = train["X"].std(axis=(0, 2), dtype=np.float64).astype(np.float32)
std = np.maximum(std, 1e-6)

for data in (train, val, test):
    data["X"] -= mean[None, :, None]
    data["X"] /= std[None, :, None]


class ECGDataset(Dataset):
    def __init__(self, data, augment=False):
        self.X = torch.from_numpy(data["X"])
        self.y = torch.from_numpy(data["y"])
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment:
            x = x + torch.randn_like(x) * NOISE_STD
        return x, self.y[idx]


train_loader = DataLoader(
    ECGDataset(train, augment=True),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    ECGDataset(val), batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    ECGDataset(test), batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)


class BiLSTM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=2,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # Input: (batch, 2 leads, 324 samples)
        # LSTM input: (batch, 324 time steps, 2 lead features)
        x = x.transpose(1, 2)
        _, (h_n, _) = self.lstm(x)
        forward_last = h_n[-2]
        backward_last = h_n[-1]
        features = torch.cat((forward_last, backward_last), dim=1)
        return self.fc(self.dropout(features))


model = BiLSTM(NUM_CLASSES).to(DEVICE)
params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"BiLSTM parameters: {params:,}")

counts = np.bincount(train["y"], minlength=NUM_CLASSES).astype(np.float64)
if np.any(counts == 0):
    raise ValueError("A class is missing from training data.")

# Match the weighting strategy used in the existing experiments.
if args.task == "binary":
    weights = np.sqrt(len(train["y"]) / (NUM_CLASSES * counts))
else:
    weights = len(train["y"]) / (NUM_CLASSES * counts)

criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE)
)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=1e-4
)


def run_epoch(loader, training):
    model.train(training)
    total_loss = 0.0
    actual, predicted = [], []

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = criterion(logits, y)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item() * len(y)
            actual.extend(y.cpu().numpy())
            predicted.extend(logits.argmax(dim=1).cpu().numpy())

    return {
        "loss": total_loss / len(loader.dataset),
        "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
        "accuracy": accuracy_score(actual, predicted),
    }


best_f1 = -1.0
best_epoch = 0
wait = 0
history = []

for epoch in range(1, EPOCHS + 1):
    start = time.perf_counter()
    tr = run_epoch(train_loader, True)
    va = run_epoch(val_loader, False)

    row = {
        "epoch": epoch,
        "train_loss": tr["loss"],
        "train_macro_f1": tr["macro_f1"],
        "val_loss": va["loss"],
        "val_macro_f1": va["macro_f1"],
        "val_accuracy": va["accuracy"],
        "seconds": time.perf_counter() - start,
    }
    history.append(row)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"train loss={tr['loss']:.4f} | "
        f"train F1={tr['macro_f1']:.4f} | "
        f"val F1={va['macro_f1']:.4f} | "
        f"val acc={va['accuracy']:.4f} | "
        f"{row['seconds']:.1f}s"
    )

    if va["macro_f1"] > best_f1:
        best_f1 = va["macro_f1"]
        best_epoch = epoch
        wait = 0
        torch.save(model.state_dict(), OUT_DIR / "best_model.pt")
    else:
        wait += 1

    if wait >= PATIENCE:
        print(f"Early stopping at epoch {epoch}.")
        break

with open(OUT_DIR / "history.json", "w") as f:
    json.dump(history, f, indent=2)

model.load_state_dict(torch.load(
    OUT_DIR / "best_model.pt", map_location=DEVICE, weights_only=True
))

# Final test evaluation, using the best validation-Macro-F1 checkpoint.
model.eval()
y_true, y_pred = [], []
test_loss = 0.0

start = time.perf_counter()
with torch.no_grad():
    for x, y in test_loader:
        logits = model(x)
        loss = criterion(logits, y)
        test_loss += loss.item() * len(y)
        y_true.extend(y.numpy())
        y_pred.extend(logits.argmax(dim=1).numpy())
inference_seconds = time.perf_counter() - start

cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
recalls = recall_score(
    y_true, y_pred, labels=list(range(NUM_CLASSES)),
    average=None, zero_division=0
)

results = {
    "model": "Two-lead BiLSTM",
    "task": args.task,
    "seed": SEED,
    "best_epoch": best_epoch,
    "best_validation_macro_f1": best_f1,
    "test_accuracy": accuracy_score(y_true, y_pred),
    "test_macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    "test_loss": test_loss / len(y_true),
    "per_class_recall": dict(zip(CLASS_NAMES, recalls.tolist())),
    "confusion_matrix": cm.tolist(),
    "classification_report": classification_report(
        y_true, y_pred, labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES, output_dict=True, zero_division=0
    ),
    "test_beats": len(y_true),
    "parameters": params,
    "checkpoint_size_mb": (OUT_DIR / "best_model.pt").stat().st_size / (1024**2),
    "approx_cpu_inference_ms_per_beat": inference_seconds * 1000 / len(y_true),
    "training_normalization_mean": mean.tolist(),
    "training_normalization_std": std.tolist(),
    "training_class_counts": counts.astype(int).tolist(),
    "class_weights": weights.tolist(),
}

with open(OUT_DIR / "test_metrics.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nBest epoch:", best_epoch)
print(f"Best validation Macro-F1: {best_f1:.4f}")
print(f"Test accuracy: {results['test_accuracy']:.4f}")
print(f"Test Macro-F1: {results['test_macro_f1']:.4f}")
print("Per-class recall:", results["per_class_recall"])
print("Confusion matrix:\n", cm)
print(f"Parameters: {params:,}")
print(f"Model size: {results['checkpoint_size_mb']:.3f} MB")
print(f"Approx. CPU inference: {results['approx_cpu_inference_ms_per_beat']:.4f} ms/beat")
print("Saved results to:", OUT_DIR)
