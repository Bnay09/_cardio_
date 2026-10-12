import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, confusion_matrix,
    classification_report
)

SEED = 42
EPOCHS = 20
BATCH_SIZE = 128
PATIENCE = 5
LEARNING_RATE = 1e-3
NOISE_STD = 0.01
CLASS_NAMES = ["N", "S", "V"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

DEVICE = torch.device("cpu")
DATA_DIR = Path("outputs/datasets/resnet18_mlii_v1")
OUT_DIR = Path("outputs/models/se_resnet18_mlii_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_split(name):
    data = np.load(DATA_DIR / f"{name}_raw.npz")
    return {
        "X": data["X"].astype(np.float32, copy=True),
        "y": data["y"].astype(np.int64),
        "record_id": data["record_id"],
        "sample_index": data["sample_index"],
    }

train = load_split("train")
val = load_split("validation")
test = load_split("test")

# Confirm expected two-lead shape and valid class IDs.
for name, data in [("train", train), ("validation", val), ("test", test)]:
    assert data["X"].ndim == 3 and data["X"].shape[1:] == (2, 324)
    assert set(np.unique(data["y"])).issubset({0, 1, 2})
    print(f"{name}: X={data['X'].shape}, y={data['y'].shape}, "
          f"classes={np.bincount(data['y'], minlength=3).tolist()}")

# Explicit record-separation check.
record_sets = [set(train["record_id"]), set(val["record_id"]), set(test["record_id"])]
assert record_sets[0].isdisjoint(record_sets[1])
assert record_sets[0].isdisjoint(record_sets[2])
assert record_sets[1].isdisjoint(record_sets[2])

# Compute per-lead normalization statistics using training data only.
mean = train["X"].mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
std = train["X"].std(axis=(0, 2), dtype=np.float64).astype(np.float32)
std = np.maximum(std, 1e-6)

print("Training lead means:", mean.tolist())
print("Training lead stds:", std.tolist())

# Normalize in-place to avoid holding extra full-size arrays in memory.
for split in (train, val, test):
    split["X"] -= mean[None, :, None]
    split["X"] /= std[None, :, None]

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
    ECGDataset(train, augment=True), batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0
)
val_loader = DataLoader(
    ECGDataset(val), batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)
test_loader = DataLoader(
    ECGDataset(test), batch_size=BATCH_SIZE,
    shuffle=False, num_workers=0
)

class SEBlock1D(nn.Module):
    """Channel attention using global temporal average pooling."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.pool(x).squeeze(-1)
        scale = self.fc(scale).unsqueeze(-1)
        return x * scale


class BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=3,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SEBlock1D(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.relu(out + identity)


class ResNet18_1D(nn.Module):
    def __init__(self, in_channels=2, num_classes=3):
        super().__init__()
        self.in_channels = 32
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7,
                      stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = self.make_layer(32, blocks=2, stride=1)
        self.layer2 = self.make_layer(64, blocks=2, stride=2)
        self.layer3 = self.make_layer(128, blocks=2, stride=2)
        self.layer4 = self.make_layer(256, blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, num_classes)

    def make_layer(self, channels, blocks, stride):
        layers = [BasicBlock1D(self.in_channels, channels, stride)]
        self.in_channels = channels
        for _ in range(1, blocks):
            layers.append(BasicBlock1D(channels, channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)

model = ResNet18_1D().to(DEVICE)
params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nModel parameters: {params:,}")

# Class weights use training labels only.
counts = np.bincount(train["y"], minlength=3).astype(np.float64)
if np.any(counts == 0):
    raise ValueError("At least one class is missing from training data.")
weights = len(train["y"]) / (3.0 * counts)
class_weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
print("Class weights N/S/V:", weights.round(4).tolist())

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
)

def run_epoch(loader, training):
    model.train(training)
    total_loss = 0.0
    actual, predicted = [], []

    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(xb)
            loss = criterion(logits, yb)
            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * len(yb)
        actual.extend(yb.cpu().numpy().tolist())
        predicted.extend(logits.argmax(dim=1).cpu().numpy().tolist())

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
    start_time = time.perf_counter()
    train_metrics = run_epoch(train_loader, training=True)
    val_metrics = run_epoch(val_loader, training=False)
    elapsed = time.perf_counter() - start_time

    row = {
        "epoch": epoch,
        "train_loss": train_metrics["loss"],
        "train_macro_f1": train_metrics["macro_f1"],
        "val_loss": val_metrics["loss"],
        "val_macro_f1": val_metrics["macro_f1"],
        "val_accuracy": val_metrics["accuracy"],
        "seconds": elapsed,
    }
    history.append(row)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"train loss {row['train_loss']:.4f} | "
        f"train F1 {row['train_macro_f1']:.4f} | "
        f"val F1 {row['val_macro_f1']:.4f} | "
        f"val acc {row['val_accuracy']:.4f} | "
        f"{elapsed:.1f}s"
    )

    if val_metrics["macro_f1"] > best_f1:
        best_f1 = val_metrics["macro_f1"]
        best_epoch = epoch
        wait = 0
        torch.save(model.state_dict(), OUT_DIR / "best_model.pt")
    else:
        wait += 1

    if wait >= PATIENCE:
        print(f"Early stopping at epoch {epoch}.")
        break

with open(OUT_DIR / "history.json", "w", encoding="utf-8") as f:
    json.dump(history, f, indent=2)

# Reload the best validation-selected checkpoint, then evaluate test once.
model.load_state_dict(torch.load(
    OUT_DIR / "best_model.pt", map_location=DEVICE, weights_only=True
))
model.eval()

y_true, y_pred = [], []
test_loss_sum = 0.0
with torch.inference_mode():
    for xb, yb in test_loader:
        logits = model(xb.to(DEVICE))
        loss = criterion(logits, yb.to(DEVICE))
        test_loss_sum += loss.item() * len(yb)
        y_true.extend(yb.numpy().tolist())
        y_pred.extend(logits.argmax(dim=1).numpy().tolist())

test_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
test_acc = accuracy_score(y_true, y_pred)
class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
sensitivity = recall_score(
    y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0
)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

# Approximate CPU inference time per beat, with warm-up.
sample = torch.from_numpy(test["X"][:min(128, len(test["X"]))])
with torch.inference_mode():
    for _ in range(3):
        model(sample)
    start = time.perf_counter()
    repeats = 10
    for _ in range(repeats):
        model(sample)
    inference_seconds = (time.perf_counter() - start) / (
        repeats * len(sample)
    )

checkpoint_size_mb = (OUT_DIR / "best_model.pt").stat().st_size / (1024 ** 2)

results = {
    "model": "1D SE-ResNet18, two leads (MLII + V1)",
    "seed": SEED,
    "best_epoch": best_epoch,
    "best_validation_macro_f1": best_f1,
    "test_accuracy": test_acc,
    "test_macro_f1": test_f1,
    "test_loss": test_loss_sum / len(test_loader.dataset),
    "class_names": CLASS_NAMES,
    "test_per_class_f1": dict(zip(CLASS_NAMES, class_f1.tolist())),
    "test_sensitivity": dict(zip(CLASS_NAMES, sensitivity.tolist())),
    "confusion_matrix_rows_true_cols_pred": cm.tolist(),
    "parameters": params,
    "checkpoint_size_MB": checkpoint_size_mb,
    "approx_cpu_inference_ms_per_beat": inference_seconds * 1000,
    "training_normalization_mean": mean.tolist(),
    "training_normalization_std": std.tolist(),
    "gaussian_noise_std_normalized": NOISE_STD,
    "train_records": sorted(record_sets[0]),
    "validation_records": sorted(record_sets[1]),
    "test_records": sorted(record_sets[2]),
}

with open(OUT_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\n--- FINAL TEST RESULTS ---")
print(f"Best epoch: {best_epoch}")
print(f"Best validation Macro-F1: {best_f1:.4f}")
print(f"Test accuracy: {test_acc:.4f}")
print(f"Test Macro-F1: {test_f1:.4f}")
print("\nPer-class report:")
print(classification_report(
    y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES,
    digits=4, zero_division=0
))
print("Confusion matrix (rows=true, columns=predicted; N/S/V):")
print(cm)
print(f"Parameters: {params:,}")
print(f"Checkpoint size: {checkpoint_size_mb:.2f} MB")
print(f"Approx. CPU inference: {inference_seconds * 1000:.4f} ms/beat")
print(f"Saved results to: {OUT_DIR}")
