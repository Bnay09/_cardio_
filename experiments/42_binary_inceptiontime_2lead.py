
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

# =========================
# Configuration
# =========================
SEED = 42
EPOCHS = 15
BATCH_SIZE = 128
PATIENCE = 4
LEARNING_RATE = 1e-3
NOISE_STD = 0.01

CLASS_NAMES = ["Normal (N)", "Abnormal (S+V)"]

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "outputs/datasets/resnet18_mlii_v1"
BINARY_DIR = ROOT / "outputs/datasets/binary_2lead_v1"
OUT_DIR = ROOT / "outputs/models/binary_inceptiontime_2lead_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

DEVICE = torch.device("cpu")


# =========================
# Load raw ECG and binary labels
# =========================
def load_split(name):
    with np.load(RAW_DIR / f"{name}_raw.npz") as raw:
        X = raw["X"].astype(np.float32, copy=True)
        record_id = raw["record_id"].copy()
        sample_index = raw["sample_index"].copy()

    with np.load(BINARY_DIR / f"{name}.npz") as binary:
        y = binary["y"].astype(np.int64, copy=True)

    if len(X) != len(y):
        raise ValueError(f"{name}: ECG and label counts do not match.")

    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"{name}: labels must be 0=N and 1=S+V.")

    if X.ndim != 3 or X.shape[1:] != (2, 324):
        raise ValueError(f"{name}: unexpected ECG shape {X.shape}.")

    return {
        "X": X,
        "y": y,
        "record_id": record_id,
        "sample_index": sample_index,
    }


train = load_split("train")
val = load_split("validation")
test = load_split("test")

for name, data in [
    ("Train", train),
    ("Validation", val),
    ("Test", test),
]:
    counts = np.bincount(data["y"], minlength=2)
    print(
        f"{name}: X={data['X'].shape}, "
        f"classes [N, S+V]={counts.tolist()}"
    )


# =========================
# Verify record-wise separation
# =========================
record_sets = [
    set(train["record_id"].tolist()),
    set(val["record_id"].tolist()),
    set(test["record_id"].tolist()),
]

assert record_sets[0].isdisjoint(record_sets[1])
assert record_sets[0].isdisjoint(record_sets[2])
assert record_sets[1].isdisjoint(record_sets[2])

print("Record-wise separation: verified.")


# =========================
# Normalize using training data only
# =========================
mean = train["X"].mean(
    axis=(0, 2), dtype=np.float64
).astype(np.float32)

std = train["X"].std(
    axis=(0, 2), dtype=np.float64
).astype(np.float32)

std = np.maximum(std, 1e-6)

for split in (train, val, test):
    split["X"] -= mean[None, :, None]
    split["X"] /= std[None, :, None]

print("Training lead means:", mean.tolist())
print("Training lead stds:", std.tolist())


# =========================
# Dataset and loaders
# =========================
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
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

val_loader = DataLoader(
    ECGDataset(val),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

test_loader = DataLoader(
    ECGDataset(test),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# =========================
# InceptionTime architecture
# =========================
class InceptionModule1D(nn.Module):
    def __init__(self, in_channels, filters=16, bottleneck=16):
        super().__init__()

        self.bottleneck = (
            nn.Sequential(
                nn.Conv1d(
                    in_channels, bottleneck,
                    kernel_size=1, bias=False
                ),
                nn.BatchNorm1d(bottleneck),
                nn.ReLU(inplace=True),
            )
            if in_channels > 1
            else nn.Identity()
        )

        branch_in = (
            bottleneck if in_channels > 1 else in_channels
        )

        self.conv39 = nn.Conv1d(
            branch_in, filters,
            kernel_size=39, padding=19, bias=False
        )
        self.conv19 = nn.Conv1d(
            branch_in, filters,
            kernel_size=19, padding=9, bias=False
        )
        self.conv9 = nn.Conv1d(
            branch_in, filters,
            kernel_size=9, padding=4, bias=False
        )

        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(
                kernel_size=3, stride=1, padding=1
            ),
            nn.Conv1d(
                in_channels, filters,
                kernel_size=1, bias=False
            ),
        )

        self.bn = nn.BatchNorm1d(filters * 4)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        reduced = self.bottleneck(x)

        out = torch.cat(
            [
                self.conv39(reduced),
                self.conv19(reduced),
                self.conv9(reduced),
                self.pool_branch(x),
            ],
            dim=1,
        )

        return self.relu(self.bn(out))


class InceptionBlock1D(nn.Module):
    def __init__(self, in_channels, filters=16, modules=3):
        super().__init__()

        layers = []
        channels = in_channels

        for _ in range(modules):
            layers.append(
                InceptionModule1D(channels, filters=filters)
            )
            channels = filters * 4

        self.modules_list = nn.Sequential(*layers)

        self.shortcut = nn.Sequential(
            nn.Conv1d(
                in_channels, channels,
                kernel_size=1, bias=False
            ),
            nn.BatchNorm1d(channels),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(
            self.modules_list(x) + self.shortcut(x)
        )


class InceptionTime1D(nn.Module):
    def __init__(self, in_channels=2, num_classes=2):
        super().__init__()

        self.block1 = InceptionBlock1D(
            in_channels, filters=16, modules=3
        )
        self.block2 = InceptionBlock1D(
            64, filters=16, modules=3
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(self.dropout(x))


model = InceptionTime1D().to(DEVICE)

params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print(f"\nInceptionTime parameters: {params:,}")


# =========================
# Class-weighted loss
# =========================
counts = np.bincount(
    train["y"], minlength=2
).astype(np.float64)

if np.any(counts == 0):
    raise ValueError("A binary class is missing from training data.")

# Same square-root inverse-frequency weighting strategy as binary CNN
weights = np.sqrt(len(train["y"]) / (2.0 * counts))

class_weights = torch.tensor(
    weights, dtype=torch.float32, device=DEVICE
)

print("Training counts [N, S+V]:", counts.astype(int).tolist())
print("Class weights [N, S+V]:", weights.round(4).tolist())

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4,
)


# =========================
# Training and validation
# =========================
def run_epoch(loader, training):
    model.train(training)

    total_loss = 0.0
    actual = []
    predicted = []

    for xb, yb in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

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
        predicted.extend(
            logits.argmax(dim=1).cpu().numpy().tolist()
        )

    return {
        "loss": total_loss / len(loader.dataset),
        "macro_f1": f1_score(
            actual, predicted,
            average="macro", zero_division=0
        ),
        "accuracy": accuracy_score(actual, predicted),
    }


best_f1 = -1.0
best_epoch = 0
wait = 0
history = []

start_all = time.perf_counter()

print("\nStarting binary InceptionTime training on CPU...")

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
        f"train loss={row['train_loss']:.4f} | "
        f"train F1={row['train_macro_f1']:.4f} | "
        f"val loss={row['val_loss']:.4f} | "
        f"val Macro-F1={row['val_macro_f1']:.4f} | "
        f"val accuracy={row['val_accuracy']:.4f} | "
        f"{elapsed:.1f}s"
    )

    if val_metrics["macro_f1"] > best_f1:
        best_f1 = val_metrics["macro_f1"]
        best_epoch = epoch
        wait = 0

        torch.save(
            model.state_dict(),
            OUT_DIR / "best_model.pt"
        )
    else:
        wait += 1

    if wait >= PATIENCE:
        print(f"Early stopping at epoch {epoch}.")
        break

with open(
    OUT_DIR / "history.json", "w", encoding="utf-8"
) as f:
    json.dump(history, f, indent=2)


# =========================
# Final test evaluation
# Test set is evaluated only after checkpoint selection
# =========================
model.load_state_dict(
    torch.load(
        OUT_DIR / "best_model.pt",
        map_location=DEVICE,
        weights_only=True,
    )
)

model.eval()

y_true = []
y_pred = []
test_loss_sum = 0.0

with torch.inference_mode():
    for xb, yb in test_loader:
        xb = xb.to(DEVICE)
        yb_device = yb.to(DEVICE)

        logits = model(xb)
        loss = criterion(logits, yb_device)

        test_loss_sum += loss.item() * len(yb)

        y_true.extend(yb.numpy().tolist())
        y_pred.extend(
            logits.argmax(dim=1).cpu().numpy().tolist()
        )

test_f1 = f1_score(
    y_true, y_pred,
    average="macro", zero_division=0
)

test_acc = accuracy_score(y_true, y_pred)

class_f1 = f1_score(
    y_true, y_pred,
    labels=[0, 1], average=None, zero_division=0
)

sensitivity = recall_score(
    y_true, y_pred,
    labels=[0, 1], average=None, zero_division=0
)

cm = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
)


# =========================
# Approximate CPU inference latency
# =========================
sample = torch.from_numpy(
    test["X"][:min(128, len(test["X"]))]
)

with torch.inference_mode():
    for _ in range(3):
        model(sample)

    start = time.perf_counter()
    repeats = 10

    for _ in range(repeats):
        model(sample)

    inference_seconds = (
        time.perf_counter() - start
    ) / (repeats * len(sample))


checkpoint_size_mb = (
    OUT_DIR / "best_model.pt"
).stat().st_size / (1024 ** 2)

training_seconds = time.perf_counter() - start_all


# =========================
# Save final metrics
# =========================
results = {
    "model": "Binary InceptionTime 1D CNN, two ECG leads",
    "task": "Normal (N) vs Abnormal (S+V)",
    "seed": SEED,
    "best_epoch": best_epoch,
    "best_validation_macro_f1": best_f1,
    "test_accuracy": test_acc,
    "test_macro_f1": test_f1,
    "test_loss": test_loss_sum / len(test_loader.dataset),
    "test_abnormal_sensitivity": float(sensitivity[1]),
    "test_normal_sensitivity": float(sensitivity[0]),
    "test_per_class_f1": dict(
        zip(CLASS_NAMES, class_f1.tolist())
    ),
    "test_sensitivity": dict(
        zip(CLASS_NAMES, sensitivity.tolist())
    ),
    "confusion_matrix_rows_true_cols_pred": cm.tolist(),
    "parameters": params,
    "checkpoint_size_MB": checkpoint_size_mb,
    "approx_cpu_inference_ms_per_beat": (
        inference_seconds * 1000
    ),
    "training_seconds": training_seconds,
    "training_class_counts": counts.astype(int).tolist(),
    "class_weights": weights.tolist(),
    "training_normalization_mean": mean.tolist(),
    "training_normalization_std": std.tolist(),
    "gaussian_noise_std_normalized": NOISE_STD,
    "train_records": sorted(record_sets[0]),
    "validation_records": sorted(record_sets[1]),
    "test_records": sorted(record_sets[2]),
}

with open(
    OUT_DIR / "test_metrics.json", "w", encoding="utf-8"
) as f:
    json.dump(results, f, indent=2)


# =========================
# Print final results
# =========================
print("\n========== FINAL TEST RESULTS ==========")
print(f"Best epoch: {best_epoch}")
print(f"Best validation Macro-F1: {best_f1:.4f}")
print(f"Test accuracy: {test_acc:.4f}")
print(f"Test Macro-F1: {test_f1:.4f}")
print(f"Abnormal sensitivity: {sensitivity[1]:.4f}")
print(f"Normal sensitivity: {sensitivity[0]:.4f}")

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
)

print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(cm)

print(f"\nParameters: {params:,}")
print(f"Checkpoint size: {checkpoint_size_mb:.3f} MB")
print(
    "Approx. CPU inference: "
    f"{inference_seconds * 1000:.4f} ms/beat"
)
print(f"Training time: {training_seconds:.1f} seconds")
print(f"Saved results to: {OUT_DIR}")

