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
EPOCHS = 15
BATCH_SIZE = 128
PATIENCE = 4
LEARNING_RATE = 1e-3
NOISE_STD = 0.01
CLASS_NAMES = ["N", "S", "V"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

DEVICE = torch.device("cpu")
DATA_DIR = Path("outputs/datasets/resnet18_mlii_v1")
OUT_DIR = Path("outputs/models/inceptiontime_sqrt_weights_v1")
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


class InceptionModule1D(nn.Module):
    def __init__(self, in_channels, filters=16, bottleneck=16):
        super().__init__()

        self.bottleneck = nn.Sequential(
            nn.Conv1d(in_channels, bottleneck, kernel_size=1, bias=False),
            nn.BatchNorm1d(bottleneck),
            nn.ReLU(inplace=True),
        ) if in_channels > 1 else nn.Identity()

        branch_in = bottleneck if in_channels > 1 else in_channels

        self.conv39 = nn.Conv1d(
            branch_in, filters, kernel_size=39, padding=19, bias=False
        )
        self.conv19 = nn.Conv1d(
            branch_in, filters, kernel_size=19, padding=9, bias=False
        )
        self.conv9 = nn.Conv1d(
            branch_in, filters, kernel_size=9, padding=4, bias=False
        )

        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, filters, kernel_size=1, bias=False),
        )

        self.bn = nn.BatchNorm1d(filters * 4)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        reduced = self.bottleneck(x)
        out = torch.cat([
            self.conv39(reduced),
            self.conv19(reduced),
            self.conv9(reduced),
            self.pool_branch(x),
        ], dim=1)
        return self.relu(self.bn(out))


class InceptionBlock1D(nn.Module):
    def __init__(self, in_channels, filters=16, modules=3):
        super().__init__()
        layers = []
        channels = in_channels

        for _ in range(modules):
            layers.append(InceptionModule1D(channels, filters=filters))
            channels = filters * 4

        self.modules_list = nn.Sequential(*layers)
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.modules_list(x) + self.shortcut(x))


class InceptionTime1D(nn.Module):
    def __init__(self, in_channels=2, num_classes=3):
        super().__init__()
        self.block1 = InceptionBlock1D(in_channels, filters=16, modules=3)
        self.block2 = InceptionBlock1D(64, filters=16, modules=3)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(self.dropout(x))


model = InceptionTime1D().to(DEVICE)
params = sum(p.numel() for p in model.parameters() if p.requires_grad)

# Load the existing best checkpoint. No training occurs.
checkpoint = OUT_DIR / "best_model.pt"
model.load_state_dict(
    torch.load(checkpoint, map_location=DEVICE, weights_only=True)
)
model.eval()

all_y = []
all_probs = []

with torch.inference_mode():
    for xb, yb in val_loader:
        probs = torch.softmax(model(xb.to(DEVICE)), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_y.append(yb.numpy())

y_true = np.concatenate(all_y)
probs = np.concatenate(all_probs)

# Baseline: normal argmax classification.
baseline_pred = probs.argmax(axis=1)
baseline_f1 = f1_score(
    y_true, baseline_pred, average="macro", zero_division=0
)
baseline_acc = accuracy_score(y_true, baseline_pred)

# For each threshold, predict S when P(S) >= threshold.
# Otherwise, choose whichever is more likely: N or V.
results = []

for threshold in np.arange(0.01, 0.501, 0.01):
    pred = np.where(
        probs[:, 1] >= threshold,
        1,
        np.where(probs[:, 2] > probs[:, 0], 2, 0)
    )

    cm = confusion_matrix(y_true, pred, labels=[0, 1, 2])
    s_recall = cm[1, 1] / max(cm[1].sum(), 1)

    results.append({
        "threshold": round(float(threshold), 2),
        "macro_f1": float(f1_score(
            y_true, pred, average="macro", zero_division=0
        )),
        "accuracy": float(accuracy_score(y_true, pred)),
        "s_recall": float(s_recall),
        "confusion_matrix": cm.tolist()
    })

results.sort(key=lambda r: (r["macro_f1"], r["accuracy"]), reverse=True)

report = {
    "selection_data": "validation only",
    "baseline_argmax": {
        "macro_f1": float(baseline_f1),
        "accuracy": float(baseline_acc)
    },
    "top_thresholds": results[:10]
}

report_path = Path("outputs/reports/inceptiontime_threshold_validation.json")
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print(f"\nValidation baseline Macro-F1: {baseline_f1:.4f}")
print(f"Validation baseline accuracy: {baseline_acc:.4f}")
print("\nTop 10 thresholds (ranked by validation Macro-F1):")
for r in results[:10]:
    print(
        f"S threshold={r['threshold']:.2f} | "
        f"Macro-F1={r['macro_f1']:.4f} | "
        f"Accuracy={r['accuracy']:.4f} | "
        f"S recall={r['s_recall']:.4f}"
    )

print(f"\nSaved report: {report_path}")
