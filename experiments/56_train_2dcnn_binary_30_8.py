
from pathlib import Path
import copy
import json
import random
import time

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

# ============================================================
# Configuration
# ============================================================

SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 30
PATIENCE = 6
LR = 1e-3
WEIGHT_DECAY = 1e-4
IMAGE_SIZE = 32
DEVICE = torch.device("cpu")

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "outputs" / "2dcnn_30_8_experiment"
DATA_DIR = EXP_DIR / "datasets"
CACHE_DIR = EXP_DIR / "stft_cache"
MODEL_DIR = EXP_DIR / "models_binary"
RESULT_DIR = EXP_DIR / "results_binary"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)


# ============================================================
# Load data and verify record separation
# ============================================================

def load_split(name):
    with np.load(DATA_DIR / f"{name}_raw.npz", allow_pickle=False) as d:
        y = d["y"].astype(np.int64)
        records = d["record_id"].astype(str) if "record_id" in d else None

    return y, records


y_train_3, train_records = load_split("train")
y_val_3, val_records = load_split("validation")
y_test_3, test_records = load_split("test")

# Binary mapping: N -> 0, S/V -> 1.
y_train = (y_train_3 != 0).astype(np.int64)
y_val = (y_val_3 != 0).astype(np.int64)
y_test = (y_test_3 != 0).astype(np.int64)

if all(r is not None for r in (train_records, val_records, test_records)):
    assert set(train_records).isdisjoint(set(val_records))
    assert set(train_records).isdisjoint(set(test_records))
    assert set(val_records).isdisjoint(set(test_records))
    print("Record separation: PASS")

for name, y in (
    ("Train", y_train),
    ("Validation", y_val),
    ("Test", y_test),
):
    print(f"{name}: {len(y)} beats; [N, abnormal] =",
          np.bincount(y, minlength=2).tolist())


# ============================================================
# Load existing STFT preprocessing statistics
# Reuses the separate experiment's spectrogram cache.
# ============================================================

prep_path = MODEL_DIR.parent / "models" / "preprocessing.json"

# The 3-class script saves its preprocessing configuration here.
if not prep_path.exists():
    prep_path = EXP_DIR / "models" / "preprocessing.json"

if not prep_path.exists():
    raise FileNotFoundError(
        "Preprocessing configuration not found. Run "
        "experiments.55_train_2dcnn_30_8 successfully first."
    )

with open(prep_path, "r", encoding="utf-8") as f:
    prep = json.load(f)

feature_mean = np.asarray(
    prep["spectrogram_mean"], dtype=np.float32
).reshape(2, 1, 1)

feature_std = np.maximum(
    np.asarray(prep["spectrogram_std"], dtype=np.float32),
    1e-6,
).reshape(2, 1, 1)

for name, y in (
    ("train", y_train),
    ("validation", y_val),
    ("test", y_test),
):
    path = CACHE_DIR / f"{name}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing STFT cache: {path}")

    arr = np.load(path, mmap_mode="r")
    if arr.shape != (len(y), 2, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"{name}: cache shape {arr.shape} does not match labels"
        )
    del arr


# ============================================================
# Dataset: always return float32 input tensors
# ============================================================

class SpectrogramDataset(Dataset):
    def __init__(self, name, labels):
        self.X = np.load(
            CACHE_DIR / f"{name}.npy",
            mmap_mode="r",
        )
        self.y = torch.from_numpy(
            np.asarray(labels, dtype=np.int64).copy()
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = np.array(self.X[idx], dtype=np.float32, copy=True)
        x = (x - feature_mean) / feature_std
        x = np.asarray(x, dtype=np.float32)
        return torch.from_numpy(x), self.y[idx]


train_ds = SpectrogramDataset("train", y_train)
val_ds = SpectrogramDataset("validation", y_val)
test_ds = SpectrogramDataset("test", y_test)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)


# ============================================================
# Binary 2D CNN
# ============================================================

class CNN2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = CNN2D().to(DEVICE)
params = sum(p.numel() for p in model.parameters() if p.requires_grad)

counts = np.bincount(y_train, minlength=2).astype(np.float32)
weights = np.sqrt(len(y_train) / (2.0 * np.maximum(counts, 1)))

criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE)
)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2
)

print("\nDevice:", DEVICE)
print("Trainable parameters:", params)
print("Training class weights [N, abnormal]:", weights.tolist())


# ============================================================
# Validation
# ============================================================

def evaluate(loader):
    model.eval()
    truths, predictions = [], []
    loss_sum, total = 0.0, 0

    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device=DEVICE, dtype=torch.float32)
            yb = yb.to(device=DEVICE, dtype=torch.long)

            logits = model(xb)
            loss = criterion(logits, yb)

            loss_sum += loss.item() * len(yb)
            total += len(yb)
            truths.extend(yb.cpu().numpy().tolist())
            predictions.extend(logits.argmax(1).cpu().numpy().tolist())

    return (
        np.asarray(truths),
        np.asarray(predictions),
        loss_sum / max(total, 1),
    )


# ============================================================
# Training with validation Macro-F1 early stopping
# ============================================================

best_f1 = -1.0
best_epoch = 0
best_state = None
wait = 0
history = []
training_start = time.perf_counter()

for epoch in range(1, MAX_EPOCHS + 1):
    epoch_start = time.perf_counter()
    model.train()
    loss_sum, total = 0.0, 0

    for xb, yb in train_loader:
        xb = xb.to(device=DEVICE, dtype=torch.float32)
        yb = yb.to(device=DEVICE, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * len(yb)
        total += len(yb)

    train_loss = loss_sum / max(total, 1)
    val_true, val_pred, val_loss = evaluate(val_loader)

    val_f1 = f1_score(
        val_true, val_pred, labels=[0, 1],
        average="macro", zero_division=0
    )
    val_acc = accuracy_score(val_true, val_pred)
    scheduler.step(val_f1)

    history.append({
        "epoch": epoch,
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "val_macro_f1": float(val_f1),
        "val_accuracy": float(val_acc),
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
    })

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"train loss={train_loss:.4f} | "
        f"val loss={val_loss:.4f} | "
        f"val Macro-F1={val_f1:.4f} | "
        f"val accuracy={val_acc:.4f} | "
        f"time={time.perf_counter()-epoch_start:.1f}s"
    )

    if val_f1 > best_f1:
        best_f1 = float(val_f1)
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
        torch.save(best_state, MODEL_DIR / "best_model.pt")
    else:
        wait += 1

    if wait >= PATIENCE:
        print("Early stopping.")
        break

if best_state is None:
    raise RuntimeError("No best checkpoint was produced.")

training_seconds = time.perf_counter() - training_start


# ============================================================
# Final held-out test evaluation: run once
# ============================================================

model.load_state_dict(torch.load(
    MODEL_DIR / "best_model.pt",
    map_location=DEVICE,
    weights_only=True,
))
model.eval()

test_true, test_pred = [], []
inference_seconds, inference_count = 0.0, 0

with torch.inference_mode():
    for xb, yb in test_loader:
        xb = xb.to(device=DEVICE, dtype=torch.float32)

        start = time.perf_counter()
        logits = model(xb)
        inference_seconds += time.perf_counter() - start

        inference_count += len(yb)
        test_true.extend(yb.numpy().tolist())
        test_pred.extend(logits.argmax(1).cpu().numpy().tolist())

test_true = np.asarray(test_true)
test_pred = np.asarray(test_pred)

cm = confusion_matrix(test_true, test_pred, labels=[0, 1])
report = classification_report(
    test_true,
    test_pred,
    labels=[0, 1],
    target_names=["Normal (N)", "Abnormal (S+V)"],
    output_dict=True,
    zero_division=0,
)

normal_sensitivity, abnormal_sensitivity = recall_score(
    test_true,
    test_pred,
    labels=[0, 1],
    average=None,
    zero_division=0,
)

checkpoint = MODEL_DIR / "best_model.pt"

metrics = {
    "model": "Binary 2D CNN with two-lead STFT spectrograms",
    "experiment": "custom record-wise 30-development-record/8-test-record split",
    "seed": SEED,
    "input_size": [2, IMAGE_SIZE, IMAGE_SIZE],
    "parameters": int(params),
    "best_epoch": int(best_epoch),
    "best_validation_macro_f1": float(best_f1),
    "test_samples": int(len(test_true)),
    "test_accuracy": float(accuracy_score(test_true, test_pred)),
    "test_macro_f1": float(f1_score(
        test_true, test_pred, labels=[0, 1],
        average="macro", zero_division=0
    )),
    "normal_sensitivity": float(normal_sensitivity),
    "abnormal_sensitivity": float(abnormal_sensitivity),
    "test_confusion_matrix": cm.tolist(),
    "test_classification_report": report,
    "cnn_inference_ms_per_beat": float(
        1000 * inference_seconds / max(inference_count, 1)
    ),
    "transform_included_in_latency": False,
    "checkpoint_size_mb": float(checkpoint.stat().st_size / (1024 ** 2)),
    "training_seconds": float(training_seconds),
    "training_class_counts": counts.astype(int).tolist(),
    "class_weights": weights.tolist(),
    "train_records": sorted(set(train_records.tolist()))
        if train_records is not None else None,
    "validation_records": sorted(set(val_records.tolist()))
        if val_records is not None else None,
    "test_records": sorted(set(test_records.tolist()))
        if test_records is not None else None,
}

(RESULT_DIR / "history.json").write_text(
    json.dumps(history, indent=2), encoding="utf-8"
)
(RESULT_DIR / "test_metrics.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)

print("\n" + "=" * 55)
print("FINAL BINARY TEST RESULTS")
print("=" * 55)
print("Test beats:", len(test_true))
print(f"Accuracy: {metrics['test_accuracy']:.4f}")
print(f"Macro-F1: {metrics['test_macro_f1']:.4f}")
print(f"Normal sensitivity: {normal_sensitivity:.4f}")
print(f"Abnormal sensitivity: {abnormal_sensitivity:.4f}")
print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
print(cm)
print("\nClassification report:")
print(classification_report(
    test_true, test_pred,
    labels=[0, 1],
    target_names=["Normal (N)", "Abnormal (S+V)"],
    zero_division=0,
))
print("Best epoch:", best_epoch)
print("Trainable parameters:", params)
print("CNN inference ms/beat:",
      round(metrics["cnn_inference_ms_per_beat"], 4))
print("Checkpoint size MB:", round(metrics["checkpoint_size_mb"], 3))
print("Training seconds:", round(training_seconds, 2))
print("Checkpoint:", checkpoint)
print("Results:", RESULT_DIR)
