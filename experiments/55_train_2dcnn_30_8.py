
from pathlib import Path
from time import perf_counter
import copy
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    recall_score,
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
N_FFT = 64
HOP_LENGTH = 16
DEVICE = torch.device("cpu")

ROOT = Path(__file__).resolve().parents[1]

EXP_DIR = ROOT / "outputs" / "2dcnn_30_8_experiment"
DATA_DIR = EXP_DIR / "datasets"
CACHE_DIR = EXP_DIR / "stft_cache"
MODEL_DIR = EXP_DIR / "models"
RESULT_DIR = EXP_DIR / "results"

for directory in (CACHE_DIR, MODEL_DIR, RESULT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)


# ============================================================
# Load data
# ============================================================

def load_split(name):
    path = DATA_DIR / f"{name}_raw.npz"

    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)

        if "record_id" in data:
            records = data["record_id"].astype(str)
        else:
            records = None

    if X.ndim != 3 or X.shape[1:] != (2, 324):
        raise ValueError(
            f"{name}: expected shape (N, 2, 324), got {X.shape}"
        )

    if len(X) != len(y):
        raise ValueError(f"{name}: X/y length mismatch")

    if not np.isin(y, [0, 1, 2]).all():
        raise ValueError(f"{name}: labels must be 0=N, 1=S, 2=V")

    return X, y, records


X_train_raw, y_train, train_records = load_split("train")
X_val_raw, y_val, val_records = load_split("validation")
X_test_raw, y_test, test_records = load_split("test")

print("Raw dataset shapes:")
print("Train:", X_train_raw.shape, np.bincount(y_train, minlength=3))
print("Validation:", X_val_raw.shape, np.bincount(y_val, minlength=3))
print("Test:", X_test_raw.shape, np.bincount(y_test, minlength=3))

# Verify record-level separation.
if all(x is not None for x in (train_records, val_records, test_records)):
    train_ids = set(train_records)
    val_ids = set(val_records)
    test_ids = set(test_records)

    assert train_ids.isdisjoint(val_ids), "Train/validation record overlap"
    assert train_ids.isdisjoint(test_ids), "Train/test record overlap"
    assert val_ids.isdisjoint(test_ids), "Validation/test record overlap"

    print("Record separation: PASS")


# ============================================================
# Training-only ECG normalization
# ============================================================

lead_mean = X_train_raw.mean(
    axis=(0, 2), dtype=np.float64
).astype(np.float32)

lead_std = X_train_raw.std(
    axis=(0, 2), dtype=np.float64
).astype(np.float32)

lead_std = np.maximum(lead_std, 1e-6)

print("Lead means:", lead_mean.tolist())
print("Lead stds:", lead_std.tolist())

window = torch.hann_window(N_FFT, dtype=torch.float32)


# ============================================================
# Generate and cache STFT spectrograms
# Cache stores RAW log-magnitude spectrograms as float16.
# Feature normalization is applied later in the Dataset.
# ============================================================

def build_spectrogram_cache(name, X_raw):
    cache_path = CACHE_DIR / f"{name}.npy"

    if cache_path.exists():
        cached = np.load(cache_path, mmap_mode="r")

        expected_shape = (
            len(X_raw), 2, IMAGE_SIZE, IMAGE_SIZE
        )

        if cached.shape == expected_shape:
            print(f"Using cached spectrograms: {name}")
            return cached

        del cached
        cache_path.unlink()

    count = len(X_raw)

    output = np.lib.format.open_memmap(
        cache_path,
        mode="w+",
        dtype=np.float16,
        shape=(count, 2, IMAGE_SIZE, IMAGE_SIZE),
    )

    for start in range(0, count, 256):
        end = min(start + 256, count)

        # Explicit float32 conversion prevents Double/Float errors.
        xb = np.asarray(X_raw[start:end], dtype=np.float32)
        xb = (xb - lead_mean[None, :, None]) / lead_std[None, :, None]
        xb = np.asarray(xb, dtype=np.float32)

        xb = torch.from_numpy(xb)

        lead_specs = []

        for lead in range(2):
            spec = torch.stft(
                xb[:, lead, :],
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
                win_length=N_FFT,
                window=window,
                center=False,
                return_complex=True,
            ).abs()

            lead_specs.append(torch.log1p(spec))

        specs = torch.stack(lead_specs, dim=1)

        specs = F.interpolate(
            specs,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        output[start:end] = specs.numpy().astype(np.float16)

        if start == 0 or end % 8192 < 256:
            print(f"{name}: {end}/{count} spectrograms")

    output.flush()
    del output

    return np.load(cache_path, mmap_mode="r")


start_preprocessing = perf_counter()

train_spec = build_spectrogram_cache("train", X_train_raw)
val_spec = build_spectrogram_cache("validation", X_val_raw)
test_spec = build_spectrogram_cache("test", X_test_raw)


# ============================================================
# Calculate STFT normalization from TRAINING data only
# ============================================================

feature_sum = np.zeros(2, dtype=np.float64)
feature_sq_sum = np.zeros(2, dtype=np.float64)
feature_count = 0

for start in range(0, len(train_spec), 256):
    chunk = np.asarray(
        train_spec[start:start + 256],
        dtype=np.float32,
    )

    feature_sum += chunk.sum(axis=(0, 2, 3), dtype=np.float64)
    feature_sq_sum += np.square(
        chunk.astype(np.float64)
    ).sum(axis=(0, 2, 3))

    feature_count += (
        chunk.shape[0] * IMAGE_SIZE * IMAGE_SIZE
    )

feature_mean = (feature_sum / feature_count).astype(np.float32)

feature_var = np.maximum(
    feature_sq_sum / feature_count
    - feature_mean.astype(np.float64) ** 2,
    1e-8,
)

feature_std = np.sqrt(feature_var).astype(np.float32)

print("Spectrogram means:", feature_mean.tolist())
print("Spectrogram stds:", feature_std.tolist())

# Release cache handles before training.
del train_spec, val_spec, test_spec, X_train_raw, X_val_raw, X_test_raw

preprocessing = {
    "lead_mean": lead_mean.tolist(),
    "lead_std": lead_std.tolist(),
    "spectrogram_mean": feature_mean.tolist(),
    "spectrogram_std": feature_std.tolist(),
    "n_fft": N_FFT,
    "hop_length": HOP_LENGTH,
    "image_size": IMAGE_SIZE,
    "center": False,
    "sampling_rate": 360,
    "window_samples": 324,
    "leads": ["MLII", "V1"],
    "class_mapping": {"N": 0, "S": 1, "V": 2},
}

(MODEL_DIR / "preprocessing.json").write_text(
    json.dumps(preprocessing, indent=2),
    encoding="utf-8",
)


# ============================================================
# Dataset
# IMPORTANT: normalized tensors are always float32.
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

        self.mean = feature_mean.astype(np.float32).reshape(
            2, 1, 1
        )

        self.std = np.maximum(
            feature_std.astype(np.float32), 1e-6
        ).reshape(2, 1, 1)

        assert len(self.X) == len(self.y), (
            f"{name}: spectrogram/label count mismatch"
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = np.array(self.X[idx], dtype=np.float32, copy=True)

        # Keep normalization arithmetic in float32.
        x = (x - self.mean) / self.std
        x = np.asarray(x, dtype=np.float32)

        return torch.from_numpy(x), self.y[idx]


train_ds = SpectrogramDataset("train", y_train)
val_ds = SpectrogramDataset("validation", y_val)
test_ds = SpectrogramDataset("test", y_test)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# ============================================================
# 2D CNN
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
            nn.Linear(64, 3),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = CNN2D().to(DEVICE)

params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

counts = np.bincount(y_train, minlength=3).astype(np.float32)

weights = np.sqrt(
    len(y_train) / (3.0 * np.maximum(counts, 1))
).astype(np.float32)

criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE,
    )
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2,
)

print("\nDevice:", DEVICE)
print("Trainable parameters:", params)
print("Training class weights:", weights.tolist())


# ============================================================
# Training and validation
# ============================================================

def evaluate(loader):
    model.eval()

    truths = []
    predictions = []
    loss_sum = 0.0
    total = 0

    with torch.inference_mode():
        for xb, yb in loader:
            # Explicit conversion fixes Double vs Float mismatch.
            xb = xb.to(device=DEVICE, dtype=torch.float32)
            yb = yb.to(device=DEVICE, dtype=torch.long)

            logits = model(xb)
            loss = criterion(logits, yb)

            loss_sum += loss.item() * len(yb)
            total += len(yb)

            truths.extend(yb.cpu().numpy().tolist())
            predictions.extend(
                logits.argmax(dim=1).cpu().numpy().tolist()
            )

    return (
        np.asarray(truths),
        np.asarray(predictions),
        loss_sum / max(total, 1),
    )


best_f1 = -1.0
best_epoch = 0
best_state = None
wait = 0
history = []

training_start = perf_counter()

for epoch in range(1, MAX_EPOCHS + 1):
    epoch_start = perf_counter()

    model.train()
    train_loss_sum = 0.0
    train_total = 0

    for xb, yb in train_loader:
        xb = xb.to(device=DEVICE, dtype=torch.float32)
        yb = yb.to(device=DEVICE, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)

        logits = model(xb)
        loss = criterion(logits, yb)

        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item() * len(yb)
        train_total += len(yb)

    train_loss = train_loss_sum / max(train_total, 1)

    val_true, val_pred, val_loss = evaluate(val_loader)

    val_f1 = f1_score(
        val_true,
        val_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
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
        "epoch_seconds": float(perf_counter() - epoch_start),
    })

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"train loss={train_loss:.4f} | "
        f"val loss={val_loss:.4f} | "
        f"val Macro-F1={val_f1:.4f} | "
        f"val accuracy={val_acc:.4f} | "
        f"time={perf_counter() - epoch_start:.1f}s"
    )

    if val_f1 > best_f1:
        best_f1 = float(val_f1)
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        wait = 0

        torch.save(
            best_state,
            MODEL_DIR / "best_model.pt",
        )
    else:
        wait += 1

    if wait >= PATIENCE:
        print("Early stopping.")
        break

if best_state is None:
    raise RuntimeError("Training did not produce a valid checkpoint.")

training_seconds = perf_counter() - training_start


# ============================================================
# Final held-out test evaluation: run once
# ============================================================

model.load_state_dict(
    torch.load(
        MODEL_DIR / "best_model.pt",
        map_location=DEVICE,
        weights_only=True,
    )
)
model.eval()

test_true = []
test_pred = []
inference_seconds = 0.0
inference_count = 0

with torch.inference_mode():
    for xb, yb in test_loader:
        xb = xb.to(device=DEVICE, dtype=torch.float32)

        start = perf_counter()
        logits = model(xb)
        inference_seconds += perf_counter() - start

        inference_count += len(yb)
        test_true.extend(yb.numpy().tolist())
        test_pred.extend(
            logits.argmax(dim=1).cpu().numpy().tolist()
        )

test_true = np.asarray(test_true)
test_pred = np.asarray(test_pred)

labels = [0, 1, 2]
class_names = ["N", "S", "V"]

cm = confusion_matrix(
    test_true,
    test_pred,
    labels=labels,
)

report = classification_report(
    test_true,
    test_pred,
    labels=labels,
    target_names=class_names,
    output_dict=True,
    zero_division=0,
)

per_class_sensitivity = recall_score(
    test_true,
    test_pred,
    labels=labels,
    average=None,
    zero_division=0,
)

checkpoint_path = MODEL_DIR / "best_model.pt"

metrics = {
    "model": "2D CNN with two-lead STFT spectrograms",
    "experiment": "custom record-wise 30-development-record/8-test-record split",
    "seed": SEED,
    "device": str(DEVICE),
    "input_size": [2, IMAGE_SIZE, IMAGE_SIZE],
    "parameters": int(params),
    "best_epoch": int(best_epoch),
    "best_validation_macro_f1": float(best_f1),
    "test_samples": int(len(test_true)),
    "test_accuracy": float(
        accuracy_score(test_true, test_pred)
    ),
    "test_macro_f1": float(
        f1_score(
            test_true,
            test_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        )
    ),
    "test_sensitivity": {
        name: float(value)
        for name, value in zip(class_names, per_class_sensitivity)
    },
    "test_confusion_matrix": cm.tolist(),
    "test_classification_report": report,
    "cnn_inference_ms_per_beat": float(
        1000.0 * inference_seconds / max(inference_count, 1)
    ),
    "transform_included_in_latency": False,
    "checkpoint_size_mb": float(
        checkpoint_path.stat().st_size / (1024 ** 2)
    ),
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
    json.dumps(history, indent=2),
    encoding="utf-8",
)

(RESULT_DIR / "test_metrics.json").write_text(
    json.dumps(metrics, indent=2),
    encoding="utf-8",
)

print("\n" + "=" * 60)
print("FINAL HELD-OUT TEST RESULTS")
print("=" * 60)
print("Best epoch:", best_epoch)
print("Best validation Macro-F1:", round(best_f1, 4))
print("Test samples:", len(test_true))
print("Test accuracy:", round(metrics["test_accuracy"], 4))
print("Test Macro-F1:", round(metrics["test_macro_f1"], 4))
print("Sensitivity N/S/V:", {
    name: round(float(value), 4)
    for name, value in zip(class_names, per_class_sensitivity)
})
print("\nConfusion matrix (rows=true N/S/V):")
print(cm)
print("\nClassification report:")
print(classification_report(
    test_true,
    test_pred,
    labels=labels,
    target_names=class_names,
    zero_division=0,
))
print("Trainable parameters:", params)
print(
    "CNN-only inference (ms/beat):",
    round(metrics["cnn_inference_ms_per_beat"], 4),
)
print("Checkpoint size (MB):", round(metrics["checkpoint_size_mb"], 3))
print("Training time (seconds):", round(training_seconds, 2))
print("Model:", MODEL_DIR / "best_model.pt")
print("Results:", RESULT_DIR)
