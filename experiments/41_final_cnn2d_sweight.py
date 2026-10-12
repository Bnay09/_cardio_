from pathlib import Path
import copy
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, confusion_matrix,
    classification_report
)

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
DATA_DIR = ROOT / "outputs/datasets/resnet18_mlii_v1"
CACHE_DIR = ROOT / "outputs/datasets/stft32_mlii_v1"
OUT_DIR = ROOT / "outputs/models/cnn2d_stft_sweight065_v1"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

def load_split(name):
    with np.load(DATA_DIR / f"{name}_raw.npz") as d:
        return d["X"].astype(np.float32), d["y"].astype(np.int64)

X_train_raw, y_train = load_split("train")
print("Training:", X_train_raw.shape, np.bincount(y_train, minlength=3))

# Compute raw waveform normalization from training data only.
lead_mean = X_train_raw.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
lead_std = X_train_raw.std(axis=(0, 2), dtype=np.float64).astype(np.float32)
lead_std = np.maximum(lead_std, 1e-6)

print("Lead means:", lead_mean.tolist())
print("Lead stds:", lead_std.tolist())

window = torch.hann_window(N_FFT)
model_cache = {}

def build_spectrogram_cache(name, X_raw=None):
    cache_path = CACHE_DIR / f"{name}.npy"

    if cache_path.exists():
        print(f"Using cached spectrograms: {cache_path.name}")
        return np.load(cache_path, mmap_mode="r+")

    if X_raw is None:
        X_raw, _ = load_split(name)

    count = len(X_raw)
    output = np.lib.format.open_memmap(
        cache_path, mode="w+", dtype=np.float16,
        shape=(count, 2, IMAGE_SIZE, IMAGE_SIZE)
    )

    start_time = time.perf_counter()

    for start in range(0, count, 256):
        end = min(start + 256, count)
        xb = (X_raw[start:end] - lead_mean[None, :, None]) / lead_std[None, :, None]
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

        # Shape: batch x 2 leads x frequency x time.
        specs = torch.stack(lead_specs, dim=1)
        specs = F.interpolate(
            specs, size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear", align_corners=False
        )
        output[start:end] = specs.numpy().astype(np.float16)

        if start % 8192 == 0:
            print(f"{name}: {end}/{count}")

    output.flush()
    print(f"Created {name} spectrograms in "
          f"{time.perf_counter() - start_time:.1f}s")
    del output

    return np.load(cache_path, mmap_mode="r+")

# Precompute each split separately to limit RAM use.
train_spec = build_spectrogram_cache("train", X_train_raw)
del X_train_raw

val_spec = build_spectrogram_cache("validation")
test_spec = build_spectrogram_cache("test")

# Compute feature normalization statistics from training spectrograms only.
feature_sum = np.zeros(2, dtype=np.float64)
feature_sq_sum = np.zeros(2, dtype=np.float64)
feature_count = 0

for start in range(0, len(train_spec), 256):
    chunk = np.asarray(train_spec[start:start+256], dtype=np.float32)
    feature_sum += chunk.sum(axis=(0, 2, 3), dtype=np.float64)
    feature_sq_sum += (chunk.astype(np.float64) ** 2).sum(axis=(0, 2, 3))
    feature_count += chunk.shape[0] * IMAGE_SIZE * IMAGE_SIZE

feature_mean = feature_sum / feature_count
feature_var = np.maximum(feature_sq_sum / feature_count - feature_mean**2, 1e-8)
feature_std = np.sqrt(feature_var)

# Normalize cached spectrograms using training-derived statistics.
for name in ["train", "validation", "test"]:
    arr = np.load(CACHE_DIR / f"{name}.npy", mmap_mode="r+")
    for start in range(0, len(arr), 256):
        end = min(start + 256, len(arr))
        chunk = np.asarray(arr[start:end], dtype=np.float32)
        chunk = (chunk - feature_mean[None, :, None, None]) / feature_std[None, :, None, None]
        arr[start:end] = chunk.astype(np.float16)
    arr.flush()
    del arr

del train_spec, val_spec, test_spec

# Store normalization and transform settings for reproducibility.
(CACHE_DIR / "preprocessing.json").write_text(json.dumps({
    "lead_mean": lead_mean.tolist(),
    "lead_std": lead_std.tolist(),
    "feature_mean": feature_mean.tolist(),
    "feature_std": feature_std.tolist(),
    "n_fft": N_FFT,
    "hop_length": HOP_LENGTH,
    "image_size": IMAGE_SIZE,
    "center": False,
}, indent=2), encoding="utf-8")

class SpectrogramDataset(Dataset):
    def __init__(self, name, labels):
        self.X = np.load(CACHE_DIR / f"{name}.npy", mmap_mode="r")
        self.y = torch.from_numpy(labels.copy())

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # Copy avoids read-only memmap issues.
        x = torch.from_numpy(np.array(self.X[idx], dtype=np.float32))
        return x, self.y[idx]

train_ds = SpectrogramDataset("train", y_train)
val_ds = SpectrogramDataset("validation", load_split("validation")[1])
y_test = load_split("test")[1]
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

class CNN2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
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
params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("\nDevice:", DEVICE)
print("Trainable parameters:", params)
print("Training class counts:", np.bincount(y_train, minlength=3).tolist())

# Square-root inverse-frequency weights, using training labels only.
counts = np.bincount(y_train, minlength=3).astype(np.float32)
weights = np.power(len(y_train) / (3.0 * counts), 0.65)
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE)
)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2
)

best_f1 = -1.0
best_epoch = 0
best_state = None
wait = 0
history = []

for epoch in range(1, MAX_EPOCHS + 1):
    epoch_start = time.perf_counter()
    model.train()
    loss_sum = 0.0

    for xb, yb in train_loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb.to(DEVICE))
        loss = criterion(logits, yb.to(DEVICE))
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(yb)

    train_loss = loss_sum / len(train_ds)

    model.eval()
    val_loss_sum = 0.0
    y_true = []
    y_pred = []

    with torch.inference_mode():
        for xb, yb in val_loader:
            logits = model(xb.to(DEVICE))
            loss = criterion(logits, yb.to(DEVICE))
            val_loss_sum += loss.item() * len(yb)
            y_true.extend(yb.numpy().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    val_loss = val_loss_sum / len(val_ds)
    val_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    val_acc = accuracy_score(y_true, y_pred)
    scheduler.step(val_f1)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_macro_f1": val_f1,
        "val_accuracy": val_acc,
        "learning_rate": optimizer.param_groups[0]["lr"],
    })

    print(
        f"Epoch {epoch:02d} | train loss={train_loss:.4f} | "
        f"val loss={val_loss:.4f} | val Macro-F1={val_f1:.4f} | "
        f"val acc={val_acc:.4f} | "
        f"time={time.perf_counter()-epoch_start:.1f}s"
    )

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
        torch.save(best_state, OUT_DIR / "best_model.pt")
    else:
        wait += 1

    if wait >= PATIENCE:
        print("Early stopping.")
        break

if best_state is None:
    raise RuntimeError("No best checkpoint was saved.")

# Reload validation-selected checkpoint and evaluate test only once.
model.load_state_dict(torch.load(
    OUT_DIR / "best_model.pt", map_location=DEVICE, weights_only=True
))
model.eval()

y_true = []
y_pred = []
inference_seconds = 0.0
n_inference = 0

with torch.inference_mode():
    for xb, yb in test_loader:
        t0 = time.perf_counter()
        logits = model(xb.to(DEVICE))
        inference_seconds += time.perf_counter() - t0
        n_inference += len(yb)
        y_true.extend(yb.numpy().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())

cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
report = classification_report(
    y_true, y_pred, labels=[0, 1, 2],
    target_names=["N", "S", "V"], output_dict=True, zero_division=0
)

metrics = {
    "model": "2D CNN with two-lead STFT spectrograms",
    "seed": SEED,
    "input_size": [2, IMAGE_SIZE, IMAGE_SIZE],
    "parameters": params,
    "best_epoch": best_epoch,
    "best_validation_macro_f1": best_f1,
    "test_accuracy": float(accuracy_score(y_true, y_pred)),
    "test_macro_f1": float(f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )),
    "test_confusion_matrix": cm.tolist(),
    "test_classification_report": report,
    "cnn_inference_ms_per_beat": 1000 * inference_seconds / max(n_inference, 1),
    "checkpoint_size_mb": (OUT_DIR / "best_model.pt").stat().st_size / (1024**2),
    "transform_included_in_latency": False,
    "class_weights": weights.tolist(),
}

(OUT_DIR / "history.json").write_text(
    json.dumps(history, indent=2), encoding="utf-8"
)
(OUT_DIR / "test_metrics.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)

print("\nBest epoch:", best_epoch)
print("Best validation Macro-F1:", round(best_f1, 4))
print("Test accuracy:", round(metrics["test_accuracy"], 4))
print("Test Macro-F1:", round(metrics["test_macro_f1"], 4))
print("Test confusion matrix (rows=true N/S/V):")
print(cm)
print("CNN-only inference ms/beat:",
      round(metrics["cnn_inference_ms_per_beat"], 4))
print("Checkpoint size MB:", round(metrics["checkpoint_size_mb"], 3))
print("Saved results in:", OUT_DIR)
