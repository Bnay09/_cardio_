
from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "outputs" / "datasets"
CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
RESULT_DIR = ROOT / "outputs" / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 50
PATIENCE = 8
LR = 1e-3
WEIGHT_DECAY = 1e-4
DEVICE = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

# 1. Load training and validation data only
train = np.load(DATA_DIR / "train_binary_smote_final.npz")
val = np.load(DATA_DIR / "validation_binary.npz")

X_train = train["X"].astype(np.float32)
y_train = train["y"].astype(np.int64)
X_val = val["X"].astype(np.float32)
y_val = val["y"].astype(np.int64)

print("Device:", DEVICE)
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Training labels [N, Abnormal]:",
      np.bincount(y_train, minlength=2))
print("Validation labels [N, Abnormal]:",
      np.bincount(y_val, minlength=2))

# Normalize using training data only
mean = float(X_train.mean())
std = float(X_train.std())
if std == 0:
    raise ValueError("Training standard deviation is zero.")

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std

# Reshape to (samples, channels, height, width)
# The waveform becomes a 1 x 324 array.
X_train = torch.from_numpy(X_train[:, None, None, :])
X_val = torch.from_numpy(X_val[:, None, None, :])
y_train = torch.from_numpy(y_train)
y_val_tensor = torch.from_numpy(y_val)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)
val_loader = DataLoader(
    TensorDataset(X_val, y_val_tensor),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

# 2. 2D CNN
class BinaryCNN2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 7), padding=(0, 3)),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),

            nn.Conv2d(16, 32, kernel_size=(1, 5), padding=(0, 2)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),

            nn.Conv2d(32, 64, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = BinaryCNN2D().to(DEVICE)
print("Trainable parameters:",
      sum(p.numel() for p in model.parameters()
          if p.requires_grad))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

# 3. Train with early stopping on validation macro-F1
best_f1 = -1.0
best_epoch = 0
best_state = None
wait = 0
history = []

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total_loss = 0.0

    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(yb)

    train_loss = total_loss / len(train_loader.dataset)

    model.eval()
    val_loss_sum = 0.0
    predictions = []

    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            loss = criterion(logits, yb)
            val_loss_sum += loss.item() * len(yb)
            predictions.extend(logits.argmax(dim=1).cpu().numpy())

    val_loss = val_loss_sum / len(val_loader.dataset)
    val_f1 = f1_score(y_val, predictions, average="macro")
    val_acc = accuracy_score(y_val, predictions)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_macro_f1": val_f1,
        "val_accuracy": val_acc,
    })

    print(
        f"Epoch {epoch:02d} | Train loss {train_loss:.4f} | "
        f"Val loss {val_loss:.4f} | Macro-F1 {val_f1:.4f} | "
        f"Accuracy {val_acc:.4f}"
    )

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1

    if wait >= PATIENCE:
        print("Early stopping.")
        break

# 4. Save best checkpoint and history
model.load_state_dict(best_state)

checkpoint_path = CHECKPOINT_DIR / "binary_2dcnn_best.pt"
torch.save({
    "model_state_dict": best_state,
    "mean": mean,
    "std": std,
    "best_epoch": best_epoch,
    "best_val_macro_f1": best_f1,
}, checkpoint_path)

history_path = RESULT_DIR / "binary_2dcnn_history.csv"
pd.DataFrame(history).to_csv(history_path, index=False)

# 5. Best-checkpoint validation metrics at threshold 0.50
model.eval()
predictions = []

with torch.no_grad():
    for xb, _ in val_loader:
        logits = model(xb.to(DEVICE))
        predictions.extend(logits.argmax(dim=1).cpu().numpy())

predictions = np.asarray(predictions)
cm = confusion_matrix(y_val, predictions, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

print("\nBest epoch:", best_epoch)
print("Best validation macro-F1:", round(best_f1, 4))
print("Validation accuracy:",
      round(accuracy_score(y_val, predictions), 4))
print("Abnormal sensitivity:", round(tp / (tp + fn), 4))
print("Normal specificity:", round(tn / (tn + fp), 4))
print("Confusion matrix [Normal, Abnormal]:\n", cm)
print(classification_report(
    y_val, predictions,
    labels=[0, 1],
    target_names=["Normal", "Abnormal"],
    zero_division=0,
))

print("Checkpoint:", checkpoint_path)
print("History:", history_path)
print("Test dataset was not loaded or used.")

