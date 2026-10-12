from pathlib import Path
import copy, json, random, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    confusion_matrix, classification_report
)

SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 30
PATIENCE = 6
LR = 1e-3
WEIGHT_DECAY = 1e-4

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "outputs/datasets/binary_2lead_v1"
STFT_DIR = ROOT / "outputs/datasets/stft32_mlii_v1"
OUT_DIR = ROOT / "outputs/models/binary_2dcnn_stft_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cpu")

def load_labels(split):
    with np.load(DATA_DIR / f"{split}.npz") as d:
        return d["y"].astype(np.int64)

class SpectrogramDataset(Dataset):
    def __init__(self, split):
        self.X = np.load(STFT_DIR / f"{split}.npy", mmap_mode="r")
        self.y = torch.from_numpy(load_labels(split).copy())
        assert len(self.X) == len(self.y), f"{split}: sample mismatch"

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.from_numpy(np.array(self.X[idx], dtype=np.float32))
        return x, self.y[idx]

train_ds = SpectrogramDataset("train")
val_ds = SpectrogramDataset("validation")
test_ds = SpectrogramDataset("test")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=0)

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
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = CNN2D().to(DEVICE)
params = sum(p.numel() for p in model.parameters() if p.requires_grad)

counts = np.bincount(train_ds.y.numpy(), minlength=2).astype(np.float32)
weights = np.sqrt(len(train_ds) / (2.0 * counts))
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE)
)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
)

def evaluate(loader, with_loss=False):
    model.eval()
    truths, preds = [], []
    loss_sum, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            if with_loss:
                loss_sum += criterion(logits, yb).item() * len(yb)
                n += len(yb)
            preds.extend(logits.argmax(1).cpu().numpy())
            truths.extend(yb.cpu().numpy())
    loss = loss_sum / max(n, 1) if with_loss else None
    return np.asarray(truths), np.asarray(preds), loss

print("Device:", DEVICE)
print("Train/validation/test:", len(train_ds), len(val_ds), len(test_ds))
print("Train labels [N, S+V]:", counts.astype(int).tolist())
print("Class weights:", weights.tolist())
print("Trainable parameters:", params)

best_f1, best_epoch, wait = -1.0, 0, 0
history = []
start_all = time.perf_counter()

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    loss_sum, n = 0.0, 0
    start = time.perf_counter()

    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(yb)
        n += len(yb)

    train_loss = loss_sum / max(n, 1)
    _, val_pred, val_loss = evaluate(val_loader, with_loss=True)
    val_true = val_ds.y.numpy()
    val_f1 = f1_score(val_true, val_pred, average="macro", zero_division=0)
    val_acc = accuracy_score(val_true, val_pred)

    history.append({
        "epoch": epoch, "train_loss": train_loss,
        "val_loss": val_loss, "val_macro_f1": val_f1,
        "val_accuracy": val_acc
    })
    print(
        f"Epoch {epoch:02d} | train loss={train_loss:.4f} | "
        f"val loss={val_loss:.4f} | val Macro-F1={val_f1:.4f} | "
        f"val accuracy={val_acc:.4f} | "
        f"{time.perf_counter()-start:.1f}s"
    )

    if val_f1 > best_f1:
        best_f1, best_epoch, wait = val_f1, epoch, 0
        torch.save(model.state_dict(), OUT_DIR / "best_model.pt")
    else:
        wait += 1
    if wait >= PATIENCE:
        print("Early stopping.")
        break

# Load the validation-selected checkpoint, then evaluate test once.
model.load_state_dict(torch.load(
    OUT_DIR / "best_model.pt", map_location=DEVICE, weights_only=True
))
test_true, test_pred, _ = evaluate(test_loader)

report = classification_report(
    test_true, test_pred, labels=[0, 1],
    target_names=["Normal (N)", "Abnormal (S+V)"],
    output_dict=True, zero_division=0
)
metrics = {
    "model": "Binary 2D CNN with two-lead STFT",
    "seed": SEED,
    "parameters": params,
    "best_epoch": best_epoch,
    "best_validation_macro_f1": best_f1,
    "test_accuracy": accuracy_score(test_true, test_pred),
    "test_macro_f1": f1_score(test_true, test_pred, average="macro",
                              zero_division=0),
    "test_abnormal_sensitivity": recall_score(
        test_true, test_pred, pos_label=1, zero_division=0
    ),
    "test_confusion_matrix": confusion_matrix(
        test_true, test_pred, labels=[0, 1]
    ).tolist(),
    "test_classification_report": report,
    "parameters": params,
    "checkpoint_size_mb": (OUT_DIR / "best_model.pt").stat().st_size / 1024**2,
    "training_seconds": time.perf_counter() - start_all,
    "class_weights": weights.tolist(),
}
(OUT_DIR / "history.json").write_text(json.dumps(history, indent=2))
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

print("\nFINAL TEST RESULTS")
print(classification_report(
    test_true, test_pred, labels=[0, 1],
    target_names=["Normal (N)", "Abnormal (S+V)"], zero_division=0
))
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(np.array(metrics["test_confusion_matrix"]))
print("Test accuracy:", round(metrics["test_accuracy"], 4))
print("Test Macro-F1:", round(metrics["test_macro_f1"], 4))
print("Abnormal sensitivity:", round(metrics["test_abnormal_sensitivity"], 4))
print("Best epoch:", best_epoch)
print("Checkpoint size MB:", round(metrics["checkpoint_size_mb"], 3))
print("Saved results:", OUT_DIR)
