
import copy
import time
from pathlib import Path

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

from config import (
    DEVICE,
    BATCH_SIZE,
    MAX_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    SEED,
    DATASET_OUTPUT_DIR,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    create_output_directories,
    set_seed,
)


# --------------------------------------------------
# 1. ResNet18 adapted for 1D ECG
# --------------------------------------------------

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
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)

        return out


class ResNet18_1D(nn.Module):
    def __init__(self, width_multiplier=0.5, num_classes=2):
        super().__init__()

        base = int(64 * width_multiplier)
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8

        self.in_channels = c1

        self.stem = nn.Sequential(
            nn.Conv1d(
                1, c1, kernel_size=7, stride=2,
                padding=3, bias=False
            ),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self.make_layer(c1, 2, stride=1)
        self.layer2 = self.make_layer(c2, 2, stride=2)
        self.layer3 = self.make_layer(c3, 2, stride=2)
        self.layer4 = self.make_layer(c4, 2, stride=2)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(c4, num_classes)

    def make_layer(self, out_channels, blocks, stride):
        layers = [
            BasicBlock1D(self.in_channels, out_channels, stride)
        ]
        self.in_channels = out_channels

        for _ in range(1, blocks):
            layers.append(
                BasicBlock1D(self.in_channels, out_channels)
            )

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


# --------------------------------------------------
# 2. Load data and normalize using training data only
# --------------------------------------------------

def load_dataset(filename):
    path = DATASET_OUTPUT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = np.load(path)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)

    return X, y


def main():
    create_output_directories()
    set_seed(SEED)

    print("Device:", DEVICE)
    print("Loading binary ECG datasets...")

    X_train, y_train = load_dataset("train_binary_smote_final.npz")
    X_val, y_val = load_dataset("validation_binary.npz")

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Training labels:", np.bincount(y_train, minlength=2))
    print("Validation labels:", np.bincount(y_val, minlength=2))

    # Estimate normalization statistics from training data only.
    mean = float(X_train.mean())
    std = float(X_train.std())

    if std < 1e-8:
        raise ValueError("Training ECG standard deviation is too small.")

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    # Conv1d expects [samples, channels, time].
    X_train = torch.from_numpy(X_train[:, None, :])
    X_val = torch.from_numpy(X_val[:, None, :])
    y_train = torch.from_numpy(y_train)
    y_val = torch.from_numpy(y_val)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Width 0.5 reduces CPU computation for the initial experiment.
    model = ResNet18_1D(width_multiplier=0.5).to(DEVICE)

    params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Total parameters: {params:,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    patience_counter = 0
    history = []

    # --------------------------------------------------
    # 3. Train and select using validation macro-F1
    # --------------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):
        start_time = time.perf_counter()

        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * len(yb)
            train_count += len(yb)

        model.eval()
        val_true = []
        val_pred = []
        val_loss_sum = 0.0
        val_count = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)

                logits = model(xb)
                loss = criterion(logits, yb)
                predictions = logits.argmax(dim=1)

                val_loss_sum += loss.item() * len(yb)
                val_count += len(yb)
                val_true.extend(yb.cpu().numpy())
                val_pred.extend(predictions.cpu().numpy())

        val_macro_f1 = f1_score(
            val_true, val_pred, average="macro", zero_division=0
        )
        val_accuracy = accuracy_score(val_true, val_pred)

        train_loss = train_loss_sum / train_count
        val_loss = val_loss_sum / val_count
        elapsed = time.perf_counter() - start_time

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_macro_f1,
            "epoch_seconds": elapsed,
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val accuracy: {val_accuracy:.4f} | "
            f"Val macro-F1: {val_macro_f1:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("Early stopping triggered.")
            break

    # --------------------------------------------------
    # 4. Save best model and validation results
    # --------------------------------------------------

    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    checkpoint_path = CHECKPOINT_DIR / "binary_resnet18_1d_best.pt"

    torch.save({
        "model_state_dict": best_state,
        "width_multiplier": 0.5,
        "normalization_mean": mean,
        "normalization_std": std,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "seed": SEED,
    }, checkpoint_path)

    val_true = []
    val_pred = []

    with torch.no_grad():
        for xb, yb in val_loader:
            logits = model(xb.to(DEVICE))
            val_pred.extend(logits.argmax(dim=1).cpu().numpy())
            val_true.extend(yb.numpy())

    print("\nBest epoch:", best_epoch)
    print(f"Best validation macro-F1: {best_f1:.4f}")
    print(f"Validation accuracy: {accuracy_score(val_true, val_pred):.4f}")
    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(val_true, val_pred, labels=[0, 1]))
    print("\nValidation classification report:")
    print(classification_report(
        val_true,
        val_pred,
        labels=[0, 1],
        target_names=["Normal (N)", "Abnormal (S+V)"],
        zero_division=0,
    ))

    history_path = RESULTS_DIR / "binary_resnet18_1d_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)

    # Report CPU inference time without using the test set.
    sample = X_val[:min(BATCH_SIZE, len(X_val))].to(DEVICE)

    with torch.no_grad():
        for _ in range(3):
            model(sample)

        start = time.perf_counter()
        repeats = 10

        for _ in range(repeats):
            model(sample)

        elapsed = time.perf_counter() - start

    batch_size = len(sample)
    ms_per_beat = elapsed * 1000 / (repeats * batch_size)
    checkpoint_mb = checkpoint_path.stat().st_size / (1024 ** 2)

    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"Checkpoint size: {checkpoint_mb:.2f} MB")
    print(f"CPU inference: {ms_per_beat:.3f} ms/beat")
    print(f"Training history: {history_path}")
    print("\nTraining and validation complete. Test set was not loaded.")


if __name__ == "__main__":
    main()

