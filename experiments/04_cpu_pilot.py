
"""Two-epoch CPU pilot to verify the N/S/V training pipeline."""

import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from config import DATASET_OUTPUT_DIR

SEED = 42
BATCH_SIZE = 128
EPOCHS = 2
CLASSES = ["N", "S", "V"]
LABEL_TO_ID = {label: i for i, label in enumerate(CLASSES)}


class MLP(nn.Module):
    """Fully connected network with two hidden layers of 1024 units."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(324, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 3),
        )

    def forward(self, x):
        return self.network(x)


def load_nsv(path):
    """Load only N, S and V beats from an NPZ dataset."""
    data = np.load(path, allow_pickle=True)
    labels = data["y"].astype(str)
    keep = np.isin(labels, CLASSES)

    X = data["X"][keep].astype(np.float32)
    y = np.array(
        [LABEL_TO_ID[label] for label in labels[keep]],
        dtype=np.int64,
    )
    return X, y


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    device = torch.device("cpu")

    train_path = DATASET_OUTPUT_DIR / "train_nsv_normal_cap_500.npz"
    val_path = DATASET_OUTPUT_DIR / "validation_raw.npz"

    X_train, y_train = load_nsv(train_path)
    X_val, y_val = load_nsv(val_path)

    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Training or validation dataset is empty.")

    # Fit normalization on training data only.
    mean = float(X_train.mean())
    std = float(X_train.std())

    if std == 0:
        raise ValueError("Training standard deviation is zero.")

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    X_val_tensor = torch.from_numpy(X_val).to(device)

    model = MLP().to(device)

    counts = np.bincount(y_train, minlength=len(CLASSES))
    weights = np.sqrt(len(y_train) / (len(CLASSES) * counts))
    class_weights = torch.tensor(weights, dtype=torch.float32)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print("=" * 60)
    print("CPU PILOT: MLP, N/S/V classification")
    print("=" * 60)
    print("Device:", device)
    print("Training shape:", X_train.shape)
    print(
        "Training class counts:",
        {CLASSES[i]: int(counts[i]) for i in range(len(CLASSES))},
    )
    print("Validation shape:", X_val.shape)
    print(
        "Validation class counts:",
        {
            CLASSES[i]: int(np.sum(y_val == i))
            for i in range(len(CLASSES))
        },
    )
    print(f"Training-only normalization mean: {mean:.6f}")
    print(f"Training-only normalization std:  {std:.6f}")
    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

    start_time = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(yb)

        model.eval()
        with torch.no_grad():
            logits = model(X_val_tensor)
            predictions = logits.argmax(dim=1).cpu().numpy()

        val_accuracy = accuracy_score(y_val, predictions)
        val_macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0,
        )

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"loss={total_loss / len(y_train):.4f} | "
            f"val_accuracy={val_accuracy:.4f} | "
            f"val_macro_f1={val_macro_f1:.4f}"
        )

    elapsed = time.perf_counter() - start_time

    print("\nValidation confusion matrix")
    print("Rows = true class; columns = predicted class")
    print("Class order:", CLASSES)
    print(confusion_matrix(y_val, predictions, labels=[0, 1, 2]))
    print(f"\nPilot training time: {elapsed:.1f} seconds")
    print("PASS: CPU pilot completed.")


if __name__ == "__main__":
    main()