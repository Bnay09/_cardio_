
from pathlib import Path
import copy
import runpy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix,
)

from config import (
    DEVICE, BATCH_SIZE, MAX_EPOCHS, EARLY_STOPPING_PATIENCE,
    LEARNING_RATE, WEIGHT_DECAY, SEED,
    DATASET_OUTPUT_DIR, CHECKPOINT_DIR, RESULTS_DIR,
    create_output_directories, set_seed,
)

ROOT = Path(__file__).resolve().parents[1]


def load_data(filename):
    data = np.load(DATASET_OUTPUT_DIR / filename)
    return data["X"].astype(np.float32), data["y"].astype(np.int64)


def get_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, predictions),
        "macro_f1": f1_score(
            y_true, predictions, average="macro", zero_division=0
        ),
        "abnormal_precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "abnormal_sensitivity": recall_score(
            y_true, predictions, zero_division=0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    create_output_directories()
    set_seed(SEED)

    print("Device:", DEVICE)
    print("Loading training and validation datasets...")

    X_train, y_train = load_data("train_binary_n5000.npz")
    X_val, y_val = load_data("validation_binary.npz")

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Training labels [N, abnormal]:",
          np.bincount(y_train, minlength=2))
    print("Validation labels [N, abnormal]:",
          np.bincount(y_val, minlength=2))

    # Normalize using training data only.
    mean = float(X_train.mean())
    std = float(X_train.std())
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    X_train = torch.from_numpy(X_train[:, None, :])
    X_val = torch.from_numpy(X_val[:, None, :])
    y_train_t = torch.from_numpy(y_train)
    y_val_t = torch.from_numpy(y_val)

    train_dataset = TensorDataset(X_train, y_train_t)

    # Inverse-frequency weights: each class has equal expected
    # sampling probability, while the original dataset is unchanged.
    class_counts = np.bincount(y_train, minlength=2)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[y_train]

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(y_train),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val_t),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Reuse the exact ResNet18 architecture from experiment 22.
    namespace = runpy.run_path(
        str(ROOT / "experiments" / "22_binary_resnet18.py")
    )
    ResNet18_1D = namespace["ResNet18_1D"]

    model = ResNet18_1D(width_multiplier=0.5).to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    patience = 0
    history = []

    print("\nTraining with weighted random sampling...")

    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        seen = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * len(yb)
            seen += len(yb)

        model.eval()
        true, predicted, abnormal_prob = [], [], []
        val_loss_sum = 0.0
        val_seen = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                loss = criterion(logits, yb)
                probs = torch.softmax(logits, dim=1)[:, 1]

                val_loss_sum += loss.item() * len(yb)
                val_seen += len(yb)
                true.extend(yb.cpu().numpy())
                predicted.extend((probs >= 0.5).cpu().numpy())
                abnormal_prob.extend(probs.cpu().numpy())

        val_macro_f1 = f1_score(
            true, predicted, average="macro", zero_division=0
        )
        train_loss = loss_sum / seen
        val_loss = val_loss_sum / val_seen

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1_at_050": val_macro_f1,
            "val_accuracy_at_050": accuracy_score(true, predicted),
        })

        elapsed = time.perf_counter() - start
        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val macro-F1@0.50: {val_macro_f1:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1

        if patience >= EARLY_STOPPING_PATIENCE:
            print("Early stopping triggered.")
            break

    if best_state is None:
        raise RuntimeError("No best checkpoint was produced.")

    checkpoint_path = (
        CHECKPOINT_DIR / "binary_resnet18_1d_weighted_best.pt"
    )
    torch.save({
        "model_state_dict": best_state,
        "width_multiplier": 0.5,
        "normalization_mean": mean,
        "normalization_std": std,
        "best_epoch": best_epoch,
        "best_validation_macro_f1_at_050": best_f1,
        "seed": SEED,
        "sampling": "WeightedRandomSampler",
    }, checkpoint_path)

    # Evaluate the selected checkpoint on validation data only.
    model.load_state_dict(best_state)
    model.eval()
    probabilities = []

    with torch.no_grad():
        for xb, _ in val_loader:
            logits = model(xb.to(DEVICE))
            probabilities.extend(
                torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            )

    probabilities = np.asarray(probabilities)
    default = get_metrics(y_val, probabilities, 0.50)

    threshold_results = [
        get_metrics(y_val, probabilities, t)
        for t in np.arange(0.30, 0.801, 0.01)
    ]
    best_threshold = max(
        threshold_results, key=lambda row: row["macro_f1"]
    )

    print("\nBest epoch:", best_epoch)
    print("\n--- Weighted sampling at threshold 0.50 ---")
    for key, value in default.items():
        print(f"{key}: {value}")

    print("\n--- Best validation threshold ---")
    for key, value in best_threshold.items():
        print(f"{key}: {value}")

    print("\nConfusion matrix at threshold 0.50:")
    print(confusion_matrix(
        y_val, probabilities >= 0.50, labels=[0, 1]
    ))

    history_path = (
        RESULTS_DIR / "binary_resnet18_weighted_history.csv"
    )
    pd.DataFrame(history).to_csv(history_path, index=False)

    comparison_path = (
        RESULTS_DIR / "binary_resnet18_weighted_thresholds.csv"
    )
    pd.DataFrame(threshold_results).to_csv(
        comparison_path, index=False
    )

    print("\nCheckpoint:", checkpoint_path)
    print("History:", history_path)
    print("Threshold results:", comparison_path)
    print("Test set was not loaded.")


if __name__ == "__main__":
    main()
