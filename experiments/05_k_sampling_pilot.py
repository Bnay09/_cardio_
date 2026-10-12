
"""Controlled CPU pilot comparing six K-sampling strategies."""

import csv
import random
import time
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import OUTPUT_DIR, SEED

DEVICE = torch.device("cpu")
DATA_DIR = OUTPUT_DIR / "datasets"
RESULTS_DIR = OUTPUT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["N", "S", "V"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

EPOCHS = 5
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_THREADS = 2

TRAIN_FILES = {
    "global_k500": "train_nsv_global_k500.npz",
    "global_k1000": "train_nsv_global_k1000.npz",
    "global_k2000": "train_nsv_global_k2000.npz",
    "per_record_k50": "train_nsv_per_record_k50.npz",
    "per_record_k100": "train_nsv_per_record_k100.npz",
    "no_cap": "train_nsv_no_cap.npz",
}


class MLP(nn.Module):
    """MLP with two hidden layers of 1024 units each."""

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
    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        labels = data["y"].astype(str)

    keep = np.isin(labels, CLASS_NAMES)
    X = X[keep]
    labels = labels[keep]
    y = np.array([CLASS_TO_ID[label] for label in labels], dtype=np.int64)

    return X, y


def calculate_class_weights(y):
    counts = np.bincount(y, minlength=3).astype(np.float32)

    if np.any(counts == 0):
        raise ValueError(f"Training set is missing a class: {counts.tolist()}")

    weights = np.sqrt(counts.sum() / (3.0 * counts))
    return torch.tensor(weights, dtype=torch.float32), counts


def evaluate(model, X_val, y_val):
    model.eval()

    with torch.no_grad():
        logits = model(torch.from_numpy(X_val))
        predictions = logits.argmax(dim=1).numpy()

    macro_f1 = f1_score(
        y_val, predictions,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0,
    )

    accuracy = float(np.mean(predictions == y_val))

    sensitivities = recall_score(
        y_val, predictions,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    matrix = confusion_matrix(y_val, predictions, labels=[0, 1, 2])

    return macro_f1, accuracy, sensitivities, matrix


def run_strategy(strategy, filename, X_val, y_val, mean, std):
    dataset_path = DATA_DIR / filename

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}\n"
            "Check that experiments/03_balance.py completed successfully."
        )

    X_train, y_train = load_nsv(dataset_path)
    counts = Counter(
        {name: int(np.sum(y_train == i)) for i, name in enumerate(CLASS_NAMES)}
    )

    # Use the same training-only reference normalization for all strategies.
    X_train = np.ascontiguousarray((X_train - mean) / std, dtype=np.float32)
    X_val_norm = np.ascontiguousarray((X_val - mean) / std, dtype=np.float32)

    class_weights, _ = calculate_class_weights(y_train)
    class_weights = class_weights.to(DEVICE)

    # Start each strategy with the same random initialization.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    model = MLP().to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(SEED)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=loader_generator,
    )

    best_f1 = -1.0
    best_epoch = 0
    best_accuracy = 0.0
    best_sensitivities = None
    best_matrix = None

    start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(yb)
            total_samples += len(yb)

        val_f1, val_accuracy, sensitivities, matrix = evaluate(
            model, X_val_norm, y_val
        )

        mean_loss = total_loss / max(total_samples, 1)

        print(
            f"  Epoch {epoch}/{EPOCHS} | "
            f"loss={mean_loss:.4f} | "
            f"val_accuracy={val_accuracy:.4f} | "
            f"val_macro_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_accuracy = val_accuracy
            best_sensitivities = sensitivities.copy()
            best_matrix = matrix.copy()

    elapsed = time.perf_counter() - start

    result = {
        "strategy": strategy,
        "file": filename,
        "train_samples": len(y_train),
        "N_train": counts["N"],
        "S_train": counts["S"],
        "V_train": counts["V"],
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_accuracy": best_accuracy,
        "N_sensitivity": float(best_sensitivities[0]),
        "S_sensitivity": float(best_sensitivities[1]),
        "V_sensitivity": float(best_sensitivities[2]),
        "training_seconds": elapsed,
        "confusion_matrix": np.array2string(
            best_matrix, separator=","
        ),
    }

    print(f"  Best epoch: {best_epoch}")
    print(f"  Best validation Macro-F1: {best_f1:.4f}")
    print(f"  Best validation accuracy: {best_accuracy:.4f}")
    print("  Confusion matrix (rows=true, columns=predicted):")
    print(best_matrix)
    print(
        "  Sensitivity | "
        f"N={best_sensitivities[0]:.4f}, "
        f"S={best_sensitivities[1]:.4f}, "
        f"V={best_sensitivities[2]:.4f}"
    )
    print(f"  Training time: {elapsed:.1f} seconds")

    return result


def main():
    torch.set_num_threads(NUM_THREADS)

    validation_path = DATA_DIR / "validation_raw.npz"
    reference_path = DATA_DIR / TRAIN_FILES["no_cap"]

    if not validation_path.exists():
        raise FileNotFoundError(f"Missing validation data: {validation_path}")

    if not reference_path.exists():
        raise FileNotFoundError(f"Missing normalization reference: {reference_path}")

    X_val, y_val = load_nsv(validation_path)
    X_reference, _ = load_nsv(reference_path)

    # Fixed normalization statistics from training data only.
    mean = float(X_reference.mean())
    std = float(X_reference.std())

    if std == 0:
        raise ValueError("Training standard deviation is zero.")

    print("=" * 65)
    print("K-SAMPLING PILOT: TWO-HIDDEN-LAYER MLP")
    print(f"Device: {DEVICE}")
    print(f"Epochs per strategy: {EPOCHS}")
    print(f"Validation samples: {len(y_val)}")
    print(f"Normalization mean={mean:.6f}, std={std:.6f}")
    print("Class order: N, S, V")
    print("=" * 65)

    results = []

    for strategy, filename in TRAIN_FILES.items():
        print(f"\n[{strategy}]")

        result = run_strategy(
            strategy,
            filename,
            X_val,
            y_val,
            mean,
            std,
        )
        results.append(result)

    results.sort(
        key=lambda row: row["best_val_macro_f1"],
        reverse=True,
    )

    output_csv = RESULTS_DIR / "k_sampling_pilot.csv"

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 65)
    print("PILOT RANKING — validation Macro-F1")

    for rank, row in enumerate(results, start=1):
        print(
            f"{rank}. {row['strategy']}: "
            f"Macro-F1={row['best_val_macro_f1']:.4f}, "
            f"N/S/V sensitivity="
            f"{row['N_sensitivity']:.3f}/"
            f"{row['S_sensitivity']:.3f}/"
            f"{row['V_sensitivity']:.3f}, "
            f"best_epoch={row['best_epoch']}"
        )

    print(f"\nResults saved to: {output_csv}")
    print("PASS: all six K-sampling pilot runs completed.")


if __name__ == "__main__":
    main()

