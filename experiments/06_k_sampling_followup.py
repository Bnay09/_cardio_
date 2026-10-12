
"""Follow-up comparison: no cap vs global K=1000."""

import csv
import copy
import random
import time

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

BATCH_SIZE = 128
MAX_EPOCHS = 30
PATIENCE = 6
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_THREADS = 2

STRATEGIES = {
    "no_cap": "train_nsv_no_cap.npz",
    "global_k1000": "train_nsv_global_k1000.npz",
}


class MLP(nn.Module):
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


def get_weights(y):
    counts = np.bincount(y, minlength=3).astype(np.float32)

    if np.any(counts == 0):
        raise ValueError(f"Missing training class: {counts.tolist()}")

    weights = np.sqrt(counts.sum() / (3.0 * counts))
    return torch.tensor(weights, dtype=torch.float32), counts


def evaluate(model, X, y):
    model.eval()

    with torch.no_grad():
        predictions = model(torch.from_numpy(X)).argmax(dim=1).numpy()

    macro_f1 = f1_score(
        y, predictions, labels=[0, 1, 2],
        average="macro", zero_division=0
    )
    accuracy = float(np.mean(predictions == y))
    sensitivity = recall_score(
        y, predictions, labels=[0, 1, 2],
        average=None, zero_division=0
    )
    matrix = confusion_matrix(y, predictions, labels=[0, 1, 2])

    return macro_f1, accuracy, sensitivity, matrix


def run_strategy(name, filename, X_val, y_val, mean, std):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    X_train, y_train = load_nsv(path)

    X_train = np.ascontiguousarray((X_train - mean) / std)
    X_val_norm = np.ascontiguousarray((X_val - mean) / std)

    weights, counts = get_weights(y_train)
    weights = weights.to(DEVICE)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(NUM_THREADS)

    model = MLP().to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)

    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    best_metrics = None
    epochs_without_improvement = 0
    start = time.perf_counter()

    print(f"\n{'=' * 60}")
    print(f"Strategy: {name}")
    print(f"Training samples: {len(y_train)}")
    print(f"Training class counts N/S/V: {counts.astype(int).tolist()}")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb.to(DEVICE))
            loss = criterion(logits, yb.to(DEVICE))
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(yb)
            total_samples += len(yb)

        metrics = evaluate(model, X_val_norm, y_val)
        val_f1, val_accuracy, sensitivity, _ = metrics
        mean_loss = total_loss / max(total_samples, 1)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"loss={mean_loss:.4f} | "
            f"val_macro_f1={val_f1:.4f} | "
            f"val_accuracy={val_accuracy:.4f} | "
            f"S_sensitivity={sensitivity[1]:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = metrics
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping after epoch {epoch}.")
            break

    elapsed = time.perf_counter() - start

    # Evaluate the best validation checkpoint, not the final epoch.
    model.load_state_dict(best_state)
    _, accuracy, sensitivity, matrix = evaluate(
        model, X_val_norm, y_val
    )

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation Macro-F1: {best_f1:.4f}")
    print(f"Best validation accuracy: {accuracy:.4f}")
    print("Best confusion matrix (rows=true, columns=predicted):")
    print(matrix)
    print(
        "Sensitivity N/S/V: "
        f"{sensitivity[0]:.4f}/"
        f"{sensitivity[1]:.4f}/"
        f"{sensitivity[2]:.4f}"
    )
    print(f"Training time: {elapsed:.1f} seconds")

    checkpoint_path = (
        RESULTS_DIR / f"followup_{name}_best.pt"
    )
    torch.save(
        {
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "strategy": name,
            "class_names": CLASS_NAMES,
            "normalization_mean": mean,
            "normalization_std": std,
        },
        checkpoint_path,
    )

    return {
        "strategy": name,
        "train_samples": len(y_train),
        "N_train": int(counts[0]),
        "S_train": int(counts[1]),
        "V_train": int(counts[2]),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_accuracy": accuracy,
        "N_sensitivity": float(sensitivity[0]),
        "S_sensitivity": float(sensitivity[1]),
        "V_sensitivity": float(sensitivity[2]),
        "training_seconds": elapsed,
        "confusion_matrix": np.array2string(matrix, separator=","),
        "checkpoint": str(checkpoint_path),
    }


def main():
    torch.set_num_threads(NUM_THREADS)

    validation_path = DATA_DIR / "validation_raw.npz"
    reference_path = DATA_DIR / STRATEGIES["no_cap"]

    if not validation_path.exists():
        raise FileNotFoundError(f"Missing validation set: {validation_path}")

    X_val, y_val = load_nsv(validation_path)
    X_reference, _ = load_nsv(reference_path)

    # Same normalization reference for both strategies.
    mean = float(X_reference.mean())
    std = float(X_reference.std())

    if std == 0:
        raise ValueError("Training standard deviation is zero.")

    print("K-SAMPLING FOLLOW-UP")
    print(f"Device: {DEVICE}")
    print(f"Maximum epochs: {MAX_EPOCHS}")
    print(f"Early-stopping patience: {PATIENCE}")
    print(f"Validation samples: {len(y_val)}")
    print(f"Normalization mean={mean:.6f}, std={std:.6f}")

    results = []

    for name, filename in STRATEGIES.items():
        results.append(
            run_strategy(name, filename, X_val, y_val, mean, std)
        )

    results.sort(
        key=lambda row: row["best_val_macro_f1"],
        reverse=True,
    )

    csv_path = RESULTS_DIR / "k_sampling_followup.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n{'=' * 60}")
    print("FOLLOW-UP RANKING — validation Macro-F1")

    for rank, row in enumerate(results, start=1):
        print(
            f"{rank}. {row['strategy']} | "
            f"Macro-F1={row['best_val_macro_f1']:.4f} | "
            f"S sensitivity={row['S_sensitivity']:.4f} | "
            f"epoch={row['best_epoch']}"
        )

    print(f"\nResults saved to: {csv_path}")
    print("Validation only: the test set was not used.")


if __name__ == "__main__":
    main()

