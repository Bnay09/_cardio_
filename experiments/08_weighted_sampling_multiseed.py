
"""Compare ordinary shuffle vs weighted random sampling across seeds."""

import copy
import csv
import random
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from config import OUTPUT_DIR

DEVICE = torch.device("cpu")
DATA_DIR = OUTPUT_DIR / "datasets"
RESULTS_DIR = OUTPUT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["N", "S", "V"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

SEEDS = [42, 123, 2026]
BATCH_SIZE = 128
MAX_EPOCHS = 30
PATIENCE = 6
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_THREADS = 2

TRAIN_FILE = "train_nsv_no_cap.npz"
VALIDATION_FILE = "validation_raw.npz"


class MLP(nn.Module):
    """Two hidden layers with 1024 units each."""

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
    y = np.array(
        [CLASS_TO_ID[label] for label in labels],
        dtype=np.int64,
    )
    return X, y


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        predictions = model(torch.from_numpy(X)).argmax(dim=1).numpy()

    macro_f1 = f1_score(
        y, predictions, labels=[0, 1, 2],
        average="macro", zero_division=0,
    )
    accuracy = float(np.mean(predictions == y))
    sensitivity = recall_score(
        y, predictions, labels=[0, 1, 2],
        average=None, zero_division=0,
    )
    matrix = confusion_matrix(y, predictions, labels=[0, 1, 2])

    return macro_f1, accuracy, sensitivity, matrix


def run_experiment(
    strategy, seed, X_train, y_train, X_val, y_val, mean, std
):
    # Same training-derived normalization for every strategy and seed.
    X_train = np.ascontiguousarray((X_train - mean) / std)
    X_val = np.ascontiguousarray((X_val - mean) / std)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(NUM_THREADS)

    model = MLP().to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss()

    dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
    )
    generator = torch.Generator().manual_seed(seed)

    if strategy == "weighted_random_sampling":
        counts = np.bincount(y_train, minlength=3).astype(np.float64)
        if np.any(counts == 0):
            raise ValueError(f"Missing training class: {counts.tolist()}")

        sample_weights = 1.0 / counts[y_train]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(y_train),
            replacement=True,
            generator=generator,
        )
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=0,
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator,
            num_workers=0,
        )

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(yb)
            total_samples += len(yb)

        val_f1, val_accuracy, sensitivity, _ = evaluate(
            model, X_val, y_val
        )
        mean_loss = total_loss / max(total_samples, 1)

        print(
            f"Seed {seed} | {strategy} | "
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"loss={mean_loss:.4f} | "
            f"Macro-F1={val_f1:.4f} | "
            f"accuracy={val_accuracy:.4f} | "
            f"S sensitivity={sensitivity[1]:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch}.")
            break

    elapsed = time.perf_counter() - start
    model.load_state_dict(best_state)

    _, accuracy, sensitivity, matrix = evaluate(model, X_val, y_val)

    checkpoint_path = (
        RESULTS_DIR / f"{strategy}_best_seed{seed}.pt"
    )
    torch.save(
        {
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "strategy": strategy,
            "class_names": CLASS_NAMES,
            "normalization_mean": mean,
            "normalization_std": std,
            "seed": seed,
        },
        checkpoint_path,
    )

    print(f"Best epoch: {best_epoch}")
    print(f"Best Macro-F1: {best_f1:.4f}")
    print(f"Best accuracy: {accuracy:.4f}")
    print("Confusion matrix (rows=true, columns=predicted):")
    print(matrix)
    print(
        "N/S/V sensitivity: "
        f"{sensitivity[0]:.4f}/"
        f"{sensitivity[1]:.4f}/"
        f"{sensitivity[2]:.4f}"
    )
    print(f"Training time: {elapsed:.1f} seconds")

    return {
        "strategy": strategy,
        "seed": seed,
        "train_samples": len(y_train),
        "N_train": int(np.sum(y_train == 0)),
        "S_train": int(np.sum(y_train == 1)),
        "V_train": int(np.sum(y_train == 2)),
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


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(NUM_THREADS)

    train_path = DATA_DIR / TRAIN_FILE
    val_path = DATA_DIR / VALIDATION_FILE

    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation dataset not found: {val_path}")

    X_train, y_train = load_nsv(train_path)
    X_val, y_val = load_nsv(val_path)

    # Calculate statistics once from training data only.
    mean = float(X_train.mean())
    std = float(X_train.std())
    if std == 0:
        raise ValueError("Training standard deviation is zero.")

    print("MULTI-SEED SAMPLING COMPARISON")
    print(f"Device: {DEVICE}")
    print(f"Seeds: {SEEDS}")
    print(f"Training samples: {len(y_train)}")
    print(f"Training N/S/V: {np.bincount(y_train, minlength=3).tolist()}")
    print(f"Validation samples: {len(y_val)}")
    print(f"Normalization mean={mean:.6f}, std={std:.6f}")
    print("Loss: ordinary cross-entropy for both strategies")

    results = []
    strategies = ["ordinary_shuffle", "weighted_random_sampling"]

    for seed in SEEDS:
        for strategy in strategies:
            print(f"\n{'=' * 65}")
            print(f"SEED {seed} | STRATEGY {strategy}")
            result = run_experiment(
                strategy, seed,
                X_train, y_train, X_val, y_val, mean, std,
            )
            results.append(result)

            save_csv(
                RESULTS_DIR / "weighted_sampling_multiseed_partial.csv",
                results,
            )

    detailed_path = RESULTS_DIR / "weighted_sampling_multiseed.csv"
    save_csv(detailed_path, results)

    metrics = [
        "best_val_macro_f1",
        "best_val_accuracy",
        "N_sensitivity",
        "S_sensitivity",
        "V_sensitivity",
        "training_seconds",
    ]

    summary = []
    for strategy in strategies:
        subset = [r for r in results if r["strategy"] == strategy]
        row = {"strategy": strategy, "n_seeds": len(subset)}

        for metric in metrics:
            values = np.array([r[metric] for r in subset], dtype=float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))

        summary.append(row)

    summary_path = RESULTS_DIR / "weighted_sampling_multiseed_summary.csv"
    save_csv(summary_path, summary)

    print("\nMEAN ± SAMPLE STANDARD DEVIATION ACROSS SEEDS")
    for row in summary:
        print(f"\n{row['strategy']}")
        for metric in metrics:
            print(
                f"  {metric}: "
                f"{row[f'{metric}_mean']:.4f} ± "
                f"{row[f'{metric}_std']:.4f}"
            )

    print(f"\nDetailed results: {detailed_path}")
    print(f"Summary results: {summary_path}")


if __name__ == "__main__":
    main()

