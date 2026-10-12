
from pathlib import Path
import argparse
import copy
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
OUT = ROOT / "outputs" / "results"
CKPT = ROOT / "outputs" / "checkpoints"

OUT.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = "train_nsv_global_k10000.npz"
SEEDS = [42, 123, 2026]
BATCH_SIZE = 128
MAX_EPOCHS = 30
PATIENCE = 6

torch.set_num_threads(2)
DEVICE = torch.device("cpu")


def load_npz(name):
    with np.load(DATA / name, allow_pickle=True) as data:
        return data["X"].astype(np.float32), data["y"].astype(str)


def prepare_labels(y, task):
    keep = np.isin(y, ["N", "S", "V"])

    if task == "3class":
        mapping = {"N": 0, "S": 1, "V": 2}
        classes = ["N", "S", "V"]
    else:
        mapping = {"N": 0, "S": 1, "V": 1}
        classes = ["N", "ABNORMAL"]

    labels = np.array([mapping[v] for v in y[keep]], dtype=np.int64)
    return keep, labels, classes


class SmallCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.classifier(self.features(x.unsqueeze(1)).squeeze(-1))


def evaluate(model, loader, n_classes):
    model.eval()
    ys, preds = [], []

    with torch.no_grad():
        for xb, yb in loader:
            preds.extend(model(xb).argmax(1).cpu().numpy())
            ys.extend(yb.cpu().numpy())

    return (
        accuracy_score(ys, preds),
        f1_score(ys, preds, average="macro", zero_division=0),
        recall_score(
            ys, preds, labels=list(range(n_classes)),
            average=None, zero_division=0
        ),
        confusion_matrix(ys, preds, labels=list(range(n_classes))),
    )


def main(task, smoke):
    if not (DATA / TRAIN_FILE).exists():
        raise FileNotFoundError(f"Training dataset missing: {DATA / TRAIN_FILE}")

    Xtr, ytr = load_npz(TRAIN_FILE)
    Xva, yva = load_npz("validation_raw.npz")

    train_keep, ytr_i, classes = prepare_labels(ytr, task)
    val_keep, yva_i, _ = prepare_labels(yva, task)

    Xtr = Xtr[train_keep]
    Xva = Xva[val_keep]

    # Fit normalization on training data only.
    mean = float(Xtr.mean())
    std = max(float(Xtr.std()), 1e-8)
    Xtr = np.ascontiguousarray((Xtr - mean) / std)
    Xva = np.ascontiguousarray((Xva - mean) / std)

    if smoke:
        rng = np.random.default_rng(42)
        chosen = []
        for c in range(len(classes)):
            idx = np.flatnonzero(ytr_i == c)
            chosen.extend(
                rng.choice(idx, min(len(idx), 64), replace=False)
            )
        chosen = np.asarray(chosen, dtype=int)
        Xtr, ytr_i = Xtr[chosen], ytr_i[chosen]

    counts = np.bincount(ytr_i, minlength=len(classes))
    print(f"Device: {DEVICE} | Task: {task} | Smoke: {smoke}")
    print(f"Training file: {TRAIN_FILE}")
    print("Classes:", classes)
    print("Training:", Xtr.shape, dict(zip(classes, counts.tolist())))
    print(
        "Validation:",
        Xva.shape,
        dict(zip(
            classes,
            np.bincount(yva_i, minlength=len(classes)).tolist()
        )),
    )

    train_ds = TensorDataset(
        torch.from_numpy(Xtr), torch.from_numpy(ytr_i)
    )
    val_ds = TensorDataset(
        torch.from_numpy(Xva), torch.from_numpy(yva_i)
    )
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    results = []
    seeds = [42] if smoke else SEEDS
    epochs = 2 if smoke else MAX_EPOCHS

    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Balance classes during training by weighted sampling.
        counts = np.bincount(ytr_i, minlength=len(classes))
        sample_weights = 1.0 / np.maximum(counts[ytr_i], 1)

        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(ytr_i),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=0,
        )

        model = SmallCNN(len(classes)).to(DEVICE)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        criterion = nn.CrossEntropyLoss()

        best_f1 = -1.0
        best_epoch = 0
        stale = 0
        best_state = copy.deepcopy(model.state_dict())
        start = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

            acc, mf1, recalls, _ = evaluate(
                model, val_loader, len(classes)
            )
            print(
                f"Seed {seed} | Epoch {epoch} | "
                f"Val Macro-F1={mf1:.4f} | Accuracy={acc:.4f} | "
                f"Recall={np.round(recalls, 4)}"
            )

            if mf1 > best_f1:
                best_f1 = mf1
                best_epoch = epoch
                stale = 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1

            if not smoke and stale >= PATIENCE:
                print("Early stopping.")
                break

        elapsed = time.perf_counter() - start
        model.load_state_dict(best_state)
        acc, mf1, recalls, cm = evaluate(
            model, val_loader, len(classes)
        )

        results.append({
            "dataset": "global_k10000",
            "task": task,
            "seed": seed,
            "best_epoch": best_epoch,
            "val_accuracy": acc,
            "val_macro_f1": mf1,
            "class_recall": recalls.tolist(),
            "confusion_matrix": cm.tolist(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "training_seconds": elapsed,
        })

        if not smoke:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "task": task,
                    "dataset": TRAIN_FILE,
                    "mean": mean,
                    "std": std,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "val_macro_f1": mf1,
                },
                CKPT / f"main_cnn_k10000_{task}_seed{seed}.pt",
            )

    df = pd.DataFrame(results)
    print("\nValidation-only results:")
    print(df.to_string(index=False))

    if not smoke:
        result_file = OUT / f"main_cnn_k10000_{task}_validation.csv"
        df.to_csv(result_file, index=False)
        print("Saved:", result_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task", choices=["3class", "binary"], required=True
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.task, args.smoke)