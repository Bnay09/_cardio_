
from pathlib import Path
import time
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
OUT = ROOT / "outputs" / "results"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026]
K_VALUES = [500, 1000, 2000]
BATCH_SIZE = 128
MAX_EPOCHS = 30
PATIENCE = 10
LR = 3e-4

torch.set_num_threads(2)
DEVICE = torch.device("cpu")
CLASSES = ["N", "S", "V"]


def load_npz(path):
    with np.load(path, allow_pickle=True) as d:
        return d["X"].astype(np.float32), d["y"].astype(str)


Xtr, ytr = load_npz(DATA / "train_nsv_no_cap.npz")
Xva, yva = load_npz(DATA / "validation_raw.npz")

mask = np.isin(ytr, CLASSES)
Xtr, ytr = Xtr[mask], ytr[mask]
mask = np.isin(yva, CLASSES)
Xva, yva = Xva[mask], yva[mask]

class_to_idx = {c: i for i, c in enumerate(CLASSES)}
ytr = np.array([class_to_idx[v] for v in ytr], dtype=np.int64)
yva = np.array([class_to_idx[v] for v in yva], dtype=np.int64)

mean, std = float(Xtr.mean()), max(float(Xtr.std()), 1e-8)
Xtr = np.ascontiguousarray((Xtr - mean) / std)
Xva = np.ascontiguousarray((Xva - mean) / std)

train_counts = np.bincount(ytr, minlength=3)
val_counts = np.bincount(yva, minlength=3)

print("Device:", DEVICE)
print("Training N/S/V:", train_counts.tolist())
print("Validation N/S/V:", val_counts.tolist())
print("Normalization: training-only")


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
            nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(64, 3)

    def forward(self, x):
        return self.classifier(self.features(x.unsqueeze(1)).squeeze(-1))


def evaluate(model, loader):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.extend(model(xb).argmax(1).numpy())
            ys.extend(yb.numpy())

    return (
        accuracy_score(ys, preds),
        f1_score(ys, preds, average="macro", zero_division=0),
        recall_score(ys, preds, labels=[0, 1, 2],
                     average=None, zero_division=0),
        confusion_matrix(ys, preds, labels=[0, 1, 2]),
    )


def epoch_indices(labels, k, seed, epoch):
    # Select a fresh subset of N and V each epoch.
    rng = np.random.default_rng(seed + epoch * 10000)
    selected = []

    for c in range(3):
        idx = np.flatnonzero(labels == c)
        if len(idx) > k:
            idx = rng.choice(idx, size=k, replace=False)
        selected.append(idx)

    return rng.permutation(np.concatenate(selected))


val_loader = DataLoader(
    TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)),
    batch_size=512, shuffle=False, num_workers=0
)

all_results = []
all_history = []

for k in K_VALUES:
    for seed in SEEDS:
        print(f"\n=== K={k} | seed={seed} ===")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        model = SmallCNN().to(DEVICE)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=LR, weight_decay=1e-4
        )
        criterion = nn.CrossEntropyLoss()

        best_f1, best_epoch, stale = -1.0, 0, 0
        best_state, best_metrics = None, None
        history = []
        start = time.perf_counter()

        for epoch in range(1, MAX_EPOCHS + 1):
            idx = epoch_indices(ytr, k, seed, epoch)
            X_epoch, y_epoch = Xtr[idx], ytr[idx]

            loader = DataLoader(
                TensorDataset(torch.from_numpy(X_epoch),
                              torch.from_numpy(y_epoch)),
                batch_size=BATCH_SIZE, shuffle=True, num_workers=0
            )

            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

            acc, mf1, recalls, cm = evaluate(model, val_loader)
            history.append({
                "k": k, "seed": seed, "epoch": epoch,
                "val_macro_f1": mf1, "val_accuracy": acc,
                "N_sensitivity": recalls[0],
                "S_sensitivity": recalls[1],
                "V_sensitivity": recalls[2],
            })

            print(
                f"Epoch {epoch:02d} | macro-F1={mf1:.4f} "
                f"| accuracy={acc:.4f} "
                f"| N/S/V sensitivity={np.round(recalls, 4)} "
                f"| samples={len(idx)}"
            )

            if mf1 > best_f1:
                best_f1, best_epoch, stale = mf1, epoch, 0
                best_metrics = (acc, recalls.copy(), cm.copy())
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
            else:
                stale += 1

            if stale >= PATIENCE:
                print("Early stopping.")
                break

        elapsed = time.perf_counter() - start
        all_history.extend(history)

        # Save best-validation checkpoint for this K/seed.
        model.load_state_dict(best_state)
        acc, recalls, cm = best_metrics
        checkpoint = OUT / f"cnn_k{k}_seed{seed}.pt"
        torch.save({
            "model_state_dict": best_state,
            "seed": seed, "k": k, "classes": CLASSES,
            "mean": mean, "std": std, "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
        }, checkpoint)

        # Also report the average of the last up-to-five epochs.
        tail = pd.DataFrame(history).tail(5)

        all_results.append({
            "k": k,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "best_val_accuracy": acc,
            "best_N_sensitivity": recalls[0],
            "best_S_sensitivity": recalls[1],
            "best_V_sensitivity": recalls[2],
            "last5_macro_f1_mean": tail["val_macro_f1"].mean(),
            "last5_accuracy_mean": tail["val_accuracy"].mean(),
            "last5_N_sensitivity_mean": tail["N_sensitivity"].mean(),
            "last5_S_sensitivity_mean": tail["S_sensitivity"].mean(),
            "last5_V_sensitivity_mean": tail["V_sensitivity"].mean(),
            "epochs_run": len(history),
            "training_seconds": elapsed,
            "confusion_matrix": cm.tolist(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "checkpoint": str(checkpoint),
        })

        pd.DataFrame(all_results).to_csv(
            OUT / "cnn_k_sampling_results.csv", index=False
        )
        pd.DataFrame(all_history).to_csv(
            OUT / "cnn_k_sampling_epoch_history.csv", index=False
        )

df = pd.DataFrame(all_results)
summary = df.groupby("k").agg({
    "best_val_macro_f1": ["mean", "std"],
    "best_val_accuracy": ["mean", "std"],
    "best_S_sensitivity": ["mean", "std"],
    "best_V_sensitivity": ["mean", "std"],
    "last5_macro_f1_mean": ["mean", "std"],
    "last5_S_sensitivity_mean": ["mean", "std"],
    "training_seconds": ["mean", "std"],
})
summary.to_csv(OUT / "cnn_k_sampling_summary.csv")

print("\n=== K-SAMPLING SUMMARY: VALIDATION ONLY ===")
print(summary.round(4).to_string())
print("\nResults saved in:", OUT)