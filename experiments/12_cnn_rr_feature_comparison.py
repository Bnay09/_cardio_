
from pathlib import Path
import time
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
OUT = ROOT / "outputs" / "results"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026]
K = 200
BATCH_SIZE = 128
MAX_EPOCHS = 30
PATIENCE = 10
LR = 3e-4
CLASSES = ["N", "S", "V"]

torch.set_num_threads(2)
DEVICE = torch.device("cpu")


def load_data(path):
    with np.load(path, allow_pickle=True) as d:
        return {
            key: d[key]
            for key in ["X", "y", "rr_seconds"]
            if key in d
        }


tr = load_data(DATA / "train_nsv_no_cap.npz")
va = load_data(DATA / "validation_raw.npz")

Xtr, ytr, rrtr = tr["X"].astype(np.float32), tr["y"].astype(str), tr["rr_seconds"].astype(np.float32)
Xva, yva, rrva = va["X"].astype(np.float32), va["y"].astype(str), va["rr_seconds"].astype(np.float32)

mtr = np.isin(ytr, CLASSES)
mva = np.isin(yva, CLASSES)
Xtr, ytr, rrtr = Xtr[mtr], ytr[mtr], rrtr[mtr]
Xva, yva, rrva = Xva[mva], yva[mva], rrva[mva]

if not np.isfinite(rrtr).all() or not np.isfinite(rrva).all():
    raise ValueError("RR features contain non-finite values.")

to_idx = {c: i for i, c in enumerate(CLASSES)}
ytr = np.array([to_idx[v] for v in ytr], dtype=np.int64)
yva = np.array([to_idx[v] for v in yva], dtype=np.int64)

# Fit all preprocessing using training data only.
wave_mean, wave_std = float(Xtr.mean()), max(float(Xtr.std()), 1e-8)
Xtr = (Xtr - wave_mean) / wave_std
Xva = (Xva - wave_mean) / wave_std

rr_mean, rr_std = float(rrtr.mean()), max(float(rrtr.std()), 1e-8)
rrtr_z = ((rrtr - rr_mean) / rr_std).reshape(-1, 1)
rrva_z = ((rrva - rr_mean) / rr_std).reshape(-1, 1)

print("CPU-only experiment")
print("Train N/S/V:", np.bincount(ytr, minlength=3).tolist())
print("Validation N/S/V:", np.bincount(yva, minlength=3).tolist())
print("Waveform and RR normalization fitted on training data only.")
print("K per class, where available:", K)


class SmallCNN(nn.Module):
    def __init__(self, use_rr=False):
        super().__init__()
        self.use_rr = use_rr
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
            nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.rr_branch = nn.Linear(1, 8) if use_rr else None
        self.classifier = nn.Linear(72 if use_rr else 64, 3)

    def forward(self, x, rr=None):
        h = self.features(x.unsqueeze(1)).squeeze(-1)
        if self.use_rr:
            if rr is None:
                raise ValueError("RR input is required.")
            h = torch.cat([h, torch.relu(self.rr_branch(rr))], dim=1)
        return self.classifier(h)


def make_loader(X, y, rr, indices=None, shuffle=False):
    if indices is not None:
        X, y, rr = X[indices], y[indices], rr[indices]
    ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(rr, dtype=np.float32)),
    )
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0)


def evaluate(model, loader, use_rr):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for xb, yb, rb in loader:
            logits = model(xb, rb if use_rr else None)
            preds.extend(logits.argmax(1).numpy())
            ys.extend(yb.numpy())
    recalls = recall_score(ys, preds, labels=[0, 1, 2],
                           average=None, zero_division=0)
    return (
        accuracy_score(ys, preds),
        f1_score(ys, preds, average="macro", zero_division=0),
        recalls,
    )


def epoch_indices(labels, k, seed, epoch):
    rng = np.random.default_rng(seed + epoch * 10000)
    selected = []
    for c in range(3):
        idx = np.flatnonzero(labels == c)
        if len(idx) > k:
            idx = rng.choice(idx, size=k, replace=False)
        selected.append(idx)
    return rng.permutation(np.concatenate(selected))


val_loader = make_loader(Xva, yva, rrva_z)
results = []
history_rows = []

# Use identical seeds and sampled examples for both conditions.
for seed in SEEDS:
    for use_rr in [False, True]:
        name = "raw_plus_rr" if use_rr else "raw_only"
        print(f"\n=== {name} | seed={seed} ===")

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        model = SmallCNN(use_rr=use_rr).to(DEVICE)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=LR, weight_decay=1e-4
        )
        criterion = nn.CrossEntropyLoss()
        best_f1, best_epoch, stale = -1.0, 0, 0
        best_state, best_metrics = None, None
        start = time.perf_counter()

        for epoch in range(1, MAX_EPOCHS + 1):
            idx = epoch_indices(ytr, K, seed, epoch)
            loader = make_loader(Xtr, ytr, rrtr_z, idx, shuffle=True)
            model.train()

            for xb, yb, rb in loader:
                optimizer.zero_grad()
                logits = model(xb, rb if use_rr else None)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            acc, mf1, recalls = evaluate(model, val_loader, use_rr)
            history_rows.append({
                "condition": name, "seed": seed, "epoch": epoch,
                "val_accuracy": acc, "val_macro_f1": mf1,
                "N_sensitivity": recalls[0],
                "S_sensitivity": recalls[1],
                "V_sensitivity": recalls[2],
            })
            print(
                f"Epoch {epoch:02d}: macro-F1={mf1:.4f}, "
                f"accuracy={acc:.4f}, "
                f"N/S/V recall={np.round(recalls, 4)}"
            )

            if mf1 > best_f1:
                best_f1, best_epoch, stale = mf1, epoch, 0
                best_metrics = (acc, recalls.copy())
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
            else:
                stale += 1

            if stale >= PATIENCE:
                print("Early stopping.")
                break

        elapsed = time.perf_counter() - start
        acc, recalls = best_metrics
        results.append({
            "condition": name,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "best_val_accuracy": acc,
            "N_sensitivity": recalls[0],
            "S_sensitivity": recalls[1],
            "V_sensitivity": recalls[2],
            "epochs_run": len([r for r in history_rows
                               if r["condition"] == name and r["seed"] == seed]),
            "training_seconds": elapsed,
            "parameters": sum(p.numel() for p in model.parameters()),
        })

        torch.save({
            "model_state_dict": best_state,
            "condition": name,
            "seed": seed,
            "k": K,
            "classes": CLASSES,
            "wave_mean": wave_mean,
            "wave_std": wave_std,
            "rr_mean": rr_mean,
            "rr_std": rr_std,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
        }, OUT / f"cnn_rr_{name}_seed{seed}.pt")

pd.DataFrame(results).to_csv(
    OUT / "cnn_rr_feature_comparison.csv", index=False
)
pd.DataFrame(history_rows).to_csv(
    OUT / "cnn_rr_feature_epoch_history.csv", index=False
)

df = pd.DataFrame(results)
summary = df.groupby("condition").agg({
    "best_val_macro_f1": ["mean", "std"],
    "best_val_accuracy": ["mean", "std"],
    "N_sensitivity": ["mean", "std"],
    "S_sensitivity": ["mean", "std"],
    "V_sensitivity": ["mean", "std"],
    "training_seconds": ["mean", "std"],
    "parameters": ["mean", "std"],
})
summary.to_csv(OUT / "cnn_rr_feature_summary.csv")

print("\n=== VALIDATION SUMMARY ===")
print(summary.round(4).to_string())
print("\nSaved results to:", OUT)
