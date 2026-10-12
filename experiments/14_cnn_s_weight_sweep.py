
from pathlib import Path
import time
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, recall_score
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
OUT = ROOT / "outputs" / "results"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2026]
MULTIPLIERS = [1.0, 2.0, 4.0]
BATCH_SIZE = 128
MAX_EPOCHS = 30
PATIENCE = 6

torch.set_num_threads(2)
DEVICE = torch.device("cpu")
CLASSES = ["N", "S", "V"]


def load_npz(path):
    with np.load(path, allow_pickle=True) as d:
        return d["X"].astype(np.float32), d["y"].astype(str)


# Load training and validation data only
Xtr, ytr = load_npz(DATA / "train_nsv_no_cap.npz")
Xva, yva = load_npz(DATA / "validation_raw.npz")

train_mask = np.isin(ytr, CLASSES)
val_mask = np.isin(yva, CLASSES)
Xtr, ytr = Xtr[train_mask], ytr[train_mask]
Xva, yva = Xva[val_mask], yva[val_mask]

class_to_idx = {c: i for i, c in enumerate(CLASSES)}
ytr_i = np.array([class_to_idx[v] for v in ytr], dtype=np.int64)
yva_i = np.array([class_to_idx[v] for v in yva], dtype=np.int64)

# Training-only normalization
mean, std = float(Xtr.mean()), float(Xtr.std())
std = max(std, 1e-8)
Xtr = np.ascontiguousarray((Xtr - mean) / std)
Xva = np.ascontiguousarray((Xva - mean) / std)

counts = np.bincount(ytr_i, minlength=3)
base_weights = np.sqrt(
    len(ytr_i) / (3 * np.maximum(counts, 1))
)

print("Device:", DEVICE)
print("Train counts:", dict(zip(CLASSES, counts.tolist())))
print(
    "Validation counts:",
    dict(zip(CLASSES, np.bincount(yva_i, minlength=3).tolist()))
)
print("Base class weights:", base_weights)
print("S-weight multipliers:", MULTIPLIERS)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(64, 3)

    def forward(self, x):
        return self.classifier(
            self.features(x.unsqueeze(1)).squeeze(-1)
        )


def evaluate(model, loader):
    model.eval()
    ys, preds = [], []

    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb).argmax(dim=1)
            ys.extend(yb.numpy())
            preds.extend(pred.numpy())

    return (
        accuracy_score(ys, preds),
        f1_score(
            ys, preds, average="macro", zero_division=0
        ),
        recall_score(
            ys, preds, labels=[0, 1, 2],
            average=None, zero_division=0
        ),
        confusion_matrix(ys, preds, labels=[0, 1, 2]),
    )


train_ds = TensorDataset(
    torch.from_numpy(Xtr), torch.from_numpy(ytr_i)
)
val_ds = TensorDataset(
    torch.from_numpy(Xva), torch.from_numpy(yva_i)
)

val_loader = DataLoader(
    val_ds, batch_size=512, shuffle=False, num_workers=0
)

results = []

for multiplier in MULTIPLIERS:
    for seed in SEEDS:
        strategy = f"class_weighted_loss_{int(multiplier)}x"
        print(f"\n=== {strategy} | seed={seed} ===")

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Same base weighting; vary only the S-class weight
        weights = torch.tensor(
            base_weights.copy(), dtype=torch.float32
        )
        weights[1] *= multiplier

        print("Loss weights:", weights.tolist())

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
        )

        model = SmallCNN().to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=1e-3, weight_decay=1e-4
        )

        best_f1 = -1.0
        best_epoch = 0
        stale = 0
        best_state = None
        start = time.perf_counter()

        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()

            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

            val_acc, val_f1, recalls, cm = evaluate(
                model, val_loader
            )

            print(
                f"Epoch {epoch:02d} | "
                f"Macro-F1={val_f1:.4f} | "
                f"Accuracy={val_acc:.4f} | "
                f"N/S/V recall={np.round(recalls, 4)}"
            )

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = epoch
                stale = 0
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

        model.load_state_dict(best_state)
        val_acc, val_f1, recalls, cm = evaluate(
            model, val_loader
        )

        checkpoint = OUT / (
            f"cnn_s_weight_sweep_{int(multiplier)}x_seed{seed}.pt"
        )

        torch.save({
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "S_weight_multiplier": multiplier,
            "classes": CLASSES,
            "mean": mean,
            "std": std,
            "class_weights": weights.tolist(),
            "best_epoch": best_epoch,
            "best_val_macro_f1": val_f1,
        }, checkpoint)

        # Per-class S precision, recall and F1
        tp_s = int(cm[1, 1])
        predicted_s = int(cm[:, 1].sum())
        actual_s = int(cm[1, :].sum())

        s_precision = (
            tp_s / predicted_s if predicted_s else 0.0
        )
        s_recall = (
            tp_s / actual_s if actual_s else 0.0
        )
        s_f1 = (
            2 * s_precision * s_recall
            / (s_precision + s_recall)
            if s_precision + s_recall else 0.0
        )

        results.append({
            "strategy": strategy,
            "S_weight_multiplier": multiplier,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_macro_f1": val_f1,
            "best_val_accuracy": val_acc,
            "N_sensitivity": recalls[0],
            "S_sensitivity": recalls[1],
            "V_sensitivity": recalls[2],
            "S_precision": s_precision,
            "S_F1": s_f1,
            "predicted_S": predicted_s,
            "training_seconds": elapsed,
            "confusion_matrix": cm.tolist(),
            "checkpoint": str(checkpoint),
            "parameters": sum(
                p.numel() for p in model.parameters()
            ),
        })

        pd.DataFrame(results).to_csv(
            OUT / "cnn_s_weight_sweep_results.csv",
            index=False,
        )

        print(
            f"Best epoch={best_epoch} | "
            f"S precision={s_precision:.4f} | "
            f"S recall={s_recall:.4f} | "
            f"S F1={s_f1:.4f}"
        )

df = pd.DataFrame(results)
df.to_csv(OUT / "cnn_s_weight_sweep_results.csv", index=False)

summary = df.groupby("S_weight_multiplier").agg({
    "best_val_macro_f1": ["mean", "std"],
    "best_val_accuracy": ["mean", "std"],
    "N_sensitivity": ["mean", "std"],
    "S_sensitivity": ["mean", "std"],
    "V_sensitivity": ["mean", "std"],
    "S_precision": ["mean", "std"],
    "S_F1": ["mean", "std"],
    "training_seconds": ["mean", "std"],
})

summary.to_csv(OUT / "cnn_s_weight_sweep_summary.csv")

print("\n=== S-CLASS WEIGHT SWEEP SUMMARY ===")
print(summary.round(4).to_string())
print("\nResults:", OUT / "cnn_s_weight_sweep_results.csv")
print("Summary:", OUT / "cnn_s_weight_sweep_summary.csv")
print("Test dataset was not loaded.")