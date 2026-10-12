from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "datasets"
OUT = ROOT / "outputs" / "results"
CLASSES = ["N", "S", "V"]
torch.set_num_threads(2)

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
            h = torch.cat([h, torch.relu(self.rr_branch(rr))], dim=1)
        return self.classifier(h)

with np.load(DATA / "train_nsv_no_cap.npz", allow_pickle=True) as d:
    train_x = d["X"].astype(np.float32)
    train_y = d["y"].astype(str)
    train_rr = d["rr_seconds"].astype(np.float32)

with np.load(DATA / "validation_raw.npz", allow_pickle=True) as d:
    X = d["X"].astype(np.float32)
    y = d["y"].astype(str)
    rr = d["rr_seconds"].astype(np.float32)

keep_train = np.isin(train_y, CLASSES)
keep_val = np.isin(y, CLASSES)
train_x, train_rr = train_x[keep_train], train_rr[keep_train]
X, y, rr = X[keep_val], y[keep_val], rr[keep_val]

wave_mean = float(train_x.mean())
wave_std = max(float(train_x.std()), 1e-8)
rr_mean = float(train_rr.mean())
rr_std = max(float(train_rr.std()), 1e-8)

X = (X - wave_mean) / wave_std
rr = ((rr - rr_mean) / rr_std).reshape(-1, 1)
y_true = np.array([CLASSES.index(v) for v in y])

all_reports = []
for seed in [42, 123, 2026]:
    for condition in ["raw_only", "raw_plus_rr"]:
        path = OUT / f"cnn_rr_{condition}_seed{seed}.pt"
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        use_rr = condition == "raw_plus_rr"
        model = SmallCNN(use_rr=use_rr)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        with torch.no_grad():
            xb = torch.from_numpy(np.ascontiguousarray(X))
            rb = torch.from_numpy(np.ascontiguousarray(rr))
            logits = []
            for start in range(0, len(X), 256):
                xx = xb[start:start + 256]
                rrb = rb[start:start + 256]
                logits.append(model(xx, rrb if use_rr else None))
            y_pred = torch.cat(logits).argmax(1).numpy()

        print(f"\n=== {condition} | seed={seed} | epoch={ckpt['best_epoch']} ===")
        print("Confusion matrix (rows=true, columns=predicted; N,S,V):")
        print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]))
        print(classification_report(
            y_true, y_pred, labels=[0, 1, 2],
            target_names=CLASSES, digits=4, zero_division=0
        ))

        report = classification_report(
            y_true, y_pred, labels=[0, 1, 2],
            target_names=CLASSES, output_dict=True, zero_division=0
        )
        for c in CLASSES:
            all_reports.append({
                "seed": seed, "condition": condition, "class": c,
                "precision": report[c]["precision"],
                "recall": report[c]["recall"],
                "f1": report[c]["f1-score"],
                "support": report[c]["support"],
            })

pd.DataFrame(all_reports).to_csv(
    OUT / "cnn_rr_validation_classification_reports.csv", index=False
)
print("\nSaved per-class reports to outputs/results/")
