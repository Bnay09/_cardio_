"""Diagnose why MLP checkpoints miss class S.

For each MLP checkpoint it prints:
  1. Per-class recall on the FULL training set vs the validation set
  2. Validation confusion matrix (rows = true, columns = predicted)
  3. S-vs-rest ROC-AUC and average precision on validation
  4. A sweep that adds a bias to the S logit (decision-threshold check)

Run from the CARDIO folder with the venv active:
    python -m experiments.10_mlp_s_diagnostic
    python -m experiments.10_mlp_s_diagnostic path\\to\\one_checkpoint.pt
"""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from torch import nn

from config import OUTPUT_DIR

DATA_DIR = OUTPUT_DIR / "datasets"
RESULTS_DIR = OUTPUT_DIR / "results"
CLASS_NAMES = ["N", "S", "V"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
S_ID = CLASS_TO_ID["S"]
TRAIN_FILE = "train_nsv_no_cap.npz"   # full, uncapped training set
VALIDATION_FILE = "validation_raw.npz"
BIAS_GRID = np.arange(0.0, 10.1, 1.0)


class MLP(nn.Module):
    """Same architecture as 09_imbalance_strategy_comparison.py."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(324, 1024), nn.ReLU(),
            nn.Linear(1024, 1024), nn.ReLU(),
            nn.Linear(1024, 3),
        )

    def forward(self, x):
        return self.network(x)


def load_nsv(path):
    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        labels = data["y"].astype(str)
    keep = np.isin(labels, CLASS_NAMES)
    X, labels = X[keep], labels[keep]
    y = np.array([CLASS_TO_ID[label] for label in labels], dtype=np.int64)
    return X, y


def get_logits(model, X, mean, std, chunk=4096):
    X = np.ascontiguousarray((X - mean) / std, dtype=np.float32)
    outputs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            outputs.append(model(torch.from_numpy(X[i:i + chunk])).numpy())
    return np.concatenate(outputs)


def recalls(y, pred):
    return recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def diagnose(path, data):
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt["model_state_dict"]
    if "network.0.weight" not in state:
        print(f"\nSkipping {path.name}: not an MLP checkpoint.")
        return None
    model = MLP()
    model.load_state_dict(state)
    mean = float(ckpt["normalization_mean"])
    std = float(ckpt["normalization_std"])
    X_tr, y_tr, X_va, y_va = data

    logits_tr = get_logits(model, X_tr, mean, std)
    logits_va = get_logits(model, X_va, mean, std)
    pred_tr, pred_va = logits_tr.argmax(1), logits_va.argmax(1)

    print("\n" + "=" * 72)
    print(f"{path.name} | strategy={ckpt.get('strategy')} | "
          f"seed={ckpt.get('seed')} | best_epoch={ckpt.get('best_epoch')}")
    print("=" * 72)

    r_tr, r_va = recalls(y_tr, pred_tr), recalls(y_va, pred_va)
    print("Recall N/S/V   train (full set): "
          f"{r_tr[0]:.3f} / {r_tr[1]:.3f} / {r_tr[2]:.3f}")
    print("Recall N/S/V   validation      : "
          f"{r_va[0]:.3f} / {r_va[1]:.3f} / {r_va[2]:.3f}")
    print("Validation confusion matrix (rows=true N,S,V; cols=predicted):")
    print(confusion_matrix(y_va, pred_va, labels=[0, 1, 2]))

    s_true = (y_va == S_ID).astype(int)
    s_score = softmax(logits_va)[:, S_ID]
    auc = roc_auc_score(s_true, s_score)
    ap = average_precision_score(s_true, s_score)
    print(f"S-vs-rest on validation: ROC-AUC={auc:.3f} (0.5 = chance) | "
          f"AP={ap:.3f} (chance = {s_true.mean():.3f})")

    print("\nLogit-bias sweep on the S logit (validation):")
    print(" bias | S recall | S precision | N recall | V recall | macro-F1")
    for bias in BIAS_GRID:
        shifted = logits_va.copy()
        shifted[:, S_ID] += bias
        p = shifted.argmax(1)
        r = recalls(y_va, p)
        prec = precision_score(y_va, p, labels=[S_ID], average=None,
                               zero_division=0)[0]
        f1 = f1_score(y_va, p, labels=[0, 1, 2], average="macro",
                      zero_division=0)
        print(f" {bias:4.1f} |  {r[1]:.3f}   |   {prec:.3f}     |  "
              f"{r[0]:.3f}   |  {r[2]:.3f}   |  {f1:.4f}")
    return {"name": path.name, "train_S": r_tr[1], "val_S": r_va[1],
            "auc": auc, "ap": ap}


def find_checkpoints(args):
    if args:
        return [Path(a) for a in args]
    return [p for p in sorted(RESULTS_DIR.glob("*.pt"))
            if "Copy" not in p.name and not p.name.startswith("cnn_")]


def main():
    paths = find_checkpoints(sys.argv[1:])
    if not paths:
        raise FileNotFoundError(f"No checkpoints found in {RESULTS_DIR}")
    X_tr, y_tr = load_nsv(DATA_DIR / TRAIN_FILE)
    X_va, y_va = load_nsv(DATA_DIR / VALIDATION_FILE)
    print(f"Train N/S/V: {np.bincount(y_tr, minlength=3).tolist()} | "
          f"Validation N/S/V: {np.bincount(y_va, minlength=3).tolist()}")
    data = (X_tr, y_tr, X_va, y_va)

    summary = [s for s in (diagnose(p, data) for p in paths) if s]
    print("\n" + "=" * 72)
    print("SUMMARY (S class)")
    print(f"{'checkpoint':<42}{'train S':>8}{'val S':>8}{'AUC':>7}{'AP':>7}")
    for s in summary:
        print(f"{s['name']:<42}{s['train_S']:>8.3f}{s['val_S']:>8.3f}"
              f"{s['auc']:>7.3f}{s['ap']:>7.3f}")


if __name__ == "__main__":
    main()
