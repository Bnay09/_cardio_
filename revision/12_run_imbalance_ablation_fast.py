#!/usr/bin/env python3
"""
Exact `paper_ds1` (N_train=36,557, N_val=10,528, N_test=41,889, seed=42)
10-strategy S-class imbalance ablation (S1-S10, rr_mode=none) + R1 (causal RR,
ce_sqrt) + R2 (full RR, ce_sqrt) for 2D-CNN (STFT), matching
`revision/04_imbalance_and_threshold_experiments.py` mathematically while
sharing precomputed STFT caches across strategies and batching STFT after
waveform augmentation for S9/S10.

Also supports `--binary-prauc-2dcnn` to record exact `paper_ds1` binary
ROC-AUC and PR-AUC for 2D-CNN (STFT).
"""
from __future__ import annotations

import torch  # MUST import torch before numpy/scipy to avoid oneMKL load error
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

import argparse
import copy
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "imb04", ROOT / "revision" / "04_imbalance_and_threshold_experiments.py"
)
imb04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(imb04)

DATA = Path("/tmp/mitbih_npz")
OUT_CSV = ROOT / "revision" / "results" / "real_paper_ds1_imbalance_ablation_2dcnn.csv"
BIN_CSV = ROOT / "revision" / "results" / "paper_ds1_binary_prauc_neural.csv"

RUN_SPECS = {
    "S1": ("ce_unweighted", "none"),
    "S2": ("ce_sqrt", "none"),
    "S3": ("ce_inverse", "none"),
    "S4": ("focal_g1", "none"),
    "S5": ("focal_g2", "none"),
    "S6": ("cb_focal", "none"),
    "S7": ("logit_adjusted", "none"),
    "S8": ("weighted_sampler", "none"),
    "S9": ("ecg_aug", "none"),
    "S10": ("focal_g2_aug", "none"),
    "R1": ("ce_sqrt", "causal"),
    "R2": ("ce_sqrt", "full"),
}


def load_splits():
    splits = {}
    for nm in ("train", "validation", "test"):
        with np.load(DATA / f"{nm}_raw.npz", allow_pickle=False) as d:
            splits[nm] = {k: d[k] for k in ("X", "y", "record_id", "sample_index")}
    assert len(splits["train"]["y"]) == 36557
    assert len(splits["validation"]["y"]) == 10528
    assert len(splits["test"]["y"]) == 41889
    return splits


def batch_augment_ecg(xn: torch.Tensor) -> torch.Tensor:
    """Vectorized version of imb04.augment_ecg_wave on (B, 2, 324)."""
    B, C, L = xn.shape
    out = xn.clone()
    # Amplitude scale ~ U[0.85, 1.15] (p=0.5)
    m = torch.rand(B, 1, 1) < 0.5
    scale = 0.85 + 0.30 * torch.rand(B, 1, 1)
    out = torch.where(m, out * scale, out)
    # Gaussian noise sigma ~ U[0.01, 0.05] (p=0.5)
    m = torch.rand(B, 1, 1) < 0.5
    sigma = 0.01 + 0.04 * torch.rand(B, 1, 1)
    out = torch.where(m, out + torch.randn_like(out) * sigma, out)
    # Baseline wander: low-freq sine (p=0.5)
    m = torch.rand(B, 1, 1) < 0.5
    t = torch.linspace(0.0, 1.0, L).view(1, 1, L)
    freq = 0.2 + 0.8 * torch.rand(B, 1, 1)
    phase = 2.0 * np.pi * torch.rand(B, 1, 1)
    amp = 0.05 + 0.10 * torch.rand(B, 1, 1)
    out = torch.where(m, out + amp * torch.sin(2.0 * np.pi * freq * t + phase), out)
    # Circular small time shift +-6 samples (p=0.5)
    shifts = torch.randint(-6, 7, (B,))
    do_shift = torch.rand(B) < 0.5
    for i in range(B):
        if do_shift[i] and shifts[i] != 0:
            out[i] = torch.roll(out[i], shifts=int(shifts[i]), dims=-1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", default=list(RUN_SPECS.keys()), choices=list(RUN_SPECS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--binary-prauc-2dcnn", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    splits = load_splits()

    X_tr = splits["train"]["X"].astype(np.float32)
    X_va = splits["validation"]["X"].astype(np.float32)
    X_te = splits["test"]["X"].astype(np.float32)
    y_tr = splits["train"]["y"].astype(np.int64)
    y_va = splits["validation"]["y"].astype(np.int64)
    y_te = splits["test"]["y"].astype(np.int64)

    t_stft = time.perf_counter()
    stft_pre = imb04.STFTPreprocessor().fit(X_tr)
    X_tr_spec = torch.from_numpy(stft_pre.transform_numpy(X_tr))
    X_va_spec = torch.from_numpy(stft_pre.transform_numpy(X_va))
    X_te_spec = torch.from_numpy(stft_pre.transform_numpy(X_te))
    print(f"Precomputed STFT specs in {time.perf_counter()-t_stft:.1f}s | shapes: {tuple(X_tr_spec.shape)}, {tuple(X_va_spec.shape)}, {tuple(X_te_spec.shape)}", flush=True)

    lead_mean = torch.from_numpy(X_tr.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)).view(1, 2, 1)
    lead_std = torch.from_numpy(np.maximum(X_tr.std(axis=(0, 2), dtype=np.float64), 1e-6).astype(np.float32)).view(1, 2, 1)

    if args.binary_prauc_2dcnn:
        imb04.set_seed(args.seed)
        yb_tr = (y_tr != 0).astype(np.int64)
        yb_va = (y_va != 0).astype(np.int64)
        yb_te = (y_te != 0).astype(np.int64)
        bcnt = np.bincount(yb_tr, minlength=2).astype(np.float64)
        bw = np.sqrt(len(yb_tr) / (2.0 * bcnt))
        model = imb04.CNN2D(num_classes=2, rr_dim=0)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(bw, dtype=torch.float32))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
        tr_l = DataLoader(TensorDataset(X_tr_spec, torch.from_numpy(yb_tr)), batch_size=args.batch_size, shuffle=True)
        va_l = DataLoader(TensorDataset(X_va_spec, torch.from_numpy(yb_va)), batch_size=256, shuffle=False)
        te_l = DataLoader(TensorDataset(X_te_spec, torch.from_numpy(yb_te)), batch_size=256, shuffle=False)
        best_vf1, best_ep, stale, best_state = -1.0, 0, 0, None
        t0 = time.perf_counter()
        for ep in range(1, args.max_epochs + 1):
            model.train()
            for xb, yb in tr_l:
                opt.zero_grad(set_to_none=True)
                crit(model(xb), yb).backward()
                opt.step()
            vp = imb04.predict_probs(model, va_l, False).argmax(axis=1)
            vf1 = float(f1_score(yb_va, vp, average="macro", zero_division=0))
            sched.step(vf1)
            if vf1 > best_vf1:
                best_vf1, best_ep, stale = vf1, ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if stale >= args.patience:
                break
        model.load_state_dict(best_state)
        tp = imb04.predict_probs(model, te_l, False)
        pred = tp.argmax(axis=1)
        acc = accuracy_score(yb_te, pred) * 100.0
        mf1 = f1_score(yb_te, pred, average="macro", zero_division=0) * 100.0
        rauc = roc_auc_score(yb_te, tp[:, 1])
        prauc = average_precision_score(yb_te, tp[:, 1])
        print(f"[BINARY 2D-CNN STFT] ep={best_ep} t={time.perf_counter()-t0:.1f}s | acc={acc:.2f}% mf1={mf1:.2f}% ROC-AUC={rauc:.4f} PR-AUC={prauc:.4f}", flush=True)
        pd.DataFrame([{
            "model": "2D-CNN (STFT)", "seed": args.seed, "best_epoch": best_ep,
            "acc_pct": acc, "macro_f1_pct": mf1, "roc_auc": rauc, "pr_auc": prauc,
        }]).to_csv(BIN_CSV, index=False)

    # Precompute RR caches for causal / full if requested
    rr_cache = {}
    for rm in ("causal", "full"):
        if any(RUN_SPECS[rid][1] == rm for rid in args.ids):
            r_tr = imb04.compute_rr_features(splits["train"]["record_id"], splits["train"]["sample_index"], rm)
            r_va = imb04.compute_rr_features(splits["validation"]["record_id"], splits["validation"]["sample_index"], rm)
            r_te = imb04.compute_rr_features(splits["test"]["record_id"], splits["test"]["sample_index"], rm)
            imp = SimpleImputer(strategy="median")
            scl = StandardScaler()
            r_tr = torch.from_numpy(scl.fit_transform(imp.fit_transform(r_tr)).astype(np.float32))
            r_va = torch.from_numpy(scl.transform(imp.transform(r_va)).astype(np.float32))
            r_te = torch.from_numpy(scl.transform(imp.transform(r_te)).astype(np.float32))
            rr_cache[rm] = (r_tr, r_va, r_te, int(r_tr.shape[1]))

    counts = np.bincount(y_tr, minlength=3).astype(np.float64)
    priors = counts / counts.sum()
    inv_w = len(y_tr) / (3.0 * np.maximum(counts, 1.0))
    sqrt_w = np.sqrt(inv_w)
    cb_w = imb04.effective_number_weights(counts, beta=0.9999)

    existing = pd.read_csv(OUT_CSV) if OUT_CSV.exists() else pd.DataFrame()
    all_rows = existing.to_dict("records") if len(existing) else []

    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va)
    y_te_t = torch.from_numpy(y_te)
    X_tr_raw_t = torch.from_numpy(X_tr)

    for rid in args.ids:
        strategy, rr_mode = RUN_SPECS[rid]
        # Remove any stale rows for this rid + seed
        all_rows = [r for r in all_rows if not (r.get("run_id") == rid and r.get("seed") == args.seed)]

        imb04.set_seed(args.seed)
        do_aug = strategy in ("ecg_aug", "focal_g2_aug")
        rr_dim = 0 if rr_mode == "none" else rr_cache[rr_mode][3]

        if rr_mode == "none":
            va_loader = DataLoader(TensorDataset(X_va_spec, y_va_t), batch_size=256, shuffle=False)
            te_loader = DataLoader(TensorDataset(X_te_spec, y_te_t), batch_size=256, shuffle=False)
            if do_aug:
                tr_loader = DataLoader(TensorDataset(X_tr_raw_t, y_tr_t), batch_size=args.batch_size, shuffle=True)
            elif strategy == "weighted_sampler":
                sw = (1.0 / np.maximum(counts, 1.0))[y_tr]
                sampler = WeightedRandomSampler(torch.as_tensor(sw, dtype=torch.double), len(y_tr), replacement=True)
                tr_loader = DataLoader(TensorDataset(X_tr_spec, y_tr_t), batch_size=args.batch_size, sampler=sampler)
            else:
                tr_loader = DataLoader(TensorDataset(X_tr_spec, y_tr_t), batch_size=args.batch_size, shuffle=True)
        else:
            r_tr, r_va, r_te, rr_dim = rr_cache[rr_mode]
            tr_loader = DataLoader(TensorDataset(X_tr_spec, r_tr, y_tr_t), batch_size=args.batch_size, shuffle=True)
            va_loader = DataLoader(TensorDataset(X_va_spec, r_va, y_va_t), batch_size=256, shuffle=False)
            te_loader = DataLoader(TensorDataset(X_te_spec, r_te, y_te_t), batch_size=256, shuffle=False)

        model = imb04.CNN2D(num_classes=3, rr_dim=rr_dim)
        if strategy in ("ce_unweighted", "weighted_sampler"):
            crit = nn.CrossEntropyLoss()
        elif strategy in ("ce_sqrt", "ecg_aug"):
            crit = nn.CrossEntropyLoss(weight=torch.tensor(sqrt_w, dtype=torch.float32))
        elif strategy == "ce_inverse":
            crit = nn.CrossEntropyLoss(weight=torch.tensor(inv_w, dtype=torch.float32))
        elif strategy == "focal_g1":
            crit = imb04.FocalLoss(alpha=torch.tensor(sqrt_w, dtype=torch.float32), gamma=1.0)
        elif strategy in ("focal_g2", "focal_g2_aug"):
            crit = imb04.FocalLoss(alpha=torch.tensor(sqrt_w, dtype=torch.float32), gamma=2.0)
        elif strategy == "cb_focal":
            crit = imb04.FocalLoss(alpha=torch.tensor(cb_w, dtype=torch.float32), gamma=2.0)
        elif strategy == "logit_adjusted":
            crit = imb04.LogitAdjustedCELoss(priors, tau=1.0)
        else:
            raise ValueError(strategy)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

        best_vf1, best_ep, stale, best_state = -1.0, 0, 0, None
        t0 = time.perf_counter()
        epochs_run = 0
        for ep in range(1, args.max_epochs + 1):
            epochs_run = ep
            model.train()
            for batch in tr_loader:
                opt.zero_grad(set_to_none=True)
                if rr_dim > 0:
                    xb, rb, yb = batch
                    loss = crit(model(xb, rb), yb)
                elif do_aug:
                    xr, yb = batch
                    xn = (xr - lead_mean) / lead_std
                    xn_aug = batch_augment_ecg(xn)
                    xr_aug = xn_aug * lead_std + lead_mean
                    xs = stft_pre.transform_tensor(xr_aug)
                    loss = crit(model(xs), yb)
                else:
                    xb, yb = batch
                    loss = crit(model(xb), yb)
                loss.backward()
                opt.step()

            vp = imb04.predict_probs(model, va_loader, rr_dim > 0).argmax(axis=1)
            vf1 = float(f1_score(y_va, vp, labels=[0, 1, 2], average="macro", zero_division=0))
            sched.step(vf1)
            if vf1 > best_vf1:
                best_vf1, best_ep, stale = vf1, ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if stale >= args.patience:
                break

        train_sec = time.perf_counter() - t0
        model.load_state_dict(best_state)
        val_probs = imb04.predict_probs(model, va_loader, rr_dim > 0)
        test_probs = imb04.predict_probs(model, te_loader, rr_dim > 0)

        m_uncon, _ = imb04.tune_three_class_multipliers(val_probs, y_va, min_n_recall=None)
        m_const, _ = imb04.tune_three_class_multipliers(val_probs, y_va, min_n_recall=0.80)

        new_rows = []
        for rule_name, mult in [
            ("argmax", (1.0, 1.0, 1.0)),
            ("val_tuned_unconstrained", m_uncon),
            ("val_tuned_Nrec80", m_const),
        ]:
            ev = imb04.eval_predictions(y_te, test_probs, mult)
            cm = np.array(ev["confusion_matrix"])
            assert cm.sum() == 41889 and cm.sum(axis=1).tolist() == [36872, 1801, 3216], f"CM mismatch: {cm}"
            ev.update({
                "run_id": rid,
                "backbone": "2D_CNN_STFT",
                "rr_mode": rr_mode,
                "rr_dim": rr_dim,
                "strategy": strategy,
                "decision_rule": rule_name,
                "multipliers": str(mult),
                "seed": args.seed,
                "best_epoch": best_ep,
                "epochs_run": epochs_run,
                "best_val_macro_f1_pct": best_vf1 * 100.0,
                "train_seconds": train_sec,
            })
            new_rows.append(ev)

        all_rows.extend(new_rows)
        # Keep canonical order
        order = {k: i for i, k in enumerate(RUN_SPECS.keys())}
        rule_ord = {"argmax": 0, "val_tuned_unconstrained": 1, "val_tuned_Nrec80": 2}
        all_rows.sort(key=lambda r: (order.get(r["run_id"], 99), r["seed"], rule_ord.get(r["decision_rule"], 9)))
        pd.DataFrame(all_rows).to_csv(OUT_CSV, index=False)

        r_arg, r_unc, r_con = new_rows
        print(
            f"[{rid:3s}|{strategy:16s}|rr={rr_mode:6s}] ep={best_ep:2d}/{epochs_run:2d} ({train_sec:5.1f}s) | "
            f"argmax: Acc={r_arg['accuracy_pct']:.2f} MF1={r_arg['macro_f1_pct']:.2f} BAcc={r_arg['balanced_accuracy_pct']:.2f} "
            f"S_rec={r_arg['S_recall_pct']:.2f} S_prec={r_arg['S_precision_pct']:.2f} S_F1={r_arg['S_f1_pct']:.2f} "
            f"V_F1={r_arg['V_f1_pct']:.2f} S_AP={r_arg['S_pr_auc_ap']:.4f} | "
            f"N>=80: MF1={r_con['macro_f1_pct']:.2f} S_rec={r_con['S_recall_pct']:.2f} m={r_con['multipliers']}",
            flush=True,
        )

    print(f"\nDone! Saved {OUT_CSV} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
