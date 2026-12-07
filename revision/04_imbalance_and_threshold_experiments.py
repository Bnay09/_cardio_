"""Step 4: Imbalance-handling, ECG augmentation, RR-interval ablation, and
validation-based threshold/multiplier tuning suite.

Directly addresses reviewer suggestions for mitigating S-class collapse while
keeping validation/test distributions strictly unaltered (no test leakage):

Strategies evaluated (configurable via `--strategies`):
1. `ce_unweighted`     : Unweighted Cross-Entropy baseline
2. `ce_sqrt`           : Square-root inverse-frequency weighted Cross-Entropy
3. `ce_inverse`        : Full inverse-frequency weighted Cross-Entropy
4. `focal_g1`          : Multi-class Focal Loss (gamma=1.0, sqrt alpha weights)
5. `focal_g2`          : Multi-class Focal Loss (gamma=2.0, sqrt alpha weights)
6. `cb_focal`          : Class-Balanced Focal Loss (Cui et al., beta=0.9999, gamma=2.0)
7. `logit_adjusted`    : Post-hoc/training Logit-Adjusted Cross-Entropy (Menon et al., tau=1.0)
8. `weighted_sampler`  : Unweighted CE + PyTorch WeightedRandomSampler (oversampling)
9. `ecg_aug`           : `ce_sqrt` + realistic training-only ECG augmentations
                         (amplitude scale ±10%, baseline wander sinusoid, small shift ±5 samples,
                          Gaussian noise sigma=0.015)
10. `focal_g2_aug`     : Combined Focal Loss (gamma=2.0) + ECG augmentations
11. `smote_svm`        : Classical RBF-SVM with training-only SMOTE oversampling (optional)

Every trained model is evaluated BOTH:
- With standard `argmax` decision rule
- With **validation-only tuned probability multipliers** `(1.0, m_S, m_V)` optimizing:
  (a) Unconstrained validation Macro-F1
  (b) Constrained validation Macro-F1 subject to `N_recall >= 0.80`

Optional RR-interval ablation (`--rr-mode`):
- `none`   : Pure waveform / STFT morphology (0 extra buffering delay beyond 600 ms post-R)
- `causal` : 3 causal rhythm features (`prev_rr`, causal `local_rr_past5`, `prev_rr / local_rr`)
             requiring ZERO additional post-R look-ahead!
- `full`   : 5 rhythm features adding `next_rr` and `next_rr / local_rr`
             (requires buffering until the subsequent R-peak).

Usage:
    python revision/04_imbalance_and_threshold_experiments.py \
        --backbone 2D_CNN_STFT --seeds 42 123 2026 --rr-mode none

Smoke test (synthetic data, isolated directory):
    python revision/04_imbalance_and_threshold_experiments.py \
        --smoke-test --out-dir /tmp/cardio_smoke_04
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models import BiLSTM, CNN2D, InceptionTime1D, ResNet18_1D, STFTPreprocessor

DEFAULT_DATA_DIR = ROOT / "outputs" / "datasets" / "resnet18_mlii_v1"
DEFAULT_OUT_DIR = ROOT / "outputs" / "revision_imbalance"
SAMPLING_RATE = 360.0

ALL_STRATEGIES = [
    "ce_unweighted",
    "ce_sqrt",
    "ce_inverse",
    "focal_g1",
    "focal_g2",
    "cb_focal",
    "logit_adjusted",
    "weighted_sampler",
    "ecg_aug",
    "focal_g2_aug",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------------
# Losses
# ------------------------------------------------------------------
class FocalLoss(nn.Module):
    """Multi-class Focal Loss: -alpha_t * (1 - p_t)^gamma * log(p_t)."""

    def __init__(
        self, alpha: torch.Tensor | None = None, gamma: float = 2.0
    ) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else None)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=1)
        p = log_p.exp()
        log_pt = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - pt).clamp(min=0.0) ** self.gamma) * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        return loss.mean()


class LogitAdjustedCELoss(nn.Module):
    """Logit-Adjusted Cross-Entropy (Menon et al., ICLR 2021)."""

    def __init__(self, class_priors: np.ndarray, tau: float = 1.0) -> None:
        super().__init__()
        adj = tau * np.log(np.maximum(class_priors, 1e-12))
        self.register_buffer("adjustment", torch.tensor(adj, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.adjustment.unsqueeze(0), targets)


def effective_number_weights(counts: np.ndarray, beta: float = 0.9999) -> np.ndarray:
    """Class-Balanced weighting factor (1 - beta) / (1 - beta^n_c) (Cui et al., 2019)."""
    eff = (1.0 - np.power(beta, np.maximum(counts, 1.0))) / (1.0 - beta)
    w = 1.0 / eff
    return w / w.mean()


# ------------------------------------------------------------------
# RR-Interval Feature Extraction (Causal vs. Full)
# ------------------------------------------------------------------
def compute_rr_features(
    record_ids: np.ndarray,
    sample_indices: np.ndarray,
    mode: str = "none",
    local_k: int = 5,
) -> np.ndarray | None:
    if mode == "none":
        return None
    n = len(record_ids)
    prev_rr = np.full(n, np.nan, dtype=np.float32)
    next_rr = np.full(n, np.nan, dtype=np.float32)
    local_rr_causal = np.full(n, np.nan, dtype=np.float32)
    local_rr_full = np.full(n, np.nan, dtype=np.float32)

    for rid in np.unique(record_ids):
        idx = np.flatnonzero(record_ids == rid)
        order = idx[np.argsort(sample_indices[idx])]
        s = sample_indices[order].astype(np.float64)
        if len(s) < 2:
            continue
        diffs = np.diff(s) / SAMPLING_RATE
        prev_rr[order[1:]] = diffs
        next_rr[order[:-1]] = diffs
        half = max(1, local_k // 2)
        for pos in range(len(order)):
            # Causal: strictly past RR intervals ending at current beat
            past = diffs[max(0, pos - local_k) : pos]
            past = past[np.isfinite(past) & (past > 0)]
            if len(past) > 0:
                local_rr_causal[order[pos]] = float(np.median(past))
            # Centered (non-causal)
            win = diffs[max(0, pos - half) : min(len(diffs), pos + half + 1)]
            win = win[np.isfinite(win) & (win > 0)]
            if len(win) > 0:
                local_rr_full[order[pos]] = float(np.median(win))

    if mode == "causal":
        ratio = np.divide(
            prev_rr,
            local_rr_causal,
            out=np.full(n, np.nan, dtype=np.float32),
            where=np.isfinite(local_rr_causal) & (local_rr_causal > 0),
        )
        return np.column_stack([prev_rr, local_rr_causal, ratio]).astype(np.float32)

    if mode == "full":
        pr = np.divide(
            prev_rr, local_rr_full,
            out=np.full(n, np.nan, dtype=np.float32),
            where=np.isfinite(local_rr_full) & (local_rr_full > 0),
        )
        nr = np.divide(
            next_rr, local_rr_full,
            out=np.full(n, np.nan, dtype=np.float32),
            where=np.isfinite(local_rr_full) & (local_rr_full > 0),
        )
        return np.column_stack([prev_rr, next_rr, local_rr_full, pr, nr]).astype(np.float32)
    raise ValueError(f"Unknown rr_mode: {mode}")


# ------------------------------------------------------------------
# Realistic Training-Only ECG Waveform Augmentation
# ------------------------------------------------------------------
def augment_ecg_wave(x: torch.Tensor) -> torch.Tensor:
    """Apply physiologically plausible ECG perturbations to a (2, 324) waveform.

    - Random amplitude scaling (±10%)
    - Random small temporal shift (±5 samples ≈ ±13.9 ms) with edge clamping
    - Random low-frequency baseline wander sinusoid (0.15–0.5 Hz, amp ≤ 0.08 std)
    - Additive Gaussian sensor noise (sigma = 0.015)
    """
    out = x.clone()
    # Amplitude scale
    scale = 1.0 + (torch.rand(1).item() * 0.2 - 0.1)
    out.mul_(scale)
    # Small circular/edge-padded shift
    shift = int(torch.randint(-5, 6, (1,)).item())
    if shift > 0:
        out = torch.cat([out[:, :1].expand(-1, shift), out[:, :-shift]], dim=1)
    elif shift < 0:
        s = -shift
        out = torch.cat([out[:, s:], out[:, -1:].expand(-1, s)], dim=1)
    # Low-frequency baseline wander
    if torch.rand(1).item() < 0.5:
        freq = 0.15 + torch.rand(1).item() * 0.35  # Hz
        phase = torch.rand(2, 1) * 2.0 * np.pi
        amp = torch.rand(2, 1) * 0.08
        t = torch.arange(out.shape[1], dtype=out.dtype).unsqueeze(0) / SAMPLING_RATE
        out = out + amp * torch.sin(2.0 * np.pi * freq * t + phase)
    # Additive Gaussian noise
    out = out + torch.randn_like(out) * 0.015
    return out


class ECGHybridDataset(Dataset):
    def __init__(
        self,
        X_raw: np.ndarray,
        y: np.ndarray,
        rr: np.ndarray | None,
        use_stft: bool,
        stft_pre: STFTPreprocessor | None,
        lead_mean: np.ndarray,
        lead_std: np.ndarray,
        augment: bool = False,
        base_noise: float = 0.0,
    ) -> None:
        self.y = torch.from_numpy(y.astype(np.int64))
        self.rr = torch.from_numpy(rr.astype(np.float32)) if rr is not None else None
        self.use_stft = use_stft
        self.stft_pre = stft_pre
        self.augment = augment
        self.base_noise = base_noise
        self.lm = torch.from_numpy(lead_mean).view(2, 1)
        self.ls = torch.from_numpy(lead_std).view(2, 1)

        if use_stft and not augment:
            assert stft_pre is not None
            self.X_cached = torch.from_numpy(stft_pre.transform_numpy(X_raw))
            self.X_raw = None
        else:
            self.X_cached = None
            self.X_raw = torch.from_numpy(X_raw.astype(np.float32))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        if self.X_cached is not None:
            x = self.X_cached[idx]
        else:
            xr = self.X_raw[idx]
            if self.use_stft:
                # Augment in normalized waveform space, then unnormalize slightly or pass directly
                xn = (xr - self.lm) / self.ls
                if self.augment:
                    xn = augment_ecg_wave(xn)
                # Convert augmented waveform back to raw scale for STFTPreprocessor
                xr_aug = xn * self.ls + self.lm
                x = self.stft_pre.transform_tensor(xr_aug.unsqueeze(0)).squeeze(0)
            else:
                x = (xr - self.lm) / self.ls
                if self.augment:
                    x = augment_ecg_wave(x)
                elif self.base_noise > 0:
                    x = x + torch.randn_like(x) * self.base_noise

        if self.rr is not None:
            return x, self.rr[idx], self.y[idx]
        return x, self.y[idx]


# ------------------------------------------------------------------
# Validation-Only Threshold / Multiplier Tuning
# ------------------------------------------------------------------
def tune_three_class_multipliers(
    val_probs: np.ndarray,
    val_true: np.ndarray,
    min_n_recall: float | None = None,
) -> tuple[tuple[float, float, float], dict]:
    """Grid search probability multipliers (1.0, m_S, m_V) strictly on validation."""
    ms_grid = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
    mv_grid = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]

    best = None
    best_mult = (1.0, 1.0, 1.0)
    for ms in ms_grid:
        for mv in mv_grid:
            scaled = val_probs * np.array([1.0, ms, mv], dtype=np.float64)[None, :]
            pred = scaled.argmax(axis=1)
            _, rec, _, _ = precision_recall_fscore_support(
                val_true, pred, labels=[0, 1, 2], zero_division=0
            )
            if min_n_recall is not None and rec[0] < min_n_recall:
                continue
            mf1 = float(f1_score(val_true, pred, labels=[0, 1, 2], average="macro", zero_division=0))
            bacc = float(rec.mean())
            key = (mf1, rec[1], bacc)
            if best is None or key > best["key"]:
                best = {
                    "key": key,
                    "val_macro_f1_pct": mf1 * 100.0,
                    "val_N_recall_pct": float(rec[0] * 100.0),
                    "val_S_recall_pct": float(rec[1] * 100.0),
                    "val_V_recall_pct": float(rec[2] * 100.0),
                }
                best_mult = (1.0, ms, mv)

    if best is None:
        # Fallback to identity multipliers if constraint unmet everywhere
        pred = val_probs.argmax(axis=1)
        _, rec, _, _ = precision_recall_fscore_support(val_true, pred, labels=[0, 1, 2], zero_division=0)
        best = {
            "val_macro_f1_pct": float(f1_score(val_true, pred, labels=[0, 1, 2], average="macro", zero_division=0) * 100.0),
            "val_N_recall_pct": float(rec[0] * 100.0),
            "val_S_recall_pct": float(rec[1] * 100.0),
            "val_V_recall_pct": float(rec[2] * 100.0),
        }
    else:
        best.pop("key", None)
    return best_mult, best


def eval_predictions(y_true: np.ndarray, probs: np.ndarray, mult: tuple[float, float, float]) -> dict:
    pred = (probs * np.asarray(mult)[None, :]).argmax(axis=1)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, pred, labels=[0, 1, 2], zero_division=0
    )
    out = {
        "accuracy_pct": float(accuracy_score(y_true, pred) * 100.0),
        "balanced_accuracy_pct": float(balanced_accuracy_score(y_true, pred) * 100.0),
        "macro_f1_pct": float(f1_score(y_true, pred, labels=[0, 1, 2], average="macro", zero_division=0) * 100.0),
        "N_precision_pct": float(prec[0] * 100.0),
        "N_recall_pct": float(rec[0] * 100.0),
        "N_f1_pct": float(f1[0] * 100.0),
        "S_precision_pct": float(prec[1] * 100.0),
        "S_recall_pct": float(rec[1] * 100.0),
        "S_f1_pct": float(f1[1] * 100.0),
        "V_precision_pct": float(prec[2] * 100.0),
        "V_recall_pct": float(rec[2] * 100.0),
        "V_f1_pct": float(f1[2] * 100.0),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1, 2]).tolist(),
    }
    for i, nm in enumerate(["N", "S", "V"]):
        yb = (y_true == i).astype(int)
        if len(np.unique(yb)) == 2:
            out[f"{nm}_roc_auc"] = float(roc_auc_score(yb, probs[:, i]))
            out[f"{nm}_pr_auc_ap"] = float(average_precision_score(yb, probs[:, i]))
    return out


def build_backbone(name: str, rr_dim: int) -> nn.Module:
    if name == "2D_CNN_STFT":
        return CNN2D(num_classes=3, rr_dim=rr_dim)
    if name == "InceptionTime":
        return InceptionTime1D(num_classes=3, rr_dim=rr_dim)
    if name == "ResNet18_1D":
        return ResNet18_1D(num_classes=3, rr_dim=rr_dim)
    if name == "BiLSTM":
        return BiLSTM(num_classes=3, rr_dim=rr_dim)
    raise ValueError(name)


def predict_probs(model: nn.Module, loader: DataLoader, has_rr: bool) -> np.ndarray:
    model.eval()
    ps = []
    with torch.inference_mode():
        for batch in loader:
            if has_rr:
                xb, rb, _ = batch
                logits = model(xb, rb)
            else:
                xb, _ = batch
                logits = model(xb)
            ps.append(torch.softmax(logits, dim=1).numpy())
    return np.concatenate(ps, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description="S-class imbalance & threshold tuning experiments")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument(
        "--backbone",
        choices=["2D_CNN_STFT", "ResNet18_1D", "InceptionTime", "BiLSTM"],
        default="2D_CNN_STFT",
    )
    ap.add_argument("--strategies", nargs="+", choices=ALL_STRATEGIES, default=ALL_STRATEGIES)
    ap.add_argument("--rr-mode", choices=["none", "causal", "full"], default="none")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        from revision.smoke_helper import get_splits
        splits = get_splits()
        strategies = args.strategies[:4] + ["ecg_aug", "weighted_sampler", "logit_adjusted", "cb_focal"]
        strategies = list(dict.fromkeys([s for s in strategies if s in ALL_STRATEGIES]))
        seeds = [42]
    else:
        splits = {}
        for nm in ("train", "validation", "test"):
            p = args.data_dir / f"{nm}_raw.npz"
            if not p.exists():
                raise FileNotFoundError(f"Missing {p}. Run experiments/33_build_two_lead_dataset.py first.")
            with np.load(p, allow_pickle=False) as d:
                splits[nm] = {k: d[k] for k in ("X", "y", "record_id", "sample_index")}
        strategies = args.strategies
        seeds = args.seeds

    # Fit training-only normalization & optional RR standardization
    X_tr = splits["train"]["X"].astype(np.float32)
    X_va = splits["validation"]["X"].astype(np.float32)
    X_te = splits["test"]["X"].astype(np.float32)
    y_tr = splits["train"]["y"].astype(np.int64)
    y_va = splits["validation"]["y"].astype(np.int64)
    y_te = splits["test"]["y"].astype(np.int64)

    lead_mean = X_tr.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    lead_std = np.maximum(X_tr.std(axis=(0, 2), dtype=np.float64), 1e-6).astype(np.float32)

    use_stft = args.backbone == "2D_CNN_STFT"
    stft_pre = STFTPreprocessor().fit(X_tr) if use_stft else None

    rr_tr = compute_rr_features(splits["train"]["record_id"], splits["train"]["sample_index"], args.rr_mode)
    rr_va = compute_rr_features(splits["validation"]["record_id"], splits["validation"]["sample_index"], args.rr_mode)
    rr_te = compute_rr_features(splits["test"]["record_id"], splits["test"]["sample_index"], args.rr_mode)
    rr_dim = 0
    if rr_tr is not None:
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        rr_tr = scl.fit_transform(imp.fit_transform(rr_tr)).astype(np.float32)
        rr_va = scl.transform(imp.transform(rr_va)).astype(np.float32)
        rr_te = scl.transform(imp.transform(rr_te)).astype(np.float32)
        rr_dim = rr_tr.shape[1]

    va_ds = ECGHybridDataset(X_va, y_va, rr_va, use_stft, stft_pre, lead_mean, lead_std, augment=False)
    te_ds = ECGHybridDataset(X_te, y_te, rr_te, use_stft, stft_pre, lead_mean, lead_std, augment=False)
    bs = 32 if args.smoke_test else 128
    va_loader = DataLoader(va_ds, batch_size=bs, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=bs, shuffle=False)

    counts = np.bincount(y_tr, minlength=3).astype(np.float64)
    priors = counts / counts.sum()
    inv_w = len(y_tr) / (3.0 * np.maximum(counts, 1.0))
    sqrt_w = np.sqrt(inv_w)
    cb_w = effective_number_weights(counts, beta=0.9999)

    rows = []
    for strategy in strategies:
        for seed in seeds:
            set_seed(seed)
            do_aug = strategy in ("ecg_aug", "focal_g2_aug")
            base_noise = 0.0 if (use_stft or do_aug) else 0.01
            tr_ds = ECGHybridDataset(
                X_tr, y_tr, rr_tr, use_stft, stft_pre, lead_mean, lead_std,
                augment=do_aug, base_noise=base_noise,
            )

            sampler = None
            shuffle = True
            if strategy == "weighted_sampler":
                sw = (1.0 / np.maximum(counts, 1.0))[y_tr]
                sampler = WeightedRandomSampler(
                    torch.as_tensor(sw, dtype=torch.double),
                    num_samples=len(y_tr),
                    replacement=True,
                )
                shuffle = False

            tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=shuffle, sampler=sampler)
            model = build_backbone(args.backbone, rr_dim)

            if strategy in ("ce_unweighted", "weighted_sampler"):
                criterion: nn.Module = nn.CrossEntropyLoss()
            elif strategy in ("ce_sqrt", "ecg_aug"):
                criterion = nn.CrossEntropyLoss(weight=torch.tensor(sqrt_w, dtype=torch.float32))
            elif strategy == "ce_inverse":
                criterion = nn.CrossEntropyLoss(weight=torch.tensor(inv_w, dtype=torch.float32))
            elif strategy == "focal_g1":
                criterion = FocalLoss(alpha=torch.tensor(sqrt_w, dtype=torch.float32), gamma=1.0)
            elif strategy in ("focal_g2", "focal_g2_aug"):
                criterion = FocalLoss(alpha=torch.tensor(sqrt_w, dtype=torch.float32), gamma=2.0)
            elif strategy == "cb_focal":
                criterion = FocalLoss(alpha=torch.tensor(cb_w, dtype=torch.float32), gamma=2.0)
            elif strategy == "logit_adjusted":
                criterion = LogitAdjustedCELoss(priors, tau=1.0)
            else:
                raise ValueError(strategy)

            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

            max_ep = 2 if args.smoke_test else (30 if use_stft else 20)
            patience = 2 if args.smoke_test else (6 if use_stft else 5)
            best_vf1, best_ep, stale, best_state = -1.0, 0, 0, None
            t0 = time.perf_counter()

            for ep in range(1, max_ep + 1):
                model.train()
                for batch in tr_loader:
                    opt.zero_grad(set_to_none=True)
                    if rr_dim > 0:
                        xb, rb, yb = batch
                        loss = criterion(model(xb, rb), yb)
                    else:
                        xb, yb = batch
                        loss = criterion(model(xb), yb)
                    loss.backward()
                    if args.backbone == "BiLSTM":
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                vp = predict_probs(model, va_loader, rr_dim > 0).argmax(axis=1)
                vf1 = float(f1_score(y_va, vp, labels=[0, 1, 2], average="macro", zero_division=0))
                sched.step(vf1)
                if vf1 > best_vf1:
                    best_vf1, best_ep, stale = vf1, ep, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    stale += 1
                if stale >= patience:
                    break

            train_sec = time.perf_counter() - t0
            model.load_state_dict(best_state)
            val_probs = predict_probs(model, va_loader, rr_dim > 0)
            test_probs = predict_probs(model, te_loader, rr_dim > 0)

            # Decision rules: argmax, unconstrained tuned, N_recall >= 0.80 tuned
            m_uncon, _ = tune_three_class_multipliers(val_probs, y_va, min_n_recall=None)
            m_const, _ = tune_three_class_multipliers(val_probs, y_va, min_n_recall=0.80)

            for rule_name, mult in [
                ("argmax", (1.0, 1.0, 1.0)),
                ("val_tuned_unconstrained", m_uncon),
                ("val_tuned_Nrec80", m_const),
            ]:
                ev = eval_predictions(y_te, test_probs, mult)
                ev.update({
                    "backbone": args.backbone,
                    "rr_mode": args.rr_mode,
                    "strategy": strategy,
                    "decision_rule": rule_name,
                    "multipliers": str(mult),
                    "seed": seed,
                    "best_epoch": best_ep,
                    "best_val_macro_f1_pct": best_vf1 * 100.0,
                    "train_seconds": train_sec,
                })
                rows.append(ev)

            print(
                f"[{args.backbone}|rr={args.rr_mode}] {strategy:17s} seed={seed} | "
                f"argmax MF1={rows[-3]['macro_f1_pct']:.2f}% S_rec={rows[-3]['S_recall_pct']:.2f}% | "
                f"tuned(N>=80) MF1={rows[-1]['macro_f1_pct']:.2f}% S_rec={rows[-1]['S_recall_pct']:.2f}%",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / f"imbalance_{args.backbone}_rr-{args.rr_mode}_per_seed.csv", index=False)

    num_cols = [
        "accuracy_pct", "balanced_accuracy_pct", "macro_f1_pct",
        "N_recall_pct", "S_precision_pct", "S_recall_pct", "S_f1_pct",
        "V_precision_pct", "V_recall_pct", "V_f1_pct", "S_pr_auc_ap", "train_seconds",
    ]
    present_cols = [c for c in num_cols if c in df.columns]
    agg = df.groupby(["backbone", "rr_mode", "strategy", "decision_rule"], sort=False)[present_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(
        args.out_dir / f"imbalance_{args.backbone}_rr-{args.rr_mode}_summary.csv", index=False
    )
    print(f"Saved imbalance ablation results to {args.out_dir}")


if __name__ == "__main__":
    main()
