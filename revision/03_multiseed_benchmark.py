"""Step 3: Strictly Fair Multi-Seed Benchmark for All Models (Binary & Three-Class).

Supports both `strict_fair` (DEFAULT) and `legacy_replica`, PLUS one-command
fair accuracy / Macro-F1 / S-class sensitivity enhancement presets applied
IDENTICALLY across all 8 models (classical ML, 1D waveform DL, and 2D STFT DL):

  Presets (`--preset`):
    * `custom`               : Use explicit CLI flags (default: strict_fair baseline).
    * `fair_baseline`        : Unfiltered, per-lead z-norm, no RR, ce_sqrt, no aug,
                               paper_ds1 (16/4 split) — pure morphology parity.
    * `fair_enhanced_causal` : Streaming-safe (+0 ms extra post-R buffer!) upgrade:
                               ecg_clean (0.5–40 Hz zero-phase Butterworth + 60 Hz notch),
                               beat_z normalization (inter-patient gain invariant),
                               10 strictly causal RR + relative-amplitude features,
                               RRFusionNet(32) / balanced Euclidean RR scaling,
                               logit_adjusted loss (tau=0.6), ecg_full shared aug
                               (minority_aug_factor=3), cosine+warmup LR (35 ep, pat=8),
                               stratified_ds1 split (use `--split-mode ds1_gkf5_ensemble`
                               to train on ALL 20 DS1 records / ALL 900 S beats!).
    * `fair_enhanced_full`   : Maximum Accuracy / Macro-F1 / S-recall (Holter/offline;
                               adds next-RR compensatory pause ratio & coupling sum ->
                               14 RR features; +1 beat lookahead noted in latency).

Key fairness guarantees (eliminating all 10 audited legacy confounds A1–A10):
  1. Identical 38-record (MLII + V1) inter-patient cohort; held-out DS2 (18 records,
     N = 41,889 beats) is NEVER touched for normalization, augmentation, early stopping,
     class-weight choice, or threshold/multiplier tuning.
  2. Identical signal filtering, waveform normalization, RR features, and shared
     physics-valid training augmentation BEFORE any model-specific transform.
  3. Identical class-weighting / imbalance loss family (`--loss-mode` / `--weight-scheme`).
     Under `--weight-scheme val_select`, EVERY model evaluates `{none, sqrt, inverse}`.
  4. Identical neural training budget, optimizer (AdamW), LR schedule, grad clipping,
     and early stopping (val Macro-F1) across ALL PyTorch models including `MLP_PyTorch`.
  5. Identical CPU `--threads` enforced on OpenMP/MKL/OpenBLAS, PyTorch, AND
     `RandomForestClassifier(n_jobs=threads)`.
  6. Identical paired split timing (`T_pre + T_model == T_e2e`) including active
     filtering, normalization, RR scaling, and STFT overhead.
  7. Identical validation-only / OOF operating-point calibration:
       - Binary: `default`, `val_max_macro_f1`, `val_max_bal_acc`, `val_joint_acc_f1`,
                 `val_spec95`, `val_sens80`
       - 3-Class: `default`, `val_max_macro_f1`, `val_max_bal_acc`,
                  `val_joint_acc_f1_s` (balances Acc + MF1 + S-F1 w/ N_rec >= 85%),
                  `val_s_rec_acc85` (max S recall w/ Acc >= 85%)
  8. Automated Holm–Bonferroni paired McNemar tests, 18-record DS2 Wilcoxon signed-rank
     tests, and 3D Pareto-dominance frontier flags.

Examples on local MIT-BIH (after `python experiments/33_build_two_lead_dataset.py`):
    # Fair baseline (pure morphology, exact paper 16/4 DS1 split)
    python revision/03_multiseed_benchmark.py --preset fair_baseline \
        --seeds 42 123 2026 7 99 --out-dir outputs/fair_baseline

    # Fair enhanced real-time streaming (+0 ms extra delay, all 8 models, all 900 S beats!)
    python revision/03_multiseed_benchmark.py --preset fair_enhanced_causal \
        --split-mode ds1_gkf5_ensemble --seeds 42 123 2026 7 99 \
        --out-dir outputs/fair_enhanced_causal_gkf5

    # Fair enhanced maximum performance (14 full RR incl. compensatory pause, Holter/offline)
    python revision/03_multiseed_benchmark.py --preset fair_enhanced_full \
        --split-mode ds1_gkf5_ensemble --seeds 42 123 2026 7 99 \
        --out-dir outputs/fair_enhanced_full_gkf5

Fast synthetic verification:
    python revision/03_multiseed_benchmark.py --smoke-test --preset fair_enhanced_causal \
        --out-dir /tmp/cardio_smoke_enh
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import platform
import random
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
import torch
import torch.nn as nn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models import (
    BiLSTM,
    CNN2D,
    InceptionTime1D,
    MLP1D,
    ResNet18_1D,
    STFTPreprocessor,
    build_mlp,
    build_random_forest,
    build_rbf_svm,
)
from src.fair_ecg_features import (
    ECGSignalFilter,
    RRFusionNet,
    apply_rr_scaler,
    apply_waveform_norm,
    build_fair_pytorch_loss,
    build_shared_augmented_train,
    compute_weights_array,
    concat_classical_features,
    extract_rr_and_rhythm_features,
    fit_rr_scaler,
    fit_waveform_norm,
    make_stratified_record_folds,
    rr_feature_names,
)

DEFAULT_DATA_DIR = ROOT / "outputs" / "datasets" / "resnet18_mlii_v1"
DEFAULT_OUT_DIR = ROOT / "outputs" / "revision_multiseed"

ALL_MODELS = [
    "RBF_SVM",
    "Random_Forest",
    "MLP",
    "MLP_PyTorch",
    "2D_CNN_STFT",
    "InceptionTime",
    "ResNet18_1D",
    "BiLSTM",
]
CLASSICAL_MODELS = {"RBF_SVM", "Random_Forest", "MLP"}
POST_R_BUFFER_MS = 216.0 / 360.0 * 1000.0  # 600.0 ms


def configure_threads(num_threads: int) -> None:
    t = str(max(1, int(num_threads)))
    for env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_var] = t
    torch.set_num_threads(max(1, int(num_threads)))


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_environment(num_threads: int) -> dict:
    cpu_model = platform.processor() or "Unknown"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "threads_enforced_all_models": num_threads,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "cuda_available": torch.cuda.is_available(),
        "post_r_buffer_delay_ms": POST_R_BUFFER_MS,
    }


def make_synthetic_splits(seed: int = 42) -> dict[str, dict]:
    """Generate small synthetic (N, 2, 324) ECG splits WITH realistic RR timing for smoke tests.

    STRICTLY FOR SOFTWARE VERIFICATION — never treat outputs as MIT-BIH results.
    """
    rng = np.random.default_rng(seed)

    def _split(n: int, rec_ids: list[str], probs: list[float]) -> dict:
        y = rng.choice([0, 1, 2], size=n, p=probs).astype(np.int64)
        # Ensure all 3 classes exist in every split
        y[:3] = [0, 1, 2]
        records = np.repeat(rec_ids, int(math.ceil(n / len(rec_ids))))[:n].astype("U3")
        samples = np.zeros(n, dtype=np.int64)
        X = rng.standard_normal((n, 2, 324)).astype(np.float32) * 0.20
        t = np.linspace(0, 1, 324, dtype=np.float32)
        qrs_narrow = np.exp(-((t - 0.33) / 0.025) ** 2)
        qrs_wide = np.exp(-((t - 0.33) / 0.075) ** 2)
        p_sinus = 0.16 * np.exp(-((t - 0.17) / 0.030) ** 2)
        p_ectopic = -0.14 * np.exp(-((t - 0.19) / 0.030) ** 2)

        for rid in rec_ids:
            idx = np.where(records == rid)[0]
            gain = float(rng.uniform(0.6, 1.6))  # simulate inter-patient gain shift
            base_rr = int(rng.uniform(270, 340))  # 0.75–0.94 s baseline RR
            pos = 500
            for k, gi in enumerate(idx):
                if k > 0:
                    if y[gi] == 1:
                        # Premature atrial contraction (shorter pre-RR, incomplete pause)
                        step = int(base_rr * rng.uniform(0.58, 0.76))
                    elif y[gi] == 2:
                        # Premature ventricular contraction (short pre-RR)
                        step = int(base_rr * rng.uniform(0.55, 0.75))
                    elif y[idx[k - 1]] == 2:
                        # Compensatory pause after PVC
                        step = int(base_rr * rng.uniform(1.25, 1.45))
                    elif y[idx[k - 1]] == 1:
                        # Incomplete non-compensatory pause after PAC
                        step = int(base_rr * rng.uniform(1.02, 1.16))
                    else:
                        step = int(base_rr * rng.uniform(0.94, 1.06))
                    pos += max(100, step)
                samples[gi] = pos
                drift = 0.25 * np.sin(2.0 * np.pi * 0.3 * t + rng.uniform(0, 6.28))
                if y[gi] == 0:
                    X[gi, 0] += gain * (qrs_narrow + p_sinus) + drift
                    X[gi, 1] += gain * (-0.5 * qrs_narrow) + 0.5 * drift
                elif y[gi] == 1:
                    X[gi, 0] += gain * (qrs_narrow + p_ectopic) + drift
                    X[gi, 1] += gain * (-0.48 * qrs_narrow) + 0.5 * drift
                else:
                    X[gi, 0] += gain * (1.45 * qrs_wide) + drift
                    X[gi, 1] += gain * (0.85 * qrs_wide) + 0.5 * drift
        return {"X": X, "y": y, "record_id": records, "sample_index": samples}

    return {
        "train": _split(200, ["101", "106", "108", "109", "112", "115", "118", "119"], [0.80, 0.08, 0.12]),
        "validation": _split(90, ["201", "209"], [0.78, 0.10, 0.12]),
        "test": _split(150, ["105", "200", "210", "232"], [0.80, 0.09, 0.11]),
    }


def load_real_splits(data_dir: Path) -> dict[str, dict]:
    splits = {}
    for name in ("train", "validation", "test"):
        path = data_dir / f"{name}_raw.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run `python experiments/33_build_two_lead_dataset.py` "
                f"first after placing MIT-BIH in `data/raw/mit-bih-arrhythmia-database-1.0.0/`."
            )
        with np.load(path, allow_pickle=False) as d:
            entry = {
                "X": d["X"].astype(np.float32),
                "y": d["y"].astype(np.int64),
                "record_id": d["record_id"].astype(str),
                "sample_index": d["sample_index"].astype(np.int64),
            }
            if "rr_prev_all" in d:
                entry["rr_prev_all"] = d["rr_prev_all"].astype(np.float32)
            if "rr_next_all" in d:
                entry["rr_next_all"] = d["rr_next_all"].astype(np.float32)
            splits[name] = entry
    r_tr, r_va, r_te = (set(splits[k]["record_id"]) for k in ("train", "validation", "test"))
    assert r_tr.isdisjoint(r_va) and r_tr.isdisjoint(r_te) and r_va.isdisjoint(r_te), (
        "Record overlap detected across train/validation/test splits!"
    )
    return splits


def _split_keys(sp: dict) -> list[str]:
    return [k for k in ("X", "y", "record_id", "sample_index", "rr_prev_all", "rr_next_all") if k in sp]


def merge_ds1(splits: dict[str, dict]) -> dict[str, np.ndarray]:
    keys = _split_keys(splits["train"])
    return {k: np.concatenate([splits["train"][k], splits["validation"][k]], axis=0) for k in keys}


def rebalance_ds1_record_split(splits: dict[str, dict], n_val_records: int = 4) -> dict[str, dict]:
    """Re-partition DS1 (train+val) record-wise into balanced train/val (DS2 untouched)."""
    ds1 = merge_ds1(splits)
    rec_ds1, y_ds1 = ds1["record_id"], ds1["y"]
    unique_recs = sorted(np.unique(rec_ds1).tolist())
    k_val = min(n_val_records, max(1, len(unique_recs) // 4))
    rec_counts = {r: np.bincount(y_ds1[rec_ds1 == r], minlength=3).astype(np.float64) for r in unique_recs}
    total_counts = np.maximum(np.bincount(y_ds1, minlength=3).astype(np.float64), 1.0)
    target_val_frac = k_val / len(unique_recs)

    best_combo, best_loss = None, float("inf")
    for combo in itertools.combinations(unique_recs, k_val):
        vc = sum(rec_counts[r] for r in combo)
        tc = total_counts - vc
        if np.any((total_counts >= 2) & ((vc < 1) | (tc < 1))):
            continue
        fracs = vc / total_counts
        loss = (
            abs(fracs[0] - target_val_frac)
            + 3.0 * abs(fracs[1] - target_val_frac)
            + 1.5 * abs(fracs[2] - target_val_frac)
        )
        if loss < best_loss:
            best_loss = loss
            best_combo = set(combo)

    if best_combo is None:
        return splits
    va_mask = np.isin(rec_ds1, list(best_combo))
    tr_mask = ~va_mask
    keys = _split_keys(ds1)
    return {
        "train": {k: ds1[k][tr_mask] for k in keys},
        "validation": {k: ds1[k][va_mask] for k in keys},
        "test": splits["test"],
    }


def scores_to_probs(model, X: np.ndarray, task: str) -> tuple[np.ndarray, np.ndarray]:
    default_pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X).astype(np.float64), default_pred
    if hasattr(model, "decision_function"):
        df_scores = np.asarray(model.decision_function(X), dtype=np.float64)
        if task == "binary":
            sig = 1.0 / (1.0 + np.exp(-np.clip(df_scores, -40.0, 40.0)))
            return np.stack([1.0 - sig, sig], axis=1), default_pred
        if df_scores.ndim == 2:
            e = np.exp(df_scores - df_scores.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True), default_pred
    k = 2 if task == "binary" else 3
    return np.eye(k, dtype=np.float64)[default_pred], default_pred


def tune_operating_points(
    y_val: np.ndarray, val_probs: np.ndarray, task: str
) -> dict[str, dict]:
    """Identical validation-only / OOF operating-point calibration for ALL models."""
    rules: dict[str, dict] = {}
    if task == "binary":
        pv = val_probs[:, 1]
        q_grid = np.unique(np.quantile(pv, np.linspace(0.01, 0.99, 120)))
        u_grid = np.linspace(0.02, 0.98, 97)
        grid = np.unique(np.concatenate([q_grid, u_grid, [0.5]]))

        best_mf1_t, best_mf1 = 0.5, -1.0
        best_ba_t, best_ba = 0.5, -1.0
        best_joint_t, best_joint = 0.5, -1.0
        spec95_t, spec95_sens = 0.5, -1.0
        sens80_t, sens80_spec = 0.5, -1.0
        fb_spec_t, fb_spec = 0.5, -1.0
        fb_sens_t, fb_sens = 0.5, -1.0

        neg_mask = y_val == 0
        pos_mask = y_val == 1
        n_neg = max(1, int(neg_mask.sum()))
        n_pos = max(1, int(pos_mask.sum()))
        n_tot = float(len(y_val))

        for thr in grid:
            yp = (pv >= thr).astype(np.int64)
            tp = float(np.sum(yp[pos_mask] == 1))
            tn = float(np.sum(yp[neg_mask] == 0))
            fp = n_neg - tn
            fn = n_pos - tp
            spec = tn / n_neg
            sens = tp / n_pos
            acc = (tp + tn) / n_tot
            ba = 0.5 * (spec + sens)
            f1_0 = (2.0 * tn / (2.0 * tn + fp + fn)) if (2.0 * tn + fp + fn) > 0 else 0.0
            f1_1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0
            mf1 = 0.5 * (f1_0 + f1_1)
            joint = 0.60 * mf1 + 0.40 * acc
            if mf1 > best_mf1:
                best_mf1, best_mf1_t = mf1, float(thr)
            if ba > best_ba:
                best_ba, best_ba_t = ba, float(thr)
            if joint > best_joint:
                best_joint, best_joint_t = joint, float(thr)
            if spec >= 0.95 and sens > spec95_sens:
                spec95_sens, spec95_t = sens, float(thr)
            if spec > fb_spec:
                fb_spec, fb_spec_t = spec, float(thr)
            if sens >= 0.80 and spec > sens80_spec:
                sens80_spec, sens80_t = spec, float(thr)
            if sens > fb_sens:
                fb_sens, fb_sens_t = sens, float(thr)

        if spec95_sens < 0:
            spec95_t = fb_spec_t
        if sens80_spec < 0:
            sens80_t = fb_sens_t

        for rname, thr in [
            ("val_max_macro_f1", best_mf1_t),
            ("val_max_bal_acc", best_ba_t),
            ("val_joint_acc_f1", best_joint_t),
            ("val_spec95", spec95_t),
            ("val_sens80", sens80_t),
        ]:
            rules[rname] = {
                "params": f"thr={thr:.4f}",
                "predict": (lambda p, t=thr: (p[:, 1] >= t).astype(np.int64)),
            }
    else:
        m_grid = np.geomspace(0.08, 25.0, 48)
        y3 = y_val * 3
        n_tot = float(len(y_val))

        def _score_3c(yp: np.ndarray, obj: str) -> float:
            cm = np.bincount(y3 + yp, minlength=9).reshape(3, 3)
            tp = np.diag(cm).astype(np.float64)
            rs = cm.sum(axis=1).astype(np.float64)
            cs = cm.sum(axis=0).astype(np.float64)
            denom = rs + cs
            f1s = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
            recs = np.where(rs > 0, tp / np.maximum(rs, 1.0), 0.0)
            if obj == "mf1":
                return float(f1s.mean())
            if obj == "bacc":
                return float(recs[rs > 0].mean()) if np.any(rs > 0) else 0.0
            acc = float(tp.sum() / n_tot)
            if obj == "joint":
                # Simultaneously optimizes Macro-F1, S-class F1, and Accuracy while guarding N_recall >= 85%
                penalty = max(0.0, 0.85 - float(recs[0])) * 1.5
                return 0.45 * float(f1s.mean()) + 0.35 * float(f1s[1]) + 0.20 * acc - penalty
            if obj == "s_rec_acc85":
                # Maximize S recall subject to overall Accuracy >= 85% (with soft penalty below)
                s_rec = float(recs[1])
                if acc >= 0.85:
                    return 1.0 + s_rec + 0.15 * float(f1s[1])
                return acc - 0.85 + 0.25 * s_rec
            raise ValueError(obj)

        for rname, obj in [
            ("val_max_macro_f1", "mf1"),
            ("val_max_bal_acc", "bacc"),
            ("val_joint_acc_f1_s", "joint"),
            ("val_s_rec_acc85", "s_rec_acc85"),
        ]:
            mult = np.array([1.0, 1.0, 1.0], dtype=np.float64)
            best_score = _score_3c(val_probs.argmax(axis=1), obj)
            for _pass in range(2):
                for cls_idx in (1, 2):
                    best_m = mult[cls_idx]
                    for cand in m_grid:
                        m_try = mult.copy()
                        m_try[cls_idx] = cand
                        yp = (val_probs * m_try[None, :]).argmax(axis=1)
                        sc = _score_3c(yp, obj)
                        if sc > best_score:
                            best_score = sc
                            best_m = float(cand)
                    mult[cls_idx] = best_m
            mf = mult.copy()
            rules[rname] = {
                "params": f"m=[1.00,{mf[1]:.2f},{mf[2]:.2f}]",
                "predict": (lambda p, m=mf: (p * m[None, :]).argmax(axis=1).astype(np.int64)),
            }
    return rules


def compute_all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None, task: str
) -> dict:
    labels = [0, 1] if task == "binary" else [0, 1, 2]
    names = ["N", "SV"] if task == "binary" else ["N", "S", "V"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = int(cm.sum())
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    gmean = float(np.prod(np.maximum(rec, 0.0)) ** (1.0 / len(rec)) * 100.0)
    macro_f2 = float(fbeta_score(y_true, y_pred, beta=2.0, labels=labels, average="macro", zero_division=0) * 100.0)

    out = {
        "test_beats": total,
        "accuracy_pct": float(accuracy_score(y_true, y_pred) * 100.0),
        "balanced_accuracy_pct": float(balanced_accuracy_score(y_true, y_pred) * 100.0),
        "g_mean_pct": gmean,
        "macro_precision_pct": float(np.mean(prec) * 100.0),
        "macro_recall_pct": float(np.mean(rec) * 100.0),
        "macro_f1_pct": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0) * 100.0),
        "macro_f2_pct": macro_f2,
        "weighted_f1_pct": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0) * 100.0),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "confusion_matrix": json.dumps(cm.tolist()),
    }
    for i, nm in enumerate(names):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - (tp + fp + fn)
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        out[f"{nm}_precision_pct"] = float(prec[i] * 100.0)
        out[f"{nm}_recall_pct"] = float(rec[i] * 100.0)
        out[f"{nm}_specificity_pct"] = float(spec * 100.0)
        out[f"{nm}_f1_pct"] = float(f1[i] * 100.0)
        out[f"{nm}_support"] = int(sup[i])
    if task == "binary":
        out["SV_f2_pct"] = float(fbeta_score(y_true, y_pred, beta=2.0, pos_label=1, zero_division=0) * 100.0)
    if probs is not None:
        if task == "binary":
            pos_score = probs[:, 1] if probs.ndim == 2 else probs
            if len(np.unique(y_true)) == 2:
                out["roc_auc"] = float(roc_auc_score(y_true, pos_score))
                out["pr_auc_ap"] = float(average_precision_score(y_true, pos_score))
        else:
            rocs, prs = [], []
            for i, nm in enumerate(names):
                yb = (y_true == i).astype(int)
                if len(np.unique(yb)) == 2 and probs.ndim == 2 and probs.shape[1] == 3:
                    ra = float(roc_auc_score(yb, probs[:, i]))
                    pa = float(average_precision_score(yb, probs[:, i]))
                    out[f"{nm}_roc_auc"] = ra
                    out[f"{nm}_pr_auc_ap"] = pa
                    rocs.append(ra)
                    prs.append(pa)
            if rocs:
                out["macro_roc_auc"] = float(np.mean(rocs))
                out["macro_pr_auc_ap"] = float(np.mean(prs))
    return out


def compute_per_record_metrics(
    record_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
    probs: np.ndarray | None, task: str, model_name: str, seed: int,
) -> list[dict]:
    rows = []
    names = ["N", "SV"] if task == "binary" else ["N", "S", "V"]
    for rid in sorted(np.unique(record_ids)):
        mask = record_ids == rid
        yt, yp = y_true[mask], y_pred[mask]
        present = sorted(np.unique(yt).tolist())
        rec_per_cls = {}
        for i, nm in enumerate(names):
            cnt = int(np.sum(yt == i))
            rec_per_cls[f"{nm}_count"] = cnt
            rec_per_cls[f"{nm}_recall_pct"] = (
                float(np.mean(yp[yt == i] == i) * 100.0) if cnt > 0 else float("nan")
            )
        bal = float(np.nanmean([rec_per_cls[f"{nm}_recall_pct"] for nm in names]))
        mf1_present = float(f1_score(yt, yp, labels=present, average="macro", zero_division=0) * 100.0)
        row = {
            "task": task, "model": model_name, "seed": seed,
            "record_id": str(rid), "n_beats": int(mask.sum()),
            "accuracy_pct": float(accuracy_score(yt, yp) * 100.0),
            "balanced_accuracy_present_pct": bal,
            "macro_f1_present_pct": mf1_present,
            **rec_per_cls,
        }
        if task == "binary" and probs is not None and len(present) == 2:
            ps = probs[mask, 1] if probs.ndim == 2 else probs[mask]
            row["roc_auc"] = float(roc_auc_score(yt, ps))
            row["pr_auc_ap"] = float(average_precision_score(yt, ps))
        rows.append(row)
    return rows


def paired_latency_stats(pre_fn, mod_fn, batch_size: int, warmup: int, repeats: int) -> dict[str, float]:
    """Paired split timing inside every iteration: T_pre + T_model == T_e2e."""
    for _ in range(warmup):
        z = pre_fn()
        mod_fn(z)
    tp, tm, te = [], [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        z = pre_fn()
        t1 = time.perf_counter()
        mod_fn(z)
        t2 = time.perf_counter()
        tp.append((t1 - t0) * 1000.0 / batch_size)
        tm.append((t2 - t1) * 1000.0 / batch_size)
        te.append((t2 - t0) * 1000.0 / batch_size)
    med_pre = float(np.median(tp))
    med_mod = float(np.median(tm))
    med_e2e = float(np.median(te))
    return {
        "pre_med_ms": med_pre,
        "mod_med_ms": med_mod,
        "e2e_med_ms": med_e2e,
        "e2e_mean_ms": float(np.mean(te)),
        "e2e_std_ms": float(np.std(te, ddof=1)) if len(te) > 1 else 0.0,
        "e2e_p95_ms": float(np.percentile(te, 95)),
        "pre_share_pct": (med_pre / med_e2e * 100.0) if med_e2e > 0 else 0.0,
    }


class WaveRRDataset(Dataset):
    def __init__(
        self, X: np.ndarray, rr: np.ndarray, y: np.ndarray, online_noise_std: float = 0.0
    ) -> None:
        self.X = torch.from_numpy(X)
        self.rr = torch.from_numpy(rr)
        self.y = torch.from_numpy(y)
        self.online_noise_std = online_noise_std

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        x = self.X[idx]
        if self.online_noise_std > 0.0:
            x = x + torch.randn_like(x) * self.online_noise_std
        return x, self.rr[idx], self.y[idx]


def build_pytorch_model(
    model_name: str, num_classes: int, rr_dim: int = 0, rr_embed_dim: int = 32
) -> nn.Module:
    eff_rr = rr_embed_dim if (rr_dim > 0 and rr_embed_dim > 0) else rr_dim
    if model_name == "MLP_PyTorch":
        bb = MLP1D(in_features=648, hidden_dims=(128, 64), num_classes=num_classes, rr_dim=eff_rr)
    elif model_name == "2D_CNN_STFT":
        bb = CNN2D(num_classes=num_classes, rr_dim=eff_rr)
    elif model_name == "InceptionTime":
        bb = InceptionTime1D(num_classes=num_classes, rr_dim=eff_rr)
    elif model_name == "ResNet18_1D":
        bb = ResNet18_1D(num_classes=num_classes, rr_dim=eff_rr)
    elif model_name == "BiLSTM":
        bb = BiLSTM(num_classes=num_classes, rr_dim=eff_rr)
    else:
        raise ValueError(f"Unknown PyTorch model: {model_name}")
    if rr_dim > 0 and rr_embed_dim > 0:
        return RRFusionNet(bb, rr_dim=rr_dim, rr_embed_dim=rr_embed_dim, dropout=0.1)
    return bb


def _resolve_candidates(model_name: str, task: str, args: argparse.Namespace) -> list[str]:
    if args.protocol == "legacy_replica":
        if model_name in CLASSICAL_MODELS:
            return ["ce_none", "ce_inverse"]
        return ["ce_sqrt"] if (task == "binary" or model_name == "2D_CNN_STFT") else ["ce_inverse"]
    if args.loss_mode is not None:
        return [args.loss_mode]
    if args.weight_scheme == "val_select":
        return ["ce_none", "ce_sqrt", "ce_inverse"]
    return [f"ce_{args.weight_scheme}"]


def _prepare_fold_data(
    tr_raw: dict, va_raw: dict, te_raw: dict,
    task: str, seed: int, args: argparse.Namespace,
) -> dict:
    """Apply IDENTICAL filter, normalization, RR extraction, scaling, & augmentation for a fold."""
    t0 = time.perf_counter()
    num_classes = 2 if task == "binary" else 3
    conv = (lambda y: (y != 0).astype(np.int64)) if task == "binary" else (lambda y: y)
    y_tr = conv(tr_raw["y"])
    y_va = conv(va_raw["y"])
    y_te = conv(te_raw["y"])

    sig_filter = ECGSignalFilter(mode=args.filter_mode if args.protocol == "strict_fair" else "none")
    Xf_tr = sig_filter.transform(tr_raw["X"])
    Xf_va = sig_filter.transform(va_raw["X"])
    Xf_te = sig_filter.transform(te_raw["X"])

    # Clean physiological RR, relative-amplitude & causal template descriptors BEFORE beat_z!
    rr_mode = args.rr_mode if args.protocol == "strict_fair" else "none"
    rr_tr_raw = extract_rr_and_rhythm_features(
        tr_raw["record_id"], tr_raw["sample_index"], Xf_tr, mode=rr_mode,
        rr_prev_all=tr_raw.get("rr_prev_all"), rr_next_all=tr_raw.get("rr_next_all"),
    )
    rr_va_raw = extract_rr_and_rhythm_features(
        va_raw["record_id"], va_raw["sample_index"], Xf_va, mode=rr_mode,
        rr_prev_all=va_raw.get("rr_prev_all"), rr_next_all=va_raw.get("rr_next_all"),
    )
    rr_te_raw = extract_rr_and_rhythm_features(
        te_raw["record_id"], te_raw["sample_index"], Xf_te, mode=rr_mode,
        rr_prev_all=te_raw.get("rr_prev_all"), rr_next_all=te_raw.get("rr_next_all"),
    )
    rr_scaler = fit_rr_scaler(rr_tr_raw)
    rr_tr = apply_rr_scaler(rr_tr_raw, rr_scaler)
    rr_va = apply_rr_scaler(rr_va_raw, rr_scaler)
    rr_te = apply_rr_scaler(rr_te_raw, rr_scaler)

    # Optional record-stratified Normal-class cap on TRAINING SPLIT ONLY (matches config.py NORMAL_CLASS_CAPS)
    if args.protocol == "strict_fair" and args.normal_cap is not None and args.normal_cap > 0:
        rng_cap = np.random.default_rng(seed + 7717)
        n_idx = np.where(y_tr == 0)[0]
        non_n_idx = np.where(y_tr != 0)[0]
        if len(n_idx) > args.normal_cap:
            rec_n = tr_raw["record_id"][n_idx]
            urecs = sorted(np.unique(rec_n).tolist())
            chosen_n = []
            # Proportional allocation across all training patient records (min 1 per record)
            rem = args.normal_cap
            for ui, r in enumerate(urecs):
                r_pool = n_idx[rec_n == r]
                if ui == len(urecs) - 1:
                    k_take = min(len(r_pool), max(1, rem))
                else:
                    k_take = min(len(r_pool), max(1, int(round(args.normal_cap * len(r_pool) / len(n_idx)))))
                chosen_n.append(rng_cap.choice(r_pool, size=k_take, replace=False))
                rem -= k_take
            keep_n = np.concatenate(chosen_n)
            if len(keep_n) > args.normal_cap:
                keep_n = rng_cap.choice(keep_n, size=args.normal_cap, replace=False)
            keep_all = np.sort(np.concatenate([keep_n, non_n_idx]))
            Xf_tr = Xf_tr[keep_all]
            y_tr = y_tr[keep_all]
            rr_tr = rr_tr[keep_all]

    # Optional additive raw Gaussian noise (identical across all models)
    if args.protocol == "strict_fair" and args.noise_std > 0.0:
        rng_n = np.random.default_rng(seed + 10007)
        Xf_tr = (Xf_tr + rng_n.normal(0.0, args.noise_std, size=Xf_tr.shape).astype(np.float32)).astype(np.float32)

    # Shared physics-valid ECG augmentation (applied strictly to training split BEFORE any model!)
    if args.protocol == "strict_fair" and (args.aug_mode != "none" or args.minority_aug_factor > 0):
        Xf_tr_aug, y_tr_aug, rr_tr_aug = build_shared_augmented_train(
            Xf_tr, y_tr, rr_tr, num_classes=num_classes,
            aug_mode=args.aug_mode,
            minority_aug_factor=args.minority_aug_factor,
            max_extra_total=80 if args.smoke_test else args.max_aug_extra,
            seed=seed,
        )
    else:
        Xf_tr_aug, y_tr_aug, rr_tr_aug = Xf_tr, y_tr, rr_tr

    # Fit waveform normalization strictly on CLEAN training data
    norm_mode = "lead_z" if args.norm_mode == "per_model_default" else args.norm_mode
    norm_state = fit_waveform_norm(Xf_tr, norm_mode)

    return {
        "sig_filter": sig_filter,
        "norm_state": norm_state,
        "rr_scaler": rr_scaler,
        "rr_dim": int(rr_tr.shape[1]),
        "Xf_tr_clean": Xf_tr,
        "Xf_tr": Xf_tr_aug, "y_tr": y_tr_aug, "rr_tr": rr_tr_aug,
        "Xf_va": Xf_va, "y_va": y_va, "rr_va": rr_va,
        "Xf_te": Xf_te, "y_te": y_te, "rr_te": rr_te,
        "rr_te_raw": rr_te_raw,
        "X_te_unfiltered": te_raw["X"],
        "prep_seconds": time.perf_counter() - t0,
    }


def _fit_single_classical(
    family: str, task: str, seed: int, fd: dict, args: argparse.Namespace,
    measure_latency: bool, ckpt_path: Path | None,
) -> dict:
    set_all_seeds(seed)
    num_classes = 2 if task == "binary" else 3
    labels = list(range(num_classes))

    use_legacy_scaler = (args.protocol == "legacy_replica" or args.norm_mode == "per_model_default")
    if use_legacy_scaler:
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        Xn_tr = scaler.fit_transform(imputer.fit_transform(fd["Xf_tr"].reshape(len(fd["y_tr"]), 648))).reshape(-1, 2, 324).astype(np.float32)
        Xn_va = scaler.transform(imputer.transform(fd["Xf_va"].reshape(len(fd["y_va"]), 648))).reshape(-1, 2, 324).astype(np.float32)
        Xn_te = scaler.transform(imputer.transform(fd["Xf_te"].reshape(len(fd["y_te"]), 648))).reshape(-1, 2, 324).astype(np.float32)
        def _pre_wave(arr3d):
            return scaler.transform(imputer.transform(arr3d.reshape(len(arr3d), 648))).reshape(-1, 2, 324).astype(np.float32)
        pre_meta = {"imputer": imputer, "scaler": scaler}
    else:
        ns = fd["norm_state"]
        Xn_tr = apply_waveform_norm(fd["Xf_tr"], ns)
        Xn_va = apply_waveform_norm(fd["Xf_va"], ns)
        Xn_te = apply_waveform_norm(fd["Xf_te"], ns)
        def _pre_wave(arr3d):
            return apply_waveform_norm(fd["sig_filter"].transform(arr3d), ns)
        pre_meta = {"norm_state": ns}

    alpha = args.rr_balance_alpha if fd["rr_dim"] > 0 else 0.0
    X_tr = concat_classical_features(Xn_tr, fd["rr_tr"], rr_balance_alpha=alpha)
    X_va = concat_classical_features(Xn_va, fd["rr_va"], rr_balance_alpha=alpha)
    X_te = concat_classical_features(Xn_te, fd["rr_te"], rr_balance_alpha=alpha)

    candidates = _resolve_candidates(family, task, args)
    best = None
    total_train_sec = 0.0
    for lmode in candidates:
        cw = compute_weights_array(fd["y_tr"], num_classes, lmode)
        sw = cw[fd["y_tr"]] if lmode != "ce_none" else None
        rf_jobs = args.train_threads if args.protocol == "strict_fair" else (1 if args.smoke_test else -1)
        if family == "RBF_SVM":
            model = build_rbf_svm(weighted=False, seed=seed)
        elif family == "Random_Forest":
            model = build_random_forest(weighted=False, seed=seed, n_jobs=rf_jobs)
        else:
            model = build_mlp(seed=seed, max_iter=6 if args.smoke_test else 60)

        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if sw is None:
                model.fit(X_tr, fd["y_tr"])
            else:
                model.fit(X_tr, fd["y_tr"], sample_weight=sw)
        dt = time.perf_counter() - t0
        total_train_sec += dt

        vp, vpred = scores_to_probs(model, X_va, task)
        vf1 = float(f1_score(fd["y_va"], vpred, labels=labels, average="macro", zero_division=0))
        if best is None or vf1 > best["val_macro_f1"]:
            best = {"scheme": lmode, "model": model, "val_probs": vp, "val_macro_f1": vf1, "train_sec": dt}

    model = best["model"]
    te_probs, te_pred = scores_to_probs(model, X_te, task)

    size_mb = float("nan")
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "pre": pre_meta, "rr_scaler": fd["rr_scaler"]}, ckpt_path)
        size_mb = ckpt_path.stat().st_size / (1024 ** 2)
        if args.smoke_test:
            ckpt_path.unlink(missing_ok=True)

    raw_fp32_mb = float("nan")
    if family == "RBF_SVM":
        cval, cunit = int(len(model.support_)), "support_vectors"
        raw_fp32_mb = (model.support_vectors_.size + model.dual_coef_.size + model.intercept_.size) * 4.0 / (1024 ** 2)
    elif family == "Random_Forest":
        cval, cunit = int(sum(est.tree_.node_count for est in model.estimators_)), "tree_nodes"
    else:
        cval, cunit = int(sum(w.size for w in model.coefs_ + model.intercepts_)), "trainable_params"
        raw_fp32_mb = cval * 4.0 / (1024 ** 2)

    lat1 = lat128 = None
    if measure_latency:
        configure_threads(args.threads)
        if family == "Random_Forest":
            model.n_jobs = args.threads
        b1_x = fd["X_te_unfiltered"][:1].copy()
        b1_r = fd["rr_te_raw"][:1].copy()
        bn = min(128, len(fd["X_te_unfiltered"]))
        b128_x = fd["X_te_unfiltered"][:bn].copy()
        b128_r = fd["rr_te_raw"][:bn].copy()
        rs = fd["rr_scaler"]
        lat1 = paired_latency_stats(
            lambda: concat_classical_features(_pre_wave(b1_x), apply_rr_scaler(b1_r, rs), alpha),
            lambda z: model.predict(z), 1, args.warmup_b1, args.repeats_b1,
        )
        lat128 = paired_latency_stats(
            lambda: concat_classical_features(_pre_wave(b128_x), apply_rr_scaler(b128_r, rs), alpha),
            lambda z: model.predict(z), bn, args.warmup_b128, args.repeats_b128,
        )

    return {
        "scheme": best["scheme"], "val_trials": len(candidates),
        "val_probs": best["val_probs"], "val_macro_f1": best["val_macro_f1"],
        "te_probs": te_probs, "te_pred": te_pred, "best_epoch": float("nan"),
        "train_sec": best["train_sec"], "total_search_sec": total_train_sec,
        "cval": cval, "cunit": cunit, "raw_fp32_mb": raw_fp32_mb,
        "size_mb": size_mb, "lat1": lat1, "lat128": lat128,
    }


def _fit_single_deep(
    model_name: str, task: str, seed: int, fd: dict, args: argparse.Namespace,
    measure_latency: bool, ckpt_path: Path | None,
) -> dict:
    set_all_seeds(seed)
    device = torch.device("cpu")
    num_classes = 2 if task == "binary" else 3
    labels = list(range(num_classes))
    rr_dim = fd["rr_dim"]
    rr_emb = args.rr_embed_dim if rr_dim > 0 else 0

    online_noise = 0.0 if args.protocol == "strict_fair" else (0.0 if model_name in ("2D_CNN_STFT", "MLP_PyTorch") else 0.01)

    ns = fd["norm_state"]
    Xn_tr_clean = apply_waveform_norm(fd["Xf_tr_clean"], ns)
    Xn_tr = apply_waveform_norm(fd["Xf_tr"], ns)
    Xn_va = apply_waveform_norm(fd["Xf_va"], ns)
    Xn_te = apply_waveform_norm(fd["Xf_te"], ns)

    stft_pre = None
    if model_name == "2D_CNN_STFT":
        # Note: Xn_tr_clean is already normalized via the shared `norm_state` (lead_z or beat_z)!
        stft_pre = STFTPreprocessor(n_fft=64, hop_length=16, image_size=32).fit(Xn_tr_clean)
        Xin_tr = stft_pre.transform_numpy(Xn_tr)
        Xin_va = stft_pre.transform_numpy(Xn_va)
        Xin_te = stft_pre.transform_numpy(Xn_te)
    else:
        Xin_tr, Xin_va, Xin_te = Xn_tr, Xn_va, Xn_te

    if args.protocol == "strict_fair":
        max_epochs = 2 if args.smoke_test else args.max_epochs
        patience = 2 if args.smoke_test else args.patience
        sched_kind = args.scheduler
        clip_grad = True
    else:
        if model_name == "2D_CNN_STFT":
            max_epochs, patience, sched_kind, clip_grad = (2, 2, "plateau", False) if args.smoke_test else (30, 6, "plateau", False)
        elif model_name == "ResNet18_1D":
            max_epochs, patience, sched_kind, clip_grad = (2, 2, "none", False) if args.smoke_test else (20, 5, "none", False)
        elif model_name == "BiLSTM":
            max_epochs, patience, sched_kind, clip_grad = (2, 2, "none", True) if args.smoke_test else (15, 4, "none", True)
        else:
            max_epochs, patience, sched_kind, clip_grad = (2, 2, "none", False) if args.smoke_test else (15, 4, "none", False)

    batch_size = 32 if args.smoke_test else args.batch_size
    va_loader = DataLoader(WaveRRDataset(Xin_va, fd["rr_va"], fd["y_va"], 0.0), batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(WaveRRDataset(Xin_te, fd["rr_te"], fd["y_te"], 0.0), batch_size=batch_size, shuffle=False)

    candidates = _resolve_candidates(model_name, task, args)
    best = None
    total_train_sec = 0.0

    for lmode in candidates:
        set_all_seeds(seed)
        g = torch.Generator().manual_seed(seed)
        tr_loader = DataLoader(
            WaveRRDataset(Xin_tr, fd["rr_tr"], fd["y_tr"], online_noise),
            batch_size=batch_size, shuffle=True, generator=g,
        )
        model = build_pytorch_model(model_name, num_classes, rr_dim=rr_dim, rr_embed_dim=rr_emb).to(device)
        criterion = build_fair_pytorch_loss(lmode, fd["y_tr"], num_classes, tau=args.logit_adj_tau).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        if sched_kind == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
        elif sched_kind == "cosine":
            warmup_ep = min(2, max(1, max_epochs // 10))
            def _lr_lambda(ep: int) -> float:
                if ep < warmup_ep:
                    return float(ep + 1) / float(warmup_ep)
                prog = (ep - warmup_ep) / max(1, max_epochs - warmup_ep)
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        else:
            scheduler = None

        best_f1, best_ep, stale = -1.0, 0, 0
        best_state, best_vp = None, None
        t0 = time.perf_counter()

        for epoch in range(1, max_epochs + 1):
            model.train()
            for xb, rb, yb in tr_loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16_train):
                    logits = model(xb, rb) if rr_dim > 0 else model(xb)
                    loss = criterion(logits.float(), yb)
                loss.backward()
                if clip_grad:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            model.eval()
            vp_list, vt_list = [], []
            with torch.inference_mode():
                for xb, rb, yb in va_loader:
                    logits = model(xb, rb) if rr_dim > 0 else model(xb)
                    vp_list.append(torch.softmax(logits, dim=1).numpy())
                    vt_list.append(yb.numpy())
            v_probs = np.concatenate(vp_list, axis=0)
            v_true = np.concatenate(vt_list, axis=0)
            vf1 = float(f1_score(v_true, v_probs.argmax(axis=1), labels=labels, average="macro", zero_division=0))

            if sched_kind == "plateau" and scheduler is not None:
                scheduler.step(vf1)
            elif sched_kind == "cosine" and scheduler is not None:
                scheduler.step()

            if vf1 > best_f1:
                best_f1, best_ep, stale = vf1, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
                best_vp = v_probs
            else:
                stale += 1
            if stale >= patience:
                break

        dt = time.perf_counter() - t0
        total_train_sec += dt
        if best is None or best_f1 > best["val_macro_f1"]:
            best = {
                "scheme": lmode, "state": best_state, "best_ep": best_ep,
                "val_probs": best_vp.astype(np.float64), "val_macro_f1": best_f1, "train_sec": dt,
            }

    model = build_pytorch_model(model_name, num_classes, rr_dim=rr_dim, rr_embed_dim=rr_emb).to(device)
    model.load_state_dict(best["state"])
    model.eval()

    size_mb = float("nan")
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best["state"], ckpt_path)
        size_mb = ckpt_path.stat().st_size / (1024 ** 2)
        if args.smoke_test:
            ckpt_path.unlink(missing_ok=True)

    p_list = []
    with torch.inference_mode():
        for xb, rb, _ in te_loader:
            logits = model(xb, rb) if rr_dim > 0 else model(xb)
            p_list.append(torch.softmax(logits, dim=1).numpy())
    te_probs = np.concatenate(p_list, axis=0).astype(np.float64)
    te_pred = te_probs.argmax(axis=1).astype(np.int64)

    params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    bufs = int(sum(b.numel() for b in model.buffers() if b.is_floating_point()))
    raw_fp32_mb = (params + bufs) * 4.0 / (1024 ** 2)

    lat1 = lat128 = None
    if measure_latency:
        configure_threads(args.threads)
        b1_x = fd["X_te_unfiltered"][:1].copy()
        b1_r = fd["rr_te_raw"][:1].copy()
        bn = min(128, len(fd["X_te_unfiltered"]))
        b128_x = fd["X_te_unfiltered"][:bn].copy()
        b128_r = fd["rr_te_raw"][:bn].copy()
        sf = fd["sig_filter"]
        rs = fd["rr_scaler"]

        def _pre_tensor(arr_x, arr_r):
            xf = sf.transform(arr_x)
            xn = torch.from_numpy(apply_waveform_norm(xf, ns))
            if stft_pre is not None:
                xn = stft_pre.transform_tensor(xn)
            rt = torch.from_numpy(apply_rr_scaler(arr_r, rs)) if rr_dim > 0 else None
            return (xn, rt)

        with torch.inference_mode():
            lat1 = paired_latency_stats(
                lambda: _pre_tensor(b1_x, b1_r),
                lambda z: model(z[0], z[1]) if rr_dim > 0 else model(z[0]),
                1, args.warmup_b1, args.repeats_b1,
            )
            lat128 = paired_latency_stats(
                lambda: _pre_tensor(b128_x, b128_r),
                lambda z: model(z[0], z[1]) if rr_dim > 0 else model(z[0]),
                bn, args.warmup_b128, args.repeats_b128,
            )

    return {
        "scheme": best["scheme"], "val_trials": len(candidates),
        "val_probs": best["val_probs"], "val_macro_f1": best["val_macro_f1"],
        "te_probs": te_probs, "te_pred": te_pred, "best_epoch": float(best["best_ep"]),
        "train_sec": best["train_sec"], "total_search_sec": total_train_sec,
        "cval": params, "cunit": "trainable_params", "raw_fp32_mb": raw_fp32_mb,
        "size_mb": size_mb, "lat1": lat1, "lat128": lat128,
    }


def run_model_on_split(
    model_name: str, task: str, seed: int, splits: dict[str, dict],
    out_dir: Path, args: argparse.Namespace, cached_folds: list[dict],
) -> tuple[list[dict], list[dict], np.ndarray]:
    """Run single train/val OR 5-fold DS1 record-wise GroupKFold ensemble (DS2 untouched)."""
    num_classes = 2 if task == "binary" else 3
    conv = (lambda y: (y != 0).astype(np.int64)) if task == "binary" else (lambda y: y)
    y_te = conv(splits["test"]["y"])
    is_classical = model_name in CLASSICAL_MODELS
    n_folds = len(cached_folds)

    oof_probs_parts, oof_y_parts, te_probs_folds = [], [], []
    total_train_sec, total_search_sec, total_prep_sec = 0.0, 0.0, 0.0
    best_epochs, schemes = [], []
    first_res = None

    for fi, fd in enumerate(cached_folds):
        configure_threads(args.train_threads)
        ext = "joblib" if is_classical else "pt"
        ck = out_dir / "checkpoints" / f"{task}_{model_name}_seed{seed}_f{fi}.{ext}" if fi == 0 else None
        fit_fn = _fit_single_classical if is_classical else _fit_single_deep
        res = fit_fn(model_name, task, seed + fi * 17, fd, args, measure_latency=(fi == 0), ckpt_path=ck)
        if first_res is None:
            first_res = res
        oof_probs_parts.append(res["val_probs"])
        oof_y_parts.append(fd["y_va"])
        te_probs_folds.append(res["te_probs"])
        total_train_sec += res["train_sec"]
        total_search_sec += res["total_search_sec"]
        total_prep_sec += fd["prep_seconds"]
        if not math.isnan(res["best_epoch"]):
            best_epochs.append(res["best_epoch"])
        schemes.append(res["scheme"])

    oof_probs = np.concatenate(oof_probs_parts, axis=0)
    oof_y = np.concatenate(oof_y_parts, axis=0)
    te_probs = np.mean(te_probs_folds, axis=0)
    if args.save_preds:
        pdir = out_dir / "preds"
        pdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            pdir / f"{task}_{model_name}_seed{seed}.npz",
            oof_probs=oof_probs.astype(np.float32),
            oof_y=oof_y.astype(np.int64),
            te_probs=te_probs.astype(np.float32),
            y_te=y_te.astype(np.int64),
        )
    te_default_pred = first_res["te_pred"] if n_folds == 1 else te_probs.argmax(axis=1).astype(np.int64)
    oof_f1 = float(f1_score(oof_y, oof_probs.argmax(axis=1), labels=list(range(num_classes)), average="macro", zero_division=0))

    tuned_rules = tune_operating_points(oof_y, oof_probs, task)
    lat1, lat128 = first_res["lat1"], first_res["lat128"]
    eff_rr_mode = args.rr_mode if args.protocol == "strict_fair" else "none"

    shared_meta = {
        "preset": args.preset,
        "protocol": args.protocol,
        "split_mode": args.split_mode,
        "ensemble_folds": n_folds,
        "filter_mode": args.filter_mode if args.protocol == "strict_fair" else "none",
        "norm_mode": args.norm_mode if args.protocol == "strict_fair" else "per_model_default",
        "rr_mode": eff_rr_mode,
        "rr_dim": cached_folds[0]["rr_dim"],
        "aug_mode": args.aug_mode if args.protocol == "strict_fair" else "1D_noise_0.01",
        "minority_aug_factor": args.minority_aug_factor if args.protocol == "strict_fair" else 0,
        "scheduler": args.scheduler if args.protocol == "strict_fair" else "legacy",
        "task": task,
        "model": model_name,
        "seed": seed,
        "selected_weight_scheme": schemes[0] if len(set(schemes)) == 1 else "mixed",
        "val_trials": first_res["val_trials"],
        "best_epoch": float(np.mean(best_epochs)) if best_epochs else float("nan"),
        "best_val_macro_f1_pct": oof_f1 * 100.0,
        "preprocess_fit_seconds": total_prep_sec,
        "train_seconds": total_train_sec,
        "total_search_seconds": total_search_sec,
        "complexity_value": first_res["cval"],
        "complexity_unit": first_res["cunit"],
        "raw_fp32_mb": first_res["raw_fp32_mb"],
        "checkpoint_size_mb": first_res["size_mb"],
        "lat_b1_pre_ms": lat1["pre_med_ms"],
        "lat_b1_model_ms": lat1["mod_med_ms"],
        "lat_b1_e2e_ms": lat1["e2e_med_ms"],
        "lat_b1_e2e_mean_ms": lat1["e2e_mean_ms"],
        "lat_b1_e2e_std_ms": lat1["e2e_std_ms"],
        "lat_b1_e2e_p95_ms": lat1["e2e_p95_ms"],
        "lat_b1_pre_share_pct": lat1["pre_share_pct"],
        "lat_b128_pre_ms": lat128["pre_med_ms"],
        "lat_b128_model_ms": lat128["mod_med_ms"],
        "lat_b128_e2e_ms": lat128["e2e_med_ms"],
        "lat_b128_e2e_p95_ms": lat128["e2e_p95_ms"],
        "lat_b128_pre_share_pct": lat128["pre_share_pct"],
        "post_r_buffer_ms": POST_R_BUFFER_MS,
        "requires_next_r_lookahead": bool(eff_rr_mode == "full"),
        "total_stream_delay_ms": POST_R_BUFFER_MS + lat1["e2e_med_ms"] * n_folds,
    }

    rows = []
    m_def = compute_all_metrics(y_te, te_default_pred, te_probs, task)
    m_def.update({"decision_rule": "default", "rule_params": "argmax/0.5", **shared_meta})
    rows.append(m_def)
    for rname, rinfo in tuned_rules.items():
        yp = rinfo["predict"](te_probs)
        mr = compute_all_metrics(y_te, yp, te_probs, task)
        mr.update({"decision_rule": rname, "rule_params": rinfo["params"], **shared_meta})
        rows.append(mr)

    per_rec = compute_per_record_metrics(
        splits["test"]["record_id"], y_te, te_default_pred, te_probs, task, model_name, seed
    )
    return rows, per_rec, te_default_pred


def _mark_pareto_3d(qual: np.ndarray, size: np.ndarray, lat: np.ndarray) -> list[bool]:
    n = len(qual)
    flags = [True] * n
    for i in range(n):
        if np.isnan(qual[i]) or np.isnan(size[i]) or np.isnan(lat[i]):
            flags[i] = False
            continue
        for j in range(n):
            if i == j or np.isnan(qual[j]) or np.isnan(size[j]) or np.isnan(lat[j]):
                continue
            if (
                qual[j] >= qual[i] and size[j] <= size[i] and lat[j] <= lat[i]
                and (qual[j] > qual[i] or size[j] < size[i] or lat[j] < lat[i])
            ):
                flags[i] = False
                break
    return flags


def aggregate_multiseed(df: pd.DataFrame) -> pd.DataFrame:
    skip = {
        "preset", "protocol", "split_mode", "filter_mode", "norm_mode", "rr_mode",
        "aug_mode", "scheduler", "task", "model", "seed", "decision_rule",
        "rule_params", "selected_weight_scheme", "complexity_unit",
        "confusion_matrix", "requires_next_r_lookahead",
    }
    metric_cols = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    rows = []
    for (task, rule, model), grp in df.groupby(["task", "decision_rule", "model"], sort=False):
        row = {
            "task": task, "decision_rule": rule, "model": model,
            "preset": grp["preset"].iloc[0],
            "protocol": grp["protocol"].iloc[0],
            "split_mode": grp["split_mode"].iloc[0],
            "filter_mode": grp["filter_mode"].iloc[0],
            "norm_mode": grp["norm_mode"].iloc[0],
            "rr_mode": grp["rr_mode"].iloc[0],
            "n_seeds": int(grp["seed"].nunique()),
            "complexity_unit": grp["complexity_unit"].iloc[0],
        }
        for col in metric_cols:
            vals = grp[col].dropna()
            row[f"{col}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    out = pd.DataFrame(rows)
    out["pareto_f1_size_e2e_b1"] = False
    out["pareto_bacc_size_e2e_b1"] = False
    for (_, _), idx in out.groupby(["task", "decision_rule"]).groups.items():
        sub = out.loc[idx]
        out.loc[idx, "pareto_f1_size_e2e_b1"] = _mark_pareto_3d(
            sub["macro_f1_pct_mean"].to_numpy(),
            sub["checkpoint_size_mb_mean"].to_numpy(),
            sub["lat_b1_e2e_ms_mean"].to_numpy(),
        )
        out.loc[idx, "pareto_bacc_size_e2e_b1"] = _mark_pareto_3d(
            sub["balanced_accuracy_pct_mean"].to_numpy(),
            sub["checkpoint_size_mb_mean"].to_numpy(),
            sub["lat_b1_e2e_ms_mean"].to_numpy(),
        )
    return out


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, pvals[idx] * (m - rank)))
        adj[idx] = rmax
    return adj.tolist()


def compute_pairwise_mcnemar(
    preds_map: dict[tuple[str, str], np.ndarray],
    y_true_map: dict[str, np.ndarray],
    seed_label: int,
) -> pd.DataFrame:
    rows = []
    for task, yt in y_true_map.items():
        models = [m for (t, m) in preds_map if t == task]
        trows = []
        for m1, m2 in itertools.combinations(models, 2):
            c1 = preds_map[(task, m1)] == yt
            c2 = preds_map[(task, m2)] == yt
            n01 = int(np.sum((~c1) & c2))
            n10 = int(np.sum(c1 & (~c2)))
            nd = n01 + n10
            if nd == 0:
                chi2, pval = 0.0, 1.0
            elif nd < 25:
                chi2 = float((abs(n10 - n01) - 1.0) ** 2 / nd)
                pval = float(stats.binomtest(min(n01, n10), nd, 0.5).pvalue)
            else:
                chi2 = float((abs(n10 - n01) - 1.0) ** 2 / nd)
                pval = float(stats.chi2.sf(chi2, df=1))
            trows.append({
                "task": task, "seed": seed_label, "model_a": m1, "model_b": m2,
                "acc_a_pct": float(c1.mean() * 100.0), "acc_b_pct": float(c2.mean() * 100.0),
                "diff_a_minus_b_pp": float((c1.mean() - c2.mean()) * 100.0),
                "a_right_b_wrong_n10": n10, "a_wrong_b_right_n01": n01,
                "mcnemar_chi2": chi2, "p_value": pval,
            })
        if trows:
            for r, pa in zip(trows, holm_bonferroni([r["p_value"] for r in trows])):
                r["p_holm"] = pa
                r["sig_holm_005"] = bool(pa < 0.05)
        rows.extend(trows)
    return pd.DataFrame(rows)


def compute_pairwise_record_wilcoxon(rec_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if rec_df.empty:
        return pd.DataFrame(rows)
    avg = rec_df.groupby(["task", "model", "record_id"], as_index=False)[
        ["balanced_accuracy_present_pct", "macro_f1_present_pct"]
    ].mean()
    for task, tgrp in avg.groupby("task"):
        models = sorted(tgrp["model"].unique().tolist())
        trows = []
        for metric in ("macro_f1_present_pct", "balanced_accuracy_present_pct"):
            piv = tgrp.pivot(index="record_id", columns="model", values=metric).dropna()
            if len(piv) < 3:
                continue
            for m1, m2 in itertools.combinations(models, 2):
                diff = (piv[m1] - piv[m2]).to_numpy()
                if np.allclose(diff, 0.0):
                    stat, pval = 0.0, 1.0
                else:
                    res = stats.wilcoxon(diff, zero_method="wilcox")
                    stat, pval = float(res.statistic), float(res.pvalue)
                trows.append({
                    "task": task, "metric": metric, "n_records": len(piv),
                    "model_a": m1, "model_b": m2,
                    "median_diff_pp": float(np.median(diff)),
                    "wilcoxon_stat": stat, "p_value": pval,
                })
        if trows:
            for r, pa in zip(trows, holm_bonferroni([r["p_value"] for r in trows])):
                r["p_holm"] = pa
                r["sig_holm_005"] = bool(pa < 0.05)
        rows.extend(trows)
    return pd.DataFrame(rows)


def apply_preset_defaults(args: argparse.Namespace, argv: list[str]) -> None:
    """Populate preset settings without overriding flags the user passed explicitly."""
    provided = {tok.split("=")[0] for tok in argv if tok.startswith("--")}
    presets = {
        "fair_baseline": {
            "protocol": "strict_fair", "filter_mode": "none", "norm_mode": "lead_z",
            "rr_mode": "none", "loss_mode": "ce_sqrt", "aug_mode": "none",
            "minority_aug_factor": 0, "scheduler": "plateau", "max_epochs": 30,
            "patience": 6, "split_mode": "paper_ds1",
        },
        "fair_enhanced_causal": {
            "protocol": "strict_fair", "filter_mode": "ecg_clean", "norm_mode": "beat_z",
            "rr_mode": "causal", "loss_mode": "logit_adjusted", "aug_mode": "ecg_full",
            "minority_aug_factor": 3, "scheduler": "cosine", "max_epochs": 35,
            "patience": 8, "split_mode": "stratified_ds1",
        },
        "fair_enhanced_full": {
            "protocol": "strict_fair", "filter_mode": "ecg_clean", "norm_mode": "beat_z",
            "rr_mode": "full", "loss_mode": "logit_adjusted", "aug_mode": "ecg_full",
            "minority_aug_factor": 3, "scheduler": "cosine", "max_epochs": 35,
            "patience": 8, "split_mode": "stratified_ds1",
        },
    }
    if args.preset not in presets:
        return
    flag_map = {
        "protocol": "--protocol", "filter_mode": "--filter-mode", "norm_mode": "--norm-mode",
        "rr_mode": "--rr-mode", "loss_mode": "--loss-mode", "aug_mode": "--aug-mode",
        "minority_aug_factor": "--minority-aug-factor", "scheduler": "--scheduler",
        "max_epochs": "--max-epochs", "patience": "--patience", "split_mode": "--split-mode",
    }
    for attr, val in presets[args.preset].items():
        if flag_map[attr] not in provided:
            setattr(args, attr, val)


def main() -> None:
    ap = argparse.ArgumentParser(description="Strictly fair multi-seed ECG benchmark (Binary & 3-Class)")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--preset", choices=["custom", "fair_baseline", "fair_enhanced_causal", "fair_enhanced_full"],
                    default="custom", help="One-command strictly fair preset applied identically to all models.")
    ap.add_argument("--protocol", choices=["strict_fair", "legacy_replica"], default="strict_fair")
    ap.add_argument("--split-mode", choices=["paper_ds1", "stratified_ds1", "ds1_gkf5_ensemble"], default="paper_ds1",
                    help="paper_ds1=exact 16/4 split; stratified_ds1=balanced 16/4; ds1_gkf5_ensemble=5-fold record CV using all 900 DS1 S beats (DS2 untouched).")
    ap.add_argument("--filter-mode", choices=["none", "bandpass", "ecg_clean"], default="none",
                    help="Shared zero-phase waveform filter applied before ALL models (ecg_clean = detrend + 0.5-40 Hz BP + 60 Hz notch).")
    ap.add_argument("--norm-mode", choices=["lead_z", "beat_z", "beat_robust", "per_model_default"], default="lead_z",
                    help="Shared waveform normalization across ALL models (beat_z removes inter-patient gain/DC shift).")
    ap.add_argument("--rr-mode", choices=["none", "causal", "full"], default="none",
                    help="Shared rhythm + relative-amplitude features: none (0), causal (10, +0ms delay), full (14, +1 beat pause).")
    ap.add_argument("--rr-embed-dim", type=int, default=32, help="Shared RR projection width for all PyTorch models.")
    ap.add_argument("--rr-balance-alpha", type=float, default=0.5, help="Euclidean variance balance weight for classical ML RR concat.")
    ap.add_argument("--weight-scheme", "--dl-weight-scheme", dest="weight_scheme",
                    choices=["sqrt", "inverse", "none", "val_select"], default="sqrt")
    ap.add_argument("--loss-mode", choices=[
        "ce_none", "ce_sqrt", "ce_inverse", "focal_sqrt", "cb_focal", "logit_adjusted", "label_smooth_sqrt"
    ], default=None, help="Explicit shared imbalance loss/weighting (overrides --weight-scheme when set).")
    ap.add_argument("--logit-adj-tau", type=float, default=0.6, help="Temperature tau for logit_adjusted loss (default 0.6).")
    ap.add_argument("--aug-mode", choices=["none", "light", "ecg_full"], default="none",
                    help="Shared physics-valid training-only ECG augmentation before ALL models.")
    ap.add_argument("--minority-aug-factor", type=int, default=0,
                    help="Extra augmented copies per minority beat (shared across classical & DL).")
    ap.add_argument("--max-aug-extra", type=int, default=8000,
                    help="Cap on total extra augmented beats so RBF-SVM stays practical on CPU.")
    ap.add_argument("--scheduler", choices=["plateau", "cosine"], default="plateau",
                    help="Shared LR schedule for all PyTorch models.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 99])
    ap.add_argument("--tasks", nargs="+", choices=["binary", "three_class"], default=["binary", "three_class"])
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--noise-std", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=1, help="Threads enforced during paired CPU latency benchmarking.")
    ap.add_argument("--train-threads", type=int, default=None, help="Threads for training (defaults to --threads; latency still uses --threads).")
    ap.add_argument("--normal-cap", type=int, default=None, help="Optional record-stratified cap on DS1 training Normal beats (0/None=all; keeps 100%% of S & V; DS2 untouched).")
    ap.add_argument("--bf16-train", action="store_true", help="Use PyTorch CPU bfloat16 autocast during training (eval & latency stay strict FP32).")
    ap.add_argument("--save-preds", action="store_true", help="Save compressed OOF & DS2 probability predictions (.npz) per run.")
    ap.add_argument("--n-folds", type=int, default=5, help="Number of record-wise DS1 folds when --split-mode ds1_gkf5_ensemble.")
    ap.add_argument("--warmup-b1", type=int, default=30)
    ap.add_argument("--repeats-b1", type=int, default=150)
    ap.add_argument("--warmup-b128", type=int, default=5)
    ap.add_argument("--repeats-b128", type=int, default=20)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    apply_preset_defaults(args, sys.argv[1:])

    if args.smoke_test:
        args.warmup_b1, args.repeats_b1 = 2, 8
        args.warmup_b128, args.repeats_b128 = 1, 3
        if args.split_mode == "ds1_gkf5_ensemble":
            args.n_folds = min(args.n_folds, 2)

    if args.train_threads is None:
        args.train_threads = args.threads
    configure_threads(args.train_threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    splits = make_synthetic_splits() if args.smoke_test else load_real_splits(args.data_dir)
    if args.split_mode == "stratified_ds1":
        splits = rebalance_ds1_record_split(splits)

    seeds = args.seeds[:2] if args.smoke_test else args.seeds
    manifest = {
        **get_environment(args.threads),
        "preset": args.preset,
        "protocol": args.protocol,
        "split_mode": args.split_mode,
        "filter_mode": args.filter_mode,
        "norm_mode": args.norm_mode,
        "rr_mode": args.rr_mode,
        "rr_feature_names": rr_feature_names(args.rr_mode if args.protocol == "strict_fair" else "none"),
        "rr_embed_dim": args.rr_embed_dim,
        "rr_balance_alpha": args.rr_balance_alpha,
        "loss_mode": args.loss_mode or args.weight_scheme,
        "logit_adj_tau": args.logit_adj_tau,
        "aug_mode": args.aug_mode,
        "minority_aug_factor": args.minority_aug_factor,
        "scheduler": args.scheduler,
        "max_epochs_all_dl": args.max_epochs,
        "patience_all_dl": args.patience,
        "models": args.models,
        "tasks": args.tasks,
        "seeds": seeds,
        "smoke_test": args.smoke_test,
        "split_counts": {
            k: {
                "n_records": int(len(np.unique(splits[k]["record_id"]))),
                "class_counts_N_S_V": np.bincount(splits[k]["y"], minlength=3).tolist(),
                "total": int(len(splits[k]["y"])),
            }
            for k in ("train", "validation", "test")
        },
    }
    (args.out_dir / "run_environment.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Build fold index pairs once (shared identically across all models!)
    ds1_all = merge_ds1(splits) if args.split_mode == "ds1_gkf5_ensemble" else None
    gkf_indices = (
        make_stratified_record_folds(ds1_all["record_id"], ds1_all["y"], n_folds=args.n_folds)
        if ds1_all is not None else None
    )

    all_runs: list[dict] = []
    all_records: list[dict] = []
    seed0_preds: dict[tuple[str, str], np.ndarray] = {}
    y_true_map: dict[str, np.ndarray] = {}

    for task in args.tasks:
        conv = (lambda y: (y != 0).astype(np.int64)) if task == "binary" else (lambda y: y)
        y_true_map[task] = conv(splits["test"]["y"])

        for seed in seeds:
            # Precompute ONE exact fold dataset per (task, seed) shared by EVERY model!
            if gkf_indices is not None:
                dkeys = _split_keys(ds1_all)
                cached_folds = [
                    _prepare_fold_data(
                        {k: ds1_all[k][ti] for k in dkeys},
                        {k: ds1_all[k][vi] for k in dkeys},
                        splits["test"], task, seed + fi * 17, args,
                    )
                    for fi, (ti, vi) in enumerate(gkf_indices)
                ]
            else:
                cached_folds = [
                    _prepare_fold_data(splits["train"], splits["validation"], splits["test"], task, seed, args)
                ]

            for model_name in args.models:
                print(
                    f"[{args.preset}/{args.split_mode} | {task}] {model_name} | seed={seed} "
                    f"(flt={args.filter_mode}, norm={args.norm_mode}, rr={args.rr_mode}:{cached_folds[0]['rr_dim']}) ...",
                    flush=True,
                )
                rows, pr, def_pred = run_model_on_split(model_name, task, seed, splits, args.out_dir, args, cached_folds)
                all_runs.extend(rows)
                all_records.extend(pr)
                if seed == seeds[0]:
                    seed0_preds[(task, model_name)] = def_pred
                m0 = rows[0]
                key_rule = "val_joint_acc_f1_s" if task == "three_class" else "val_joint_acc_f1"
                mj = next((r for r in rows if r["decision_rule"] == key_rule), m0)
                s_str = f" S_rec={m0['S_recall_pct']:.1f}%->{mj['S_recall_pct']:.1f}%" if task == "three_class" else ""
                print(
                    f"   def: acc={m0['accuracy_pct']:.2f}% mf1={m0['macro_f1_pct']:.2f}% | "
                    f"joint: acc={mj['accuracy_pct']:.2f}% mf1={mj['macro_f1_pct']:.2f}%{s_str} | "
                    f"e2e_b1={m0['lat_b1_e2e_ms']:.3f}ms",
                    flush=True,
                )
        pd.DataFrame(all_runs).to_csv(args.out_dir / "per_seed_results.csv", index=False)

    runs_df = pd.DataFrame(all_runs)
    summary_df = aggregate_multiseed(runs_df)
    rec_df = pd.DataFrame(all_records)
    mcnemar_df = compute_pairwise_mcnemar(seed0_preds, y_true_map, seeds[0])
    wilcox_df = compute_pairwise_record_wilcoxon(rec_df)

    runs_df.to_csv(args.out_dir / "per_seed_results.csv", index=False)
    summary_df.to_csv(args.out_dir / "multiseed_summary.csv", index=False)
    rec_df.to_csv(args.out_dir / "per_record_test_results.csv", index=False)
    mcnemar_df.to_csv(args.out_dir / "pairwise_mcnemar_tests.csv", index=False)
    wilcox_df.to_csv(args.out_dir / "pairwise_record_wilcoxon.csv", index=False)

    for task in args.tasks:
        for rule in ("default", "val_joint_acc_f1_s" if task == "three_class" else "val_joint_acc_f1"):
            sub = summary_df[(summary_df["task"] == task) & (summary_df["decision_rule"] == rule)].copy()
            if not sub.empty:
                sub = sub.sort_values("macro_f1_pct_mean", ascending=False)
                suffix = "" if rule == "default" else f"_{rule}"
                sub.to_csv(args.out_dir / f"fair_comparison_{task}{suffix}.csv", index=False)

    rec_summary = (
        rec_df.groupby(["task", "model"], sort=False)
        .agg(
            n_records=("record_id", "nunique"),
            acc_median=("accuracy_pct", "median"),
            acc_iqr=("accuracy_pct", lambda s: float(np.nanpercentile(s, 75) - np.nanpercentile(s, 25))),
            bacc_median=("balanced_accuracy_present_pct", "median"),
            bacc_iqr=("balanced_accuracy_present_pct", lambda s: float(np.nanpercentile(s, 75) - np.nanpercentile(s, 25))),
            mf1_median=("macro_f1_present_pct", "median"),
            mf1_iqr=("macro_f1_present_pct", lambda s: float(np.nanpercentile(s, 75) - np.nanpercentile(s, 25))),
        )
        .reset_index()
    )
    rec_summary.to_csv(args.out_dir / "per_record_summary.csv", index=False)
    print(f"\nCompleted {len(args.tasks) * len(args.models) * len(seeds)} model×seed runs "
          f"({len(runs_df)} operating-point rows). Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
