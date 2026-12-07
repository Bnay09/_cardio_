#!/usr/bin/env python3
"""
Step 13: Reviewer-Requested Real MIT-BIH v1.0.0 Upgrade Experiments.

All experiments use the 144/144 SHA-256-verified PhysioNet MIT-BIH v1.0.0 archive
in `/tmp/mitbih_raw` (extracted to `/tmp/mitbih_npz`, strictly zero DS2 leakage):

  1. Cohort & exact algorithmic delay statistics:
       - `extra_delay = max(600 ms, RR_next) - 600 ms` across all 41,889 DS2 beats
       - Per-record DS2 class distribution (quantifying record 232 dominance)
       - Exact N/S/V counts of the 6 excluded non-V1 records (100,103,114,117,123,124)
  2. DS1-only record-wise 5-fold CV (`make_stratified_record_folds`) for strictly
     pre-declared operating-mode (`default` vs. `val_joint`) & soft-vote ensemble
     selection WITHOUT touching DS2.
  3. Per-record DS2 evaluation, DS2 all-18 vs. DS2 excluding record 232, false
     alerts per hour (FA/h over exact 9.0278 h), and 2,000-resample 18-record
     cluster-bootstrap 95% CIs (+ pairwise delta-MF1 CIs).
  4. Leave-One-Out (LOO) component ablation on harmonized E2 causal 3-class
     pipeline across 3 architectures: MLP (sklearn), MLP-PyTorch, 2D-CNN (STFT).
  5. R-peak localization robustness on frozen E2 causal models:
       - Re-extracted raw windows & recomputed noisy RR intervals for uniform
         jitter ±5, ±10, ±15, ±20 samples (±14 to ±56 ms)
       - Automated Pan-Tompkins-style QRS detector on raw MLII matched within
         AAMI EC57 ±150 ms (±54 samples), using ONLY detected peaks & RR intervals.
  6. Controlled E1 cap-2500 MLP (sklearn) vs. MLP-PyTorch gap diagnostic
     isolating late RRFusionNet, LogitAdjusted(tau=0.6), and early stopping.

Always imports `torch` BEFORE `numpy`/`wfdb` to avoid oneMKL conflicts.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch  # noqa: E402 — must precede numpy/wfdb
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.cnn2d_stft import CNN2D, STFTPreprocessor
from models.mlp import MLP1D, build_mlp
from models.random_forest import build_random_forest
from models.rbf_svm import build_rbf_svm
from src.fair_ecg_features import (
    CAUSAL_RR_NAMES,
    ECGSignalFilter,
    LogitAdjustedCELoss,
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
)

RAW_DIR = Path("/tmp/mitbih_raw")
OUT_DIR = ROOT / "revision" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 360.0
PRE, POST = 108, 216
POST_MS = 1000.0 * POST / FS  # 600.0 ms

AAMI_MAP = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    "A": 1, "a": 1, "J": 1, "S": 1,
    "V": 2, "E": 2,
}
ALL_BEAT_SYMS = set(AAMI_MAP.keys()) | {"F", "/", "f", "Q"}

DS1_PAPER_TR = ["101", "106", "108", "109", "112", "115", "116", "118", "119", "122", "205", "207", "208", "215", "220", "230"]
DS1_PAPER_VA = ["201", "203", "209", "223"]
DS1_ALL = sorted(DS1_PAPER_TR + DS1_PAPER_VA)
DS1_STRAT_VA = ["109", "122", "207", "223"]
DS1_STRAT_TR = [r for r in DS1_ALL if r not in DS1_STRAT_VA]
DS2_ALL = ["105", "111", "113", "121", "200", "202", "210", "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]
EXCL_NON_V1_DS1 = ["114", "124"]
EXCL_NON_V1_DS2 = ["100", "103", "117", "123"]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_raw_records(rec_list: list[str]) -> dict[str, dict]:
    """Load MLII+V1 signal and all-beat annotations for each record."""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for r in rec_list:
            rec = wfdb.rdrecord(str(RAW_DIR / r))
            ann = wfdb.rdann(str(RAW_DIR / r), "atr")
            names = list(rec.sig_name)
            i0, i1 = names.index("MLII"), names.index("V1")
            sig = rec.p_signal[:, [i0, i1]].astype(np.float32)  # (L, 2)
            all_b = np.array([sp for sp, sym in zip(ann.sample, ann.symbol) if sym in ALL_BEAT_SYMS], dtype=np.int32)
            out[r] = {"sig": sig, "ann_sample": np.asarray(ann.sample, dtype=np.int32),
                      "ann_sym": list(ann.symbol), "all_beat_samples": all_b}
    return out


def extract_dataset(raw_recs: dict[str, dict], rec_list: list[str], jitter_max: int = 0, jitter_seed: int = 42) -> dict:
    """Extract (2,324) windows + exact all-beat rr_prev/rr_next (optionally jittering R-peaks)."""
    rng = np.random.default_rng(jitter_seed)
    Xs, ys, rids, sidx, rrp, rrn = [], [], [], [], [], []
    for r in rec_list:
        info = raw_recs[r]
        sig = info["sig"]
        L = sig.shape[0]
        all_b = info["all_beat_samples"].copy()
        if jitter_max > 0:
            # Uniform integer shift in [-jitter_max, +jitter_max] samples per detected beat
            shifts = rng.integers(-jitter_max, jitter_max + 1, size=len(all_b))
            all_b_j = np.clip(all_b + shifts, 0, L - 1)
            # Map original beat sample -> jittered sample
            jmap = dict(zip(all_b.tolist(), all_b_j.tolist()))
            all_b_sorted = np.sort(all_b_j)
        else:
            jmap = None
            all_b_sorted = all_b

        for sp, sym in zip(info["ann_sample"], info["ann_sym"]):
            if sym not in AAMI_MAP:
                continue
            sp_use = jmap[int(sp)] if jmap is not None else int(sp)
            if sp_use < PRE or sp_use + POST > L:
                # For jitter robustness keep original count identical if boundary slightly clipped by clamping
                if jitter_max > 0 and sp >= PRE and sp + POST <= L:
                    sp_use = int(np.clip(sp_use, PRE, L - POST))
                else:
                    continue
            pos = int(np.searchsorted(all_b_sorted, sp_use))
            if pos > 0:
                dp = (sp_use - int(all_b_sorted[pos - 1])) / FS
            else:
                dp = (int(all_b_sorted[1]) - sp_use) / FS if len(all_b_sorted) > 1 else 0.8
            if pos + 1 < len(all_b_sorted):
                dn = (int(all_b_sorted[pos + 1]) - sp_use) / FS
            else:
                dn = dp
            Xs.append(sig[sp_use - PRE : sp_use + POST].T)
            ys.append(AAMI_MAP[sym])
            rids.append(int(r))
            sidx.append(int(sp_use))
            rrp.append(float(max(dp, 0.05)))
            rrn.append(float(max(dn, 0.05)))
    return {
        "X": np.stack(Xs, axis=0).astype(np.float32),
        "y": np.asarray(ys, dtype=np.int64),
        "record_id": np.asarray(rids, dtype=np.int32),
        "sample_index": np.asarray(sidx, dtype=np.int32),
        "rr_prev_all": np.asarray(rrp, dtype=np.float32),
        "rr_next_all": np.asarray(rrn, dtype=np.float32),
    }


def metrics_3c(y_true: np.ndarray, y_pred: np.ndarray, hours: float = 9.0277778) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    tp = np.diag(cm).astype(float)
    sup = cm.sum(axis=1).astype(float)
    pred = cm.sum(axis=0).astype(float)
    prec = np.divide(tp, pred, out=np.zeros(3), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(3), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    acc = float(tp.sum() / max(cm.sum(), 1))
    fp_s = int(pred[1] - tp[1])
    fp_v = int(pred[2] - tp[2])
    fp_abn = int(cm[0, 1] + cm[0, 2])  # normal beats falsely flagged abnormal
    return {
        "n_beats": int(cm.sum()),
        "accuracy_pct": 100.0 * acc,
        "balanced_accuracy_pct": 100.0 * float(rec.mean()),
        "macro_f1_pct": 100.0 * float(f1.mean()),
        "N_recall_pct": 100.0 * float(rec[0]),
        "S_precision_pct": 100.0 * float(prec[1]),
        "S_recall_pct": 100.0 * float(rec[1]),
        "S_f1_pct": 100.0 * float(f1[1]),
        "V_precision_pct": 100.0 * float(prec[2]),
        "V_recall_pct": 100.0 * float(rec[2]),
        "V_f1_pct": 100.0 * float(f1[2]),
        "S_tp": int(tp[1]), "S_fp": fp_s, "S_sup": int(sup[1]),
        "V_tp": int(tp[2]), "V_fp": fp_v, "V_sup": int(sup[2]),
        "false_S_per_h": fp_s / hours,
        "false_abn_per_h": fp_abn / hours,
    }


def tune_val_joint_3c(val_probs: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    """Coordinate search matching `val_joint_acc_f1_s` strictly on validation probabilities."""
    m_grid = np.array([0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0])

    def _score(yp: np.ndarray) -> float:
        cm = np.bincount(y_val * 3 + yp, minlength=9).reshape(3, 3).astype(float)
        tp = np.diag(cm)
        sup = cm.sum(axis=1)
        pred = cm.sum(axis=0)
        rec = np.divide(tp, sup, out=np.zeros(3), where=sup > 0)
        if rec[0] < 0.85:
            return -1.0 + rec[0]
        prec = np.divide(tp, pred, out=np.zeros(3), where=pred > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
        acc = tp.sum() / max(cm.sum(), 1.0)
        return 0.35 * acc + 0.40 * f1.mean() + 0.25 * f1[1]

    mult = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    best = _score(val_probs.argmax(axis=1))
    for _ in range(2):
        for c in (1, 2):
            bc = mult[c]
            for cand in m_grid:
                mt = mult.copy()
                mt[c] = cand
                sc = _score((val_probs * mt[None, :]).argmax(axis=1))
                if sc > best + 1e-9:
                    best, bc = sc, cand
            mult[c] = bc
    return mult


def prepare_features(
    ds_tr: dict, ds_va: dict, ds_te: dict | None,
    filter_mode: str = "ecg_clean",
    norm_mode: str = "beat_z",
    rr_subset: str = "causal_all",  # none | causal_all | causal_rr_only | causal_tpl_only | full
    aug_factor: int = 3,
    seed: int = 42,
    normal_cap: int | None = None,
) -> dict:
    flt = ECGSignalFilter(filter_mode, fs=FS)
    Xf_tr = flt.transform(ds_tr["X"])
    Xf_va = flt.transform(ds_va["X"])
    Xf_te = flt.transform(ds_te["X"]) if ds_te is not None else None

    y_tr = ds_tr["y"].copy()
    y_va = ds_va["y"].copy()

    def _get_rr(ds_obj, Xf):
        if rr_subset == "none":
            return np.zeros((len(ds_obj["y"]), 0), dtype=np.float32)
        mode = "full" if rr_subset == "full" else "causal"
        mat = extract_rr_and_rhythm_features(
            ds_obj["record_id"], ds_obj["sample_index"], Xf,
            mode=mode, fs=FS,
            rr_prev_all=ds_obj["rr_prev_all"], rr_next_all=ds_obj["rr_next_all"],
        )
        if rr_subset == "causal_rr_only":
            return mat[:, :11].copy()
        if rr_subset == "causal_tpl_only":
            return mat[:, 11:16].copy()
        return mat

    rr_tr_raw = _get_rr(ds_tr, Xf_tr)
    rr_va_raw = _get_rr(ds_va, Xf_va)
    rr_te_raw = _get_rr(ds_te, Xf_te) if ds_te is not None else None

    if rr_tr_raw.shape[1] > 0:
        rr_sc = fit_rr_scaler(rr_tr_raw)
        rr_tr = apply_rr_scaler(rr_tr_raw, rr_sc)
        rr_va = apply_rr_scaler(rr_va_raw, rr_sc)
        rr_te = apply_rr_scaler(rr_te_raw, rr_sc) if rr_te_raw is not None else None
    else:
        rr_sc = None
        rr_tr, rr_va, rr_te = rr_tr_raw, rr_va_raw, rr_te_raw

    if normal_cap is not None and normal_cap > 0:
        rng = np.random.default_rng(seed + 7717)
        ni = np.where(y_tr == 0)[0]
        oi = np.where(y_tr != 0)[0]
        if len(ni) > normal_cap:
            recs = ds_tr["record_id"][ni]
            ur = sorted(np.unique(recs).tolist())
            keep_n, rem = [], normal_cap
            for ui, r in enumerate(ur):
                pool = ni[recs == r]
                k = min(len(pool), max(1, rem if ui == len(ur) - 1 else int(round(normal_cap * len(pool) / len(ni)))))
                keep_n.append(rng.choice(pool, size=k, replace=False))
                rem -= k
            kn = np.concatenate(keep_n)[:normal_cap]
            ka = np.sort(np.concatenate([kn, oi]))
            Xf_tr, y_tr, rr_tr = Xf_tr[ka], y_tr[ka], rr_tr[ka]

    ns = fit_waveform_norm(Xf_tr, norm_mode)

    if aug_factor > 0:
        Xf_tr_a, y_tr_a, rr_tr_a = build_shared_augmented_train(
            Xf_tr, y_tr, rr_tr, num_classes=3, aug_mode="ecg_full",
            minority_aug_factor=aug_factor, max_extra_total=8000, seed=seed,
        )
    else:
        Xf_tr_a, y_tr_a, rr_tr_a = Xf_tr, y_tr, rr_tr

    Xn_tr = apply_waveform_norm(Xf_tr_a, ns)
    Xn_va = apply_waveform_norm(Xf_va, ns)
    Xn_te = apply_waveform_norm(Xf_te, ns) if Xf_te is not None else None

    return {
        "flt": flt, "ns": ns, "rr_sc": rr_sc, "rr_subset": rr_subset,
        "rr_dim": int(rr_tr_a.shape[1]),
        "Xn_tr": Xn_tr, "y_tr": y_tr_a, "rr_tr": rr_tr_a,
        "Xn_va": Xn_va, "y_va": y_va, "rr_va": rr_va,
        "Xn_te": Xn_te, "y_te": ds_te["y"] if ds_te is not None else None, "rr_te": rr_te,
    }


def transform_new_ds(ds_new: dict, fd: dict) -> tuple[np.ndarray, np.ndarray]:
    Xf = fd["flt"].transform(ds_new["X"])
    Xn = apply_waveform_norm(Xf, fd["ns"])
    sub = fd["rr_subset"]
    if sub == "none":
        rr = np.zeros((len(ds_new["y"]), 0), dtype=np.float32)
    else:
        mode = "full" if sub == "full" else "causal"
        mat = extract_rr_and_rhythm_features(
            ds_new["record_id"], ds_new["sample_index"], Xf, mode=mode, fs=FS,
            rr_prev_all=ds_new["rr_prev_all"], rr_next_all=ds_new["rr_next_all"],
        )
        if sub == "causal_rr_only":
            mat = mat[:, :11]
        elif sub == "causal_tpl_only":
            mat = mat[:, 11:16]
        rr = apply_rr_scaler(mat, fd["rr_sc"])
    return Xn, rr


def fit_classical_model(family: str, fd: dict, loss_mode: str = "logit_adjusted", seed: int = 42, binary: bool = False):
    set_seed(seed)
    nc = 2 if binary else 3
    y_tr = (fd["y_tr"] != 0).astype(np.int64) if binary else fd["y_tr"]
    alpha = 0.5 if fd["rr_dim"] > 0 else 0.0
    X_tr = concat_classical_features(fd["Xn_tr"], fd["rr_tr"], rr_balance_alpha=alpha)
    X_va = concat_classical_features(fd["Xn_va"], fd["rr_va"], rr_balance_alpha=alpha)
    cw = compute_weights_array(y_tr, nc, loss_mode)
    sw = cw[y_tr] if loss_mode != "ce_none" else None

    if family == "MLP":
        clf = build_mlp(seed=seed, max_iter=60)
    elif family == "Random_Forest":
        clf = build_random_forest(weighted=False, seed=seed, n_jobs=2)
    elif family == "RBF_SVM":
        clf = build_rbf_svm(weighted=False, seed=seed)
    else:
        raise ValueError(family)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if sw is None:
            clf.fit(X_tr, y_tr)
        else:
            clf.fit(X_tr, y_tr, sample_weight=sw)

    def predict_probs(Xn: np.ndarray, rr: np.ndarray) -> np.ndarray:
        Xm = concat_classical_features(Xn, rr, rr_balance_alpha=alpha)
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(Xm).astype(np.float64)
        dec = clf.decision_function(Xm)
        if dec.ndim == 1:
            p1 = 1.0 / (1.0 + np.exp(-np.clip(dec, -40, 40)))
            return np.stack([1.0 - p1, p1], axis=1)
        e = np.exp(dec - dec.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    return clf, predict_probs(fd["Xn_va"], fd["rr_va"]), predict_probs


def fit_pytorch_model(
    arch: str, fd: dict, loss_mode: str = "logit_adjusted", seed: int = 42,
    binary: bool = False, max_epochs: int = 25, patience: int = 6,
    early_concat_mlp: bool = False, use_sample_weight_loss: bool = False,
    no_early_stop: bool = False, use_adam_l2: bool = False,
):
    set_seed(seed)
    torch.set_num_threads(2)
    nc = 2 if binary else 3
    y_tr = (fd["y_tr"] != 0).astype(np.int64) if binary else fd["y_tr"]
    y_va = (fd["y_va"] != 0).astype(np.int64) if binary else fd["y_va"]
    rr_dim = fd["rr_dim"]

    stft_pre = None
    if arch == "2D_CNN_STFT":
        stft_pre = STFTPreprocessor().fit(fd["Xn_tr"])
        Xtr_t = torch.from_numpy(stft_pre.transform_numpy(fd["Xn_tr"]))
        Xva_t = torch.from_numpy(stft_pre.transform_numpy(fd["Xn_va"]))
        bb = CNN2D(num_classes=nc, dropout=0.4)
        net = RRFusionNet(bb, rr_dim=rr_dim, rr_embed_dim=32, dropout=0.1) if rr_dim > 0 else bb
    elif arch == "MLP_PyTorch":
        if early_concat_mlp and rr_dim > 0:
            Xtr_c = concat_classical_features(fd["Xn_tr"], fd["rr_tr"], rr_balance_alpha=0.5).astype(np.float32)
            Xva_c = concat_classical_features(fd["Xn_va"], fd["rr_va"], rr_balance_alpha=0.5).astype(np.float32)
            Xtr_t = torch.from_numpy(Xtr_c)
            Xva_t = torch.from_numpy(Xva_c)
            net = nn.Sequential(
                nn.Linear(Xtr_c.shape[1], 128), nn.ReLU(inplace=True),
                nn.Linear(128, 64), nn.ReLU(inplace=True),
                nn.Linear(64, nc),
            )
            rr_dim_net = 0
        else:
            Xtr_t = torch.from_numpy(fd["Xn_tr"].astype(np.float32))
            Xva_t = torch.from_numpy(fd["Xn_va"].astype(np.float32))
            bb = MLP1D(num_classes=nc)
            net = RRFusionNet(bb, rr_dim=rr_dim, rr_embed_dim=32, dropout=0.1) if rr_dim > 0 else bb
            rr_dim_net = rr_dim
    else:
        raise ValueError(arch)

    if arch != "MLP_PyTorch":
        rr_dim_net = rr_dim

    if use_sample_weight_loss:
        cw = torch.tensor(compute_weights_array(y_tr, nc, loss_mode), dtype=torch.float32)
        crit = nn.CrossEntropyLoss(weight=cw)
    else:
        crit = build_fair_pytorch_loss(loss_mode, y_tr, nc, tau=0.6)

    bs = 256
    if use_adam_l2:
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = None
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    ytr_t = torch.from_numpy(y_tr)
    if rr_dim_net > 0:
        tr_loader = DataLoader(TensorDataset(Xtr_t, torch.from_numpy(fd["rr_tr"]), ytr_t), batch_size=bs, shuffle=True)
        rva_t = torch.from_numpy(fd["rr_va"])
    else:
        tr_loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=bs, shuffle=True)
        rva_t = None

    best_f1, stale, best_state = -1.0, 0, None
    for ep in range(1, max_epochs + 1):
        net.train()
        for batch in tr_loader:
            opt.zero_grad(set_to_none=True)
            if rr_dim_net > 0:
                xb, rb, yb = batch
                logits = net(xb, rb)
            else:
                xb, yb = batch
                logits = net(xb)
            loss = crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if sched is not None:
            sched.step()
        if not no_early_stop:
            net.eval()
            with torch.inference_mode():
                vp_l = []
                for s0 in range(0, len(y_va), 512):
                    if rr_dim_net > 0:
                        lg = net(Xva_t[s0:s0+512], rva_t[s0:s0+512])
                    else:
                        lg = net(Xva_t[s0:s0+512])
                    vp_l.append(lg.argmax(dim=1).numpy())
                vpred = np.concatenate(vp_l)
            vf1 = float(f1_score(y_va, vpred, labels=list(range(nc)), average="macro", zero_division=0))
            if vf1 > best_f1 + 1e-6:
                best_f1, stale = vf1, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break

    if best_state is not None and not no_early_stop:
        net.load_state_dict(best_state)
    net.eval()

    def predict_probs(Xn: np.ndarray, rr: np.ndarray) -> np.ndarray:
        if stft_pre is not None:
            Xt = torch.from_numpy(stft_pre.transform_numpy(Xn))
        elif early_concat_mlp and rr_dim > 0:
            Xt = torch.from_numpy(concat_classical_features(Xn, rr, rr_balance_alpha=0.5).astype(np.float32))
        else:
            Xt = torch.from_numpy(Xn.astype(np.float32))
        rt = torch.from_numpy(rr.astype(np.float32)) if rr_dim_net > 0 else None
        out = []
        with torch.inference_mode():
            for s0 in range(0, len(Xn), 512):
                lg = net(Xt[s0:s0+512], rt[s0:s0+512]) if rt is not None else net(Xt[s0:s0+512])
                out.append(F.softmax(lg, dim=1).numpy())
        return np.concatenate(out, axis=0).astype(np.float64)

    return net, predict_probs(fd["Xn_va"], fd["rr_va"]), predict_probs


def pan_tompkins_detect(sig_mlii: np.ndarray, fs: float = 360.0) -> np.ndarray:
    """Clean classic Pan-Tompkins-style QRS detector on single-lead MLII.

    Stages: 5–15 Hz bandpass -> 5-point derivative -> squaring -> 150 ms moving
    window integration -> peak finding with 200 ms refractory period and adaptive
    running dual threshold, followed by local raw-|bp| R-peak refinement.
    """
    b, a = butter(2, [5.0 / (0.5 * fs), 15.0 / (0.5 * fs)], btype="bandpass")
    bp = filtfilt(b, a, sig_mlii.astype(np.float64))
    # 5-point derivative approximation
    der = np.convolve(bp, np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) * (fs / 8.0), mode="same")
    sq = der ** 2
    win = max(1, int(round(0.150 * fs)))
    mwi = np.convolve(sq, np.ones(win) / win, mode="same")

    refr = int(round(0.200 * fs))
    # Candidate peaks in MWI
    cand, _ = find_peaks(mwi, distance=refr, height=np.percentile(mwi, 40) * 0.25)
    # Adaptive Pan-Tompkins dual-threshold filter
    init_seg = mwi[: int(5 * fs)]
    spki = 0.5 * float(np.max(init_seg))
    npki = 0.5 * float(np.median(init_seg))
    thr1 = npki + 0.25 * (spki - npki)
    detected = []
    search_r = int(round(0.080 * fs))
    L = len(sig_mlii)
    for idx in cand:
        val = float(mwi[idx])
        if val >= thr1:
            spki = 0.125 * val + 0.875 * spki
            # Refine to local extreme in bandpass signal near MWI peak
            lo, hi = max(0, idx - search_r), min(L, idx + search_r // 2 + 1)
            r_ref = lo + int(np.argmax(np.abs(bp[lo:hi])))
            if not detected or (r_ref - detected[-1]) >= refr:
                detected.append(r_ref)
        else:
            npki = 0.125 * val + 0.875 * npki
        thr1 = npki + 0.22 * (spki - npki)
    return np.asarray(detected, dtype=np.int32)


def record_cluster_bootstrap(
    rec_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
    n_boot: int = 2000, seed: int = 2026,
) -> dict:
    """Fast exact record-level cluster bootstrap over patient records (95% percentile CI)."""
    urecs = sorted(np.unique(rec_ids).tolist())
    K = len(urecs)
    # Precompute 3x3 CM per record
    cms = np.zeros((K, 3, 3), dtype=np.float64)
    for i, r in enumerate(urecs):
        m = rec_ids == r
        cms[i] = np.bincount(y_true[m] * 3 + y_pred[m], minlength=9).reshape(3, 3)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, K, size=(n_boot, K))
    bcms = cms[idx].sum(axis=1)  # (n_boot, 3, 3)
    tp = np.diagonal(bcms, axis1=1, axis2=2)
    sup = bcms.sum(axis=2)
    pred = bcms.sum(axis=1)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros_like(tp), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    acc = 100.0 * tp.sum(axis=1) / np.maximum(bcms.sum(axis=(1, 2)), 1.0)
    bacc = 100.0 * rec.mean(axis=1)
    mf1 = 100.0 * f1.mean(axis=1)
    s_rec = 100.0 * rec[:, 1]
    s_prec = 100.0 * prec[:, 1]
    v_rec = 100.0 * rec[:, 2]
    # Note: drop bootstrap draws with 0 true S beats (only happens if all 13 S-bearing records missed)
    valid_s = sup[:, 1] > 0

    def ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return float(lo), float(hi)

    return {
        "acc_ci": ci(acc), "bacc_ci": ci(bacc), "mf1_ci": ci(mf1),
        "s_rec_ci": ci(s_rec[valid_s]), "s_prec_ci": ci(s_prec[valid_s]),
        "v_rec_ci": ci(v_rec),
        "mf1_draws": mf1,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["1", "2", "3", "4", "5", "6"])
    ap.add_argument("--cnn-epochs", type=int, default=14)
    ap.add_argument("--cnn-patience", type=int, default=4)
    ap.add_argument("--loo-models", nargs="+", default=["MLP", "MLP_PyTorch", "2D_CNN_STFT"])
    args = ap.parse_args()
    stages = set(args.stages)

    t_start = time.perf_counter()
    raw_all = load_raw_records(DS1_ALL + DS2_ALL)
    ds2 = extract_dataset(raw_all, DS2_ALL)
    assert len(ds2["y"]) == 41889
    ds2_hours = sum(raw_all[r]["sig"].shape[0] for r in DS2_ALL) / FS / 3600.0
    ds1_str_tr = extract_dataset(raw_all, DS1_STRAT_TR)
    ds1_str_va = extract_dataset(raw_all, DS1_STRAT_VA)
    ds1_pap_tr = extract_dataset(raw_all, DS1_PAPER_TR)
    ds1_pap_va = extract_dataset(raw_all, DS1_PAPER_VA)
    cv_models = ["MLP", "MLP_PyTorch", "2D_CNN_STFT", "RBF_SVM", "Random_Forest"]
    cache_dir = Path("/tmp/rev13_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if "1" in stages:
        print("=== [1/6] Computing cohort & exact delay stats ===", flush=True)
        rr_next_ms = ds2["rr_next_all"] * 1000.0
        extra_ms = np.maximum(POST_MS, rr_next_ms) - POST_MS
        delay_row = {
            "n_ds2_beats": len(ds2["y"]),
            "ds2_total_hours": ds2_hours,
            "post_r_ms": POST_MS,
            "rr_next_median_ms": float(np.median(rr_next_ms)),
            "rr_next_iqr_lo_ms": float(np.percentile(rr_next_ms, 25)),
            "rr_next_iqr_hi_ms": float(np.percentile(rr_next_ms, 75)),
            "extra_delay_mean_ms": float(np.mean(extra_ms)),
            "extra_delay_median_ms": float(np.median(extra_ms)),
            "extra_delay_iqr_lo_ms": float(np.percentile(extra_ms, 25)),
            "extra_delay_iqr_hi_ms": float(np.percentile(extra_ms, 75)),
            "extra_delay_p90_ms": float(np.percentile(extra_ms, 90)),
            "extra_delay_p95_ms": float(np.percentile(extra_ms, 95)),
            "pct_zero_extra_delay": float(100.0 * np.mean(rr_next_ms <= POST_MS)),
        }
        excl_rows = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for grp, rlist in [("DS1_excl_noV1", EXCL_NON_V1_DS1), ("DS2_excl_noV1", EXCL_NON_V1_DS2)]:
                for r in rlist:
                    rec = wfdb.rdrecord(str(RAW_DIR / r))
                    ann = wfdb.rdann(str(RAW_DIR / r), "atr")
                    L = rec.p_signal.shape[0]
                    cnt = [0, 0, 0]
                    for sp, sym in zip(ann.sample, ann.symbol):
                        if sym in AAMI_MAP and sp >= PRE and sp + POST <= L:
                            cnt[AAMI_MAP[sym]] += 1
                    excl_rows.append({
                        "group": grp, "record": r, "leads": "+".join(rec.sig_name),
                        "N": cnt[0], "S": cnt[1], "V": cnt[2], "total": sum(cnt),
                    })
        pd.DataFrame([delay_row]).to_csv(OUT_DIR / "real_ds2_delay_stats.csv", index=False)
        pd.DataFrame(excl_rows).to_csv(OUT_DIR / "real_excluded_non_v1_counts.csv", index=False)
        print(f"  Done [1/6] in {time.perf_counter()-t_start:.1f}s", flush=True)

    # ------------------------------------------------------------------
    predeclared_rule = {m: "default" for m in cv_models}
    best_ens = (0.0, ("MLP", "MLP_PyTorch", "2D_CNN_STFT"), "MLP+MLP_PyTorch+2D_CNN_STFT")
    if "2" in stages:
        print("\n=== [2/6] DS1-only record-wise 5-fold CV for pre-declared mode & ensemble selection ===", flush=True)
        ds1_all = extract_dataset(raw_all, DS1_ALL)
        assert len(ds1_all["y"]) == 47085
        folds = make_stratified_record_folds(ds1_all["record_id"], ds1_all["y"], n_folds=5)
        oof_probs = {m: np.zeros((len(ds1_all["y"]), 3), dtype=np.float64) for m in cv_models}
        oof_pred_jnt = {m: np.zeros(len(ds1_all["y"]), dtype=np.int64) for m in cv_models}

        for fi, (tr_m, va_m) in enumerate(folds):
            fp = cache_dir / f"cv_fold_{fi}.npz"
            va_recs = sorted(np.unique(ds1_all["record_id"][va_m]).tolist())
            if fp.exists():
                z = np.load(fp)
                for m in cv_models:
                    oof_probs[m][va_m] = z[m]
                print(f"  Fold {fi+1}/5 loaded from cache", flush=True)
                continue
            t_f = time.perf_counter()
            sub_tr = {k: v[tr_m] for k, v in ds1_all.items()}
            sub_va = {k: v[va_m] for k, v in ds1_all.items()}
            fd_cv = prepare_features(sub_tr, sub_va, None, rr_subset="causal_all", aug_factor=3, seed=42 + fi)
            fdict = {}
            for m in cv_models:
                tm = time.perf_counter()
                if m in ("MLP", "RBF_SVM", "Random_Forest"):
                    _, vp, _ = fit_classical_model(m, fd_cv, loss_mode="logit_adjusted", seed=42 + fi)
                else:
                    me = args.cnn_epochs if m == "2D_CNN_STFT" else 20
                    _, vp, _ = fit_pytorch_model(m, fd_cv, loss_mode="logit_adjusted", seed=42 + fi, max_epochs=me, patience=args.cnn_patience)
                oof_probs[m][va_m] = vp
                fdict[m] = vp
                print(f"    f{fi+1} {m:13s}: {time.perf_counter()-tm:5.1f}s", flush=True)
            np.savez(fp, **fdict)
            print(f"  Fold {fi+1}/5 val_recs={va_recs} (S={int((sub_va['y']==1).sum())}) total={time.perf_counter()-t_f:.1f}s", flush=True)

        for m in cv_models:
            for fi, (tr_m, va_m) in enumerate(folds):
                mult = tune_val_joint_3c(oof_probs[m][tr_m], ds1_all["y"][tr_m])
                oof_pred_jnt[m][va_m] = (oof_probs[m][va_m] * mult[None, :]).argmax(axis=1)

        ds1_hours = sum(raw_all[r]["sig"].shape[0] for r in DS1_ALL) / FS / 3600.0
        cv_rows = []
        for m in cv_models:
            md = metrics_3c(ds1_all["y"], oof_probs[m].argmax(axis=1), hours=ds1_hours)
            mj = metrics_3c(ds1_all["y"], oof_pred_jnt[m], hours=ds1_hours)
            winner = "default" if md["macro_f1_pct"] >= mj["macro_f1_pct"] else "val_joint_acc_f1_s"
            predeclared_rule[m] = winner
            for rname, mm in [("default", md), ("val_joint_acc_f1_s", mj)]:
                cv_rows.append({"kind": "single", "name": m, "rule": rname, "selected": (rname == winner), **mm})
            print(f"  DS1 5-fold OOF {m:14s}: def MF1={md['macro_f1_pct']:.2f}% (S-R={md['S_recall_pct']:.1f}%) | "
                  f"jnt MF1={mj['macro_f1_pct']:.2f}% (S-R={mj['S_recall_pct']:.1f}%) -> PICK: {winner}", flush=True)

        best_ens = None
        for k in (2, 3, 4, 5):
            for comb in combinations(cv_models, k):
                ep = sum(oof_probs[m] for m in comb) / k
                em = metrics_3c(ds1_all["y"], ep.argmax(axis=1), hours=ds1_hours)
                nm = "+".join(comb)
                cv_rows.append({"kind": f"ens_{k}", "name": nm, "rule": "default", "selected": False, **em})
                if best_ens is None or em["macro_f1_pct"] > best_ens[0]:
                    best_ens = (em["macro_f1_pct"], comb, nm)
        for row in cv_rows:
            if row["name"] == best_ens[2]:
                row["selected"] = True
        pd.DataFrame(cv_rows).to_csv(OUT_DIR / "real_ds1_gkf5_cv_selection.csv", index=False)
        print(f"  DS1-selected best soft-vote ensemble: {best_ens[2]} (OOF MF1={best_ens[0]:.2f}%)", flush=True)
    elif (OUT_DIR / "real_ds1_gkf5_cv_selection.csv").exists():
        cdf = pd.read_csv(OUT_DIR / "real_ds1_gkf5_cv_selection.csv")
        for _, r in cdf[(cdf["kind"] == "single") & (cdf["selected"] == True)].iterrows():
            predeclared_rule[r["name"]] = r["rule"]
        er = cdf[(cdf["kind"].str.startswith("ens_")) & (cdf["selected"] == True)].iloc[0]
        best_ens = (float(er["macro_f1_pct"]), tuple(er["name"].split("+")), str(er["name"]))

    # ------------------------------------------------------------------
    frozen_pred_fn = {}
    fd_e2 = None
    if "3" in stages or "5" in stages:
        print("\n=== [3/6] Fitting frozen E2 causal models (stratified_ds1, s42) ===", flush=True)
        fd_e2 = prepare_features(ds1_str_tr, ds1_str_va, ds2, rr_subset="causal_all", aug_factor=3, seed=42)
        frozen_te_probs = {}
        frozen_val_mult = {}
        for m in cv_models:
            tm = time.perf_counter()
            if m in ("MLP", "RBF_SVM", "Random_Forest"):
                _, vp, pfn = fit_classical_model(m, fd_e2, loss_mode="logit_adjusted", seed=42)
            else:
                me = args.cnn_epochs if m == "2D_CNN_STFT" else 22
                _, vp, pfn = fit_pytorch_model(m, fd_e2, loss_mode="logit_adjusted", seed=42, max_epochs=me, patience=args.cnn_patience)
            frozen_pred_fn[m] = pfn
            frozen_te_probs[m] = pfn(fd_e2["Xn_te"], fd_e2["rr_te"])
            frozen_val_mult[m] = tune_val_joint_3c(vp, ds1_str_va["y"])
            print(f"  frozen {m:13s}: {time.perf_counter()-tm:5.1f}s (mult={np.round(frozen_val_mult[m],2).tolist()})", flush=True)

        if "3" in stages:
            fd_leg = prepare_features(ds1_pap_tr, ds1_pap_va, ds2, filter_mode="none", norm_mode="lead_z", rr_subset="none", aug_factor=0, seed=42)
            _, _, leg_cnn_fn = fit_pytorch_model("2D_CNN_STFT", fd_leg, loss_mode="ce_sqrt", seed=42, max_epochs=args.cnn_epochs, patience=args.cnn_patience)
            _, _, leg_mlp_fn = fit_classical_model("MLP", fd_leg, loss_mode="ce_none", seed=42)
            leg_cnn_pred = leg_cnn_fn(fd_leg["Xn_te"], fd_leg["rr_te"]).argmax(axis=1)
            leg_mlp_pred = leg_mlp_fn(fd_leg["Xn_te"], fd_leg["rr_te"]).argmax(axis=1)

            eval_preds = {}
            for m in cv_models:
                rule = predeclared_rule[m]
                pr = frozen_te_probs[m]
                yp = pr.argmax(axis=1) if rule == "default" else (pr * frozen_val_mult[m][None, :]).argmax(axis=1)
                eval_preds[f"E2_{m} ({'def' if rule=='default' else 'jnt'})"] = yp
                if rule != "default":
                    eval_preds[f"E2_{m} (def)"] = pr.argmax(axis=1)
            ens_comb = best_ens[1]
            ens_prob = sum(frozen_te_probs[m] for m in ens_comb) / len(ens_comb)
            eval_preds[f"E2_DS1SelEns ({best_ens[2]})"] = ens_prob.argmax(axis=1)
            eval_preds["Legacy_2D_CNN_STFT (morph)"] = leg_cnn_pred
            eval_preds["Legacy_MLP (morph)"] = leg_mlp_pred

            per_rec_rows, boot_rows, boot_draws = [], [], {}
            mask_no232 = ds2["record_id"] != 232
            hrs_no232 = sum(raw_all[r]["sig"].shape[0] for r in DS2_ALL if r != "232") / FS / 3600.0

            for label, yp in eval_preds.items():
                m_all = metrics_3c(ds2["y"], yp, hours=ds2_hours)
                m_no232 = metrics_3c(ds2["y"][mask_no232], yp[mask_no232], hours=hrs_no232)
                b_all = record_cluster_bootstrap(ds2["record_id"], ds2["y"], yp, n_boot=2000, seed=2026)
                boot_draws[label] = b_all["mf1_draws"]
                rec_s_recs = []
                for r in DS2_ALL:
                    rm = ds2["record_id"] == int(r)
                    rh = raw_all[r]["sig"].shape[0] / FS / 3600.0
                    mr = metrics_3c(ds2["y"][rm], yp[rm], hours=rh)
                    if mr["S_sup"] > 0:
                        rec_s_recs.append(mr["S_recall_pct"])
                    per_rec_rows.append({"model": label, "record": r, **mr})

                boot_rows.append({
                    "model": label,
                    "acc_pct": m_all["accuracy_pct"], "acc_ci_lo": b_all["acc_ci"][0], "acc_ci_hi": b_all["acc_ci"][1],
                    "mf1_pct": m_all["macro_f1_pct"], "mf1_ci_lo": b_all["mf1_ci"][0], "mf1_ci_hi": b_all["mf1_ci"][1],
                    "bacc_pct": m_all["balanced_accuracy_pct"], "bacc_ci_lo": b_all["bacc_ci"][0], "bacc_ci_hi": b_all["bacc_ci"][1],
                    "s_rec_pct": m_all["S_recall_pct"], "s_rec_ci_lo": b_all["s_rec_ci"][0], "s_rec_ci_hi": b_all["s_rec_ci"][1],
                    "s_prec_pct": m_all["S_precision_pct"], "s_prec_ci_lo": b_all["s_prec_ci"][0], "s_prec_ci_hi": b_all["s_prec_ci"][1],
                    "v_rec_pct": m_all["V_recall_pct"], "v_rec_ci_lo": b_all["v_rec_ci"][0], "v_rec_ci_hi": b_all["v_rec_ci"][1],
                    "false_S_per_h": m_all["false_S_per_h"],
                    "false_abn_per_h": m_all["false_abn_per_h"],
                    "macro_rec_s_recall_13recs_pct": float(np.mean(rec_s_recs)),
                    "median_rec_s_recall_13recs_pct": float(np.median(rec_s_recs)),
                    "no232_acc_pct": m_no232["accuracy_pct"],
                    "no232_mf1_pct": m_no232["macro_f1_pct"],
                    "no232_s_rec_pct": m_no232["S_recall_pct"],
                    "no232_s_prec_pct": m_no232["S_precision_pct"],
                    "rec232_s_rec_pct": float(100.0 * ((ds2["y"] == 1) & (yp == 1) & (ds2["record_id"] == 232)).sum() / 1382.0),
                })
                br = boot_rows[-1]
                print(f"  {label:40s}: MF1={br['mf1_pct']:5.2f} [{br['mf1_ci_lo']:4.1f},{br['mf1_ci_hi']:4.1f}] | "
                      f"S-R={br['s_rec_pct']:4.1f}% (r232={br['rec232_s_rec_pct']:4.1f}%, no232={br['no232_s_rec_pct']:4.1f}%, "
                      f"m13={br['macro_rec_s_recall_13recs_pct']:4.1f}%) | FA_S/h={br['false_S_per_h']:5.1f}", flush=True)

            pd.DataFrame(per_rec_rows).to_csv(OUT_DIR / "real_ds2_per_record_breakdown.csv", index=False)
            pd.DataFrame(boot_rows).to_csv(OUT_DIR / "real_ds2_bootstrap_ci_summary.csv", index=False)
            pw_rows = []
            base_d = boot_draws["Legacy_2D_CNN_STFT (morph)"]
            for lbl, dr in boot_draws.items():
                if lbl.startswith("Legacy_"):
                    continue
                diff = dr - base_d
                lo, hi = np.percentile(diff, [2.5, 97.5])
                p_val = float(2.0 * min(np.mean(diff <= 0), np.mean(diff >= 0)))
                pw_rows.append({"model_a": lbl, "model_b": "Legacy_2D_CNN_STFT (morph)",
                                "delta_mf1_mean_pp": float(diff.mean()), "ci_lo_pp": float(lo), "ci_hi_pp": float(hi), "p_boot_2sided": p_val})
            pd.DataFrame(pw_rows).to_csv(OUT_DIR / "real_ds2_bootstrap_pairwise.csv", index=False)

    # ------------------------------------------------------------------
    if "4" in stages:
        print("\n=== [4/6] Leave-One-Out (LOO) component ablation on E2 causal (3 models, 3-class, s42) ===", flush=True)
        loo_specs = [
            ("full_E2_causal",         True,  "ecg_clean", "beat_z", "causal_all",      3, "logit_adjusted"),
            ("minus_stratified_split", False, "ecg_clean", "beat_z", "causal_all",      3, "logit_adjusted"),
            ("minus_rr_and_template",  True,  "ecg_clean", "beat_z", "none",            3, "logit_adjusted"),
            ("minus_template_only",    True,  "ecg_clean", "beat_z", "causal_rr_only",  3, "logit_adjusted"),
            ("minus_rr_only",          True,  "ecg_clean", "beat_z", "causal_tpl_only", 3, "logit_adjusted"),
            ("minus_ecg_clean",        True,  "none",      "beat_z", "causal_all",      3, "logit_adjusted"),
            ("minus_beat_z",           True,  "ecg_clean", "lead_z", "causal_all",      3, "logit_adjusted"),
            ("minus_minority_aug",     True,  "ecg_clean", "beat_z", "causal_all",      0, "logit_adjusted"),
            ("minus_imbalance_loss",   True,  "ecg_clean", "beat_z", "causal_all",      3, "ce_none"),
            ("plus_post_rr_E3",        True,  "ecg_clean", "beat_z", "full",            3, "logit_adjusted"),
        ]
        loo_path = OUT_DIR / "real_ds2_loo_ablation.csv"
        loo_rows = pd.read_csv(loo_path).to_dict("records") if loo_path.exists() else []
        done_keys = {(r["config"], r["model"]) for r in loo_rows}
        for cfg, use_strat, flt_m, norm_m, rr_s, aug_f, loss_m in loo_specs:
            todo_m = [m for m in args.loo_models if (cfg, m) not in done_keys]
            if not todo_m:
                continue
            tc = time.perf_counter()
            tr_ds, va_ds = (ds1_str_tr, ds1_str_va) if use_strat else (ds1_pap_tr, ds1_pap_va)
            fd_l = prepare_features(tr_ds, va_ds, ds2, filter_mode=flt_m, norm_mode=norm_m, rr_subset=rr_s, aug_factor=aug_f, seed=42)
            for m in todo_m:
                if m == "MLP":
                    _, vp, pfn = fit_classical_model(m, fd_l, loss_mode=loss_m, seed=42)
                else:
                    me = args.cnn_epochs if m == "2D_CNN_STFT" else 20
                    _, vp, pfn = fit_pytorch_model(m, fd_l, loss_mode=loss_m, seed=42, max_epochs=me, patience=args.cnn_patience)
                tp_ = pfn(fd_l["Xn_te"], fd_l["rr_te"])
                mm = metrics_3c(ds2["y"], tp_.argmax(axis=1), hours=ds2_hours)
                loo_rows.append({"config": cfg, "model": m, "rr_dim": fd_l["rr_dim"], "train_S": int((tr_ds["y"] == 1).sum()), **mm})
                done_keys.add((cfg, m))
            sub_s = " | ".join(f"{r['model']} MF1={r['macro_f1_pct']:.1f} (S={r['S_recall_pct']:.1f})" for r in loo_rows[-len(todo_m):])
            print(f"  {cfg:24s} ({time.perf_counter()-tc:4.1f}s): {sub_s}", flush=True)
            pd.DataFrame(loo_rows).to_csv(loo_path, index=False)

    # ------------------------------------------------------------------
    if "5" in stages:
        print("\n=== [5/6] R-peak robustness: jitter ±5..±20 smp + automated Pan-Tompkins (±150 ms AAMI) ===", flush=True)
        ens_comb = best_ens[1]
        rob_rows = []
        rob_models = ["MLP", "MLP_PyTorch", "2D_CNN_STFT"]
        for j in (0, 5, 10, 15, 20):
            ds_j = ds2 if j == 0 else extract_dataset(raw_all, DS2_ALL, jitter_max=j, jitter_seed=100 + j)
            Xn_j, rr_j = transform_new_ds(ds_j, fd_e2)
            for m in rob_models:
                yp = frozen_pred_fn[m](Xn_j, rr_j).argmax(axis=1)
                mm = metrics_3c(ds_j["y"], yp, hours=ds2_hours)
                rob_rows.append({"condition": f"jitter_pm{j}", "jitter_samples": j, "jitter_ms": round(1000.0 * j / FS, 1),
                                 "model": m, "det_se_pct": 100.0, "det_pp_pct": 100.0,
                                 "median_abs_err_ms": 0.0 if j == 0 else round(1000.0 * j / (2 * FS), 1), **mm})
            ep = sum(frozen_pred_fn[m](Xn_j, rr_j) for m in ens_comb) / len(ens_comb)
            mm_e = metrics_3c(ds_j["y"], ep.argmax(axis=1), hours=ds2_hours)
            rob_rows.append({"condition": f"jitter_pm{j}", "jitter_samples": j, "jitter_ms": round(1000.0 * j / FS, 1),
                             "model": "DS1SelEns", "det_se_pct": 100.0, "det_pp_pct": 100.0,
                             "median_abs_err_ms": 0.0 if j == 0 else round(1000.0 * j / (2 * FS), 1), **mm_e})
            print(f"  jitter ±{j:2d} smp (±{1000*j/FS:4.1f} ms): " +
                  " | ".join(f"{r['model']} MF1={r['macro_f1_pct']:.1f} (S={r['S_recall_pct']:.1f})" for r in rob_rows[-4:]), flush=True)

        tol = int(round(0.150 * FS))
        pt_X, pt_y, pt_rid, pt_sidx, pt_rrp, pt_rrn = [], [], [], [], [], []
        tot_ref_all = tot_det_all = tot_tp_all = 0
        abs_errs, missed_by_cls = [], [0, 0, 0]
        for r in DS2_ALL:
            info = raw_all[r]
            sig = info["sig"]; L = sig.shape[0]
            det = pan_tompkins_detect(sig[:, 0], fs=FS)
            ref_all = info["all_beat_samples"]
            tot_ref_all += len(ref_all); tot_det_all += len(det)
            used = np.zeros(len(det), dtype=bool)
            ref_to_det = {}
            for sp in ref_all:
                if len(det) == 0:
                    continue
                pos = int(np.searchsorted(det, sp))
                best_i, best_d = -1, tol + 1
                for ci in (pos - 1, pos):
                    if 0 <= ci < len(det) and not used[ci]:
                        dd = abs(int(det[ci]) - int(sp))
                        if dd <= tol and dd < best_d:
                            best_d, best_i = dd, ci
                if best_i >= 0:
                    used[best_i] = True; tot_tp_all += 1; ref_to_det[int(sp)] = best_i; abs_errs.append(best_d)
            for sp, sym in zip(info["ann_sample"], info["ann_sym"]):
                if sym not in AAMI_MAP or sp < PRE or sp + POST > L:
                    continue
                cls = AAMI_MAP[sym]
                di = ref_to_det.get(int(sp), None)
                if di is None:
                    missed_by_cls[cls] += 1; continue
                dp_idx = int(det[di])
                if dp_idx < PRE or dp_idx + POST > L:
                    missed_by_cls[cls] += 1; continue
                rr_prev = (dp_idx - int(det[di - 1])) / FS if di > 0 else 0.8
                rr_next = (int(det[di + 1]) - dp_idx) / FS if di + 1 < len(det) else rr_prev
                pt_X.append(sig[dp_idx - PRE : dp_idx + POST].T)
                pt_y.append(cls); pt_rid.append(int(r)); pt_sidx.append(dp_idx)
                pt_rrp.append(max(rr_prev, 0.05)); pt_rrn.append(max(rr_next, 0.05))

        det_se = 100.0 * tot_tp_all / max(tot_ref_all, 1)
        det_pp = 100.0 * tot_tp_all / max(tot_det_all, 1)
        med_err_ms = float(1000.0 * np.median(abs_errs) / FS)
        mean_err_ms = float(1000.0 * np.mean(abs_errs) / FS)
        ds_pt = {
            "X": np.stack(pt_X, axis=0).astype(np.float32), "y": np.asarray(pt_y, dtype=np.int64),
            "record_id": np.asarray(pt_rid, dtype=np.int32), "sample_index": np.asarray(pt_sidx, dtype=np.int32),
            "rr_prev_all": np.asarray(pt_rrp, dtype=np.float32), "rr_next_all": np.asarray(pt_rrn, dtype=np.float32),
        }
        Xn_pt, rr_pt = transform_new_ds(ds_pt, fd_e2)
        print(f"  Pan-Tompkins DS2: Se={det_se:.2f}%, +P={det_pp:.2f}% ({len(ds_pt['y'])}/41889 matched; "
              f"missed N/S/V={missed_by_cls}; median |Δr|={med_err_ms:.1f} ms, mean={mean_err_ms:.1f} ms)", flush=True)
        for m in rob_models + ["DS1SelEns"]:
            if m == "DS1SelEns":
                ep = sum(frozen_pred_fn[mm_](Xn_pt, rr_pt) for mm_ in ens_comb) / len(ens_comb)
                yp = ep.argmax(axis=1)
            else:
                yp = frozen_pred_fn[m](Xn_pt, rr_pt).argmax(axis=1)
            mm = metrics_3c(ds_pt["y"], yp, hours=ds2_hours)
            mm["e2e_S_recall_of_1801_pct"] = 100.0 * mm["S_tp"] / 1801.0
            mm["e2e_V_recall_of_3216_pct"] = 100.0 * mm["V_tp"] / 3216.0
            rob_rows.append({"condition": "pan_tompkins_150ms", "jitter_samples": -1, "jitter_ms": round(mean_err_ms, 1),
                             "model": m, "det_se_pct": det_se, "det_pp_pct": det_pp,
                             "median_abs_err_ms": med_err_ms, "missed_N": missed_by_cls[0],
                             "missed_S": missed_by_cls[1], "missed_V": missed_by_cls[2], **mm})
            print(f"    PT {m:12s}: MF1={mm['macro_f1_pct']:.2f}% | S-R={mm['S_recall_pct']:.1f}% (e2e {mm['e2e_S_recall_of_1801_pct']:.1f}%) | "
                  f"V-R={mm['V_recall_pct']:.1f}% | FA_S/h={mm['false_S_per_h']:.1f}", flush=True)
        pd.DataFrame(rob_rows).to_csv(OUT_DIR / "real_ds2_rpeak_robustness.csv", index=False)

    # ------------------------------------------------------------------
    if "6" in stages:
        print("\n=== [6/6] Controlled E1 cap-2500 MLP (sklearn) vs. MLP-PyTorch gap diagnostic ===", flush=True)
        fd_e1 = prepare_features(ds1_str_tr, ds1_str_va, ds2, rr_subset="full", aug_factor=3, seed=42, normal_cap=2500)
        yb_tr = (fd_e1["y_tr"] != 0).astype(np.int64)
        yb_te = (ds2["y"] != 0).astype(np.int64)
        print(f"  E1 cap-2500 train binary counts [N, S+V] = {np.bincount(yb_tr, minlength=2).tolist()}", flush=True)
        diag_specs = [
            ("sklearn_MLP (early_concat, sw=inv^0.6, Adam, no_es)", "sk", False, True, "logit_adjusted", True, True),
            ("PT_MLP (late_RRFusion, LogitAdj0.6, AdamW, val_es)",  "pt", False, False, "logit_adjusted", False, False),
            ("PT_MLP (early_concat, LogitAdj0.6, AdamW, val_es)",   "pt", True,  False, "logit_adjusted", False, False),
            ("PT_MLP (early_concat, sw=inv^0.6, AdamW, val_es)",    "pt", True,  True,  "logit_adjusted", False, False),
            ("PT_MLP (early_concat, sw=inv^0.6, Adam_L2, no_es60)", "pt", True,  True,  "logit_adjusted", True,  True),
            ("PT_MLP (late_RRFusion, unweighted_CE, AdamW, val_es)","pt", False, False, "ce_none",        False, False),
        ]
        diag_rows = []
        for desc, kind, ec, usw, lm, no_es, adam_l2 in diag_specs:
            if kind == "sk":
                _, _, pfn = fit_classical_model("MLP", fd_e1, loss_mode=lm, seed=42, binary=True)
            else:
                _, _, pfn = fit_pytorch_model(
                    "MLP_PyTorch", fd_e1, loss_mode=lm, seed=42, binary=True,
                    max_epochs=60 if no_es else 30, patience=8,
                    early_concat_mlp=ec, use_sample_weight_loss=usw, no_early_stop=no_es, use_adam_l2=adam_l2,
                )
            pr = pfn(fd_e1["Xn_te"], fd_e1["rr_te"])
            yp = pr.argmax(axis=1)
            acc = 100.0 * accuracy_score(yb_te, yp)
            mf1 = 100.0 * f1_score(yb_te, yp, average="macro")
            bacc = 100.0 * balanced_accuracy_score(yb_te, yp)
            sv_r = 100.0 * ((yb_te == 1) & (yp == 1)).sum() / (yb_te == 1).sum()
            sv_p = 100.0 * ((yb_te == 1) & (yp == 1)).sum() / max((yp == 1).sum(), 1)
            auc = float(roc_auc_score(yb_te, pr[:, 1]))
            ap = float(average_precision_score(yb_te, pr[:, 1]))
            diag_rows.append({"variant": desc, "acc_pct": acc, "mf1_pct": mf1, "bacc_pct": bacc,
                              "sv_rec_pct": sv_r, "sv_prec_pct": sv_p, "roc_auc": auc, "pr_auc_ap": ap})
            print(f"  {desc:55s}: Acc={acc:5.2f}% MF1={mf1:5.2f}% SV-R={sv_r:5.1f}% SV-P={sv_p:5.1f}% AUC={auc:.3f} AP={ap:.3f}", flush=True)
        pd.DataFrame(diag_rows).to_csv(OUT_DIR / "real_ds2_mlp_gap_diagnostic.csv", index=False)

    print(f"\nSTAGES {sorted(stages)} COMPLETE in {time.perf_counter()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
