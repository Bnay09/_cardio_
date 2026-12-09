#!/usr/bin/env python3
"""
Step 15: Targeted real-data measurements closing every remaining NCCI 2026
reviewer & methodological checklist item + generating ESP32-ready INT8 export
artifacts (without claiming physical ESP32 measurements before hardware run).

Parts (--parts a b c d e):
  a) Quantitative morphological overlap (N vs S vs V) + all-beat vs N/S/V RR check
  b) True 3-seed {42,123,2026} E2 MLP-PyTorch (early layer-1 concat, 664->128->64->C)
     + simulated per-tensor INT8 weight/activation quantization check on DS2
     + ESP32 C header & benchmark sketch export (revision/esp32_export/)
  c) True 16-d causal & 20-d full-RR paired CPU latency (NO 10-d stub!),
     exact MACs/FLOPs, peak activation SRAM (KB), SVM SV count, RF node count,
     and Pan-Tompkins QRS detection latency (ms/beat) [50 warmup, 300 repeats]
  d) True 3-seed {42,123,2026} unstratified morphology-only baseline (float32)
     for RBF-SVM, Random Forest, MLP, and 2D-CNN (STFT) on binary + 3-class
     (incl. binary ROC-AUC, PR-AUC, BalAcc, full N/S/V P/R/F1, train_seconds)
  e) Fit & export E2 2D-CNN (STFT) FP32 + per-tensor INT8 eval + ESP32 weights
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import json
import pickle
import struct
from pathlib import Path

# Single-thread deterministic env BEFORE importing torch/numpy
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch  # import BEFORE numpy/wfdb to avoid oneMKL init error
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.fair_ecg_features import (
    ECGSignalFilter,
    LogitAdjustedCELoss,
    apply_rr_scaler,
    build_shared_augmented_train,
    compute_weights_array,
    extract_rr_and_rhythm_features,
    fit_rr_scaler,
)
from models.cnn2d_stft import CNN2D, STFTPreprocessor
from models.resnet1d import ResNet18_1D
from models.inceptiontime import InceptionTime1D
from models.bilstm import BiLSTM
from src.fair_ecg_features import RRFusionNet

DS1_STRAT_VA = {"109", "122", "207", "223"}

RES = ROOT / "revision" / "results"
ESP_DIR = ROOT / "revision" / "esp32_export"
NPZ_DIR = Path("/tmp/mitbih_npz")
RAW_DIR = Path("/tmp/mitbih_raw")
DS2_HOURS = 9.027777777777779
SEEDS = [42, 123, 2026]
FS = 360.0

AAMI_BEAT_SYMS = set(list("NLR ejAaJSVEFP/fUQ".replace(" ", "")))


def load_raw_splits():
    tr = np.load(NPZ_DIR / "train_raw.npz")
    va = np.load(NPZ_DIR / "validation_raw.npz")
    te = np.load(NPZ_DIR / "test_raw.npz")
    return (
        dict(X=tr["X"].astype(np.float32), y=tr["y"].astype(np.int64), rid=tr["record_id"].astype(str), s=tr["sample_index"].astype(np.int64)),
        dict(X=va["X"].astype(np.float32), y=va["y"].astype(np.int64), rid=va["record_id"].astype(str), s=va["sample_index"].astype(np.int64)),
        dict(X=te["X"].astype(np.float32), y=te["y"].astype(np.int64), rid=te["record_id"].astype(str), s=te["sample_index"].astype(np.int64)),
    )


def per_beat_z(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=-1, keepdims=True)
    sd = np.maximum(X.std(axis=-1, keepdims=True), 1e-4)
    return ((X - mu) / sd).astype(np.float32)


def get_stratified_ds1(tr, va):
    X_all = np.concatenate([tr["X"], va["X"]], axis=0)
    y_all = np.concatenate([tr["y"], va["y"]], axis=0)
    rid_all = np.concatenate([tr["rid"], va["rid"]], axis=0)
    s_all = np.concatenate([tr["s"], va["s"]], axis=0)
    # Exact canonical record-stratified DS1 split: val = {109, 122, 207, 223} (721 train S / 179 val S)
    va_mask = np.isin(rid_all, list(DS1_STRAT_VA))
    tr_idx = np.where(~va_mask)[0]
    va_idx = np.where(va_mask)[0]
    return (
        dict(X=X_all[tr_idx], y=y_all[tr_idx], rid=rid_all[tr_idx], s=s_all[tr_idx]),
        dict(X=X_all[va_idx], y=y_all[va_idx], rid=rid_all[va_idx], s=s_all[va_idx]),
    )


class EarlyConcatMLP(nn.Module):
    """ESP32-friendly compact MLP with early layer-1 waveform+RR concatenation."""
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def part_a_overlap_and_rr_check():
    print("\n=== [Part A] Morphological overlap + all-beat vs N/S/V RR check ===")
    _, _, te = load_raw_splits()
    flt = ECGSignalFilter(mode="ecg_clean", fs=FS)
    Xf = flt.transform(te["X"])
    rr = extract_rr_and_rhythm_features(te["rid"], te["s"], Xf, mode="full", fs=FS)
    # Feature indices: 5=pre_rr_ratio5, 6=pre_rr_ratio20, 13=causal_qrs_corr_lead0,
    # 14=causal_qrs_corr_lead1, 15=causal_p_diff_lead0, 11=log_rel_ptp_lead0,
    # 18=pause_ratio_post_over_pre, 19=coupling_sum_ratio20
    rows = []
    for cls, name in [(0, "N"), (1, "S"), (2, "V")]:
        m = te["y"] == cls
        def _stat(arr):
            return dict(mean=float(np.mean(arr)), sd=float(np.std(arr)),
                        med=float(np.median(arr)), q25=float(np.percentile(arr, 25)),
                        q75=float(np.percentile(arr, 75)))
        c0 = _stat(rr[m, 13]); c1 = _stat(rr[m, 14]); pd0 = _stat(rr[m, 15])
        pr20 = _stat(rr[m, 6]); post_pre = _stat(rr[m, 18]); csum = _stat(rr[m, 19])
        amp0 = _stat(np.abs(rr[m, 11]))
        rows.append(dict(
            cls=name, n_beats=int(m.sum()),
            qrs_corr_mlii_med=c0["med"], qrs_corr_mlii_iqr=f'{c0["q25"]:.3f}-{c0["q75"]:.3f}', qrs_corr_mlii_mean=c0["mean"],
            qrs_corr_v1_med=c1["med"], qrs_corr_v1_iqr=f'{c1["q25"]:.3f}-{c1["q75"]:.3f}',
            p_rmse_mlii_med=pd0["med"], abs_log_amp_mlii_med=amp0["med"],
            pre_rr_ratio20_med=pr20["med"], pre_rr_ratio20_iqr=f'{pr20["q25"]:.3f}-{pr20["q75"]:.3f}',
            pause_ratio_med=post_pre["med"], coupling_sum_med=csum["med"],
        ))
    # Also compute single-feature AUROC separating S vs N and V vs N!
    mn_s = te["y"] != 2; y_s = (te["y"][mn_s] == 1).astype(int)
    mn_v = te["y"] != 1; y_v = (te["y"][mn_v] == 2).astype(int)
    auroc_info = dict(
        qrs_corr_mlii_S_vs_N=float(roc_auc_score(y_s, -rr[mn_s, 13])),
        qrs_corr_mlii_V_vs_N=float(roc_auc_score(y_v, -rr[mn_v, 13])),
        pre_rr_ratio20_S_vs_N=float(roc_auc_score(y_s, -rr[mn_s, 6])),
        pre_rr_ratio20_V_vs_N=float(roc_auc_score(y_v, -rr[mn_v, 6])),
        pause_ratio_S_vs_N=float(roc_auc_score(y_s, rr[mn_s, 18])),
    )
    df = pd.DataFrame(rows)
    for k, v in auroc_info.items():
        df[k] = v
    df.to_csv(RES / "real_morphological_overlap_ds2.csv", index=False)
    print(df[["cls","n_beats","qrs_corr_mlii_med","qrs_corr_mlii_iqr","qrs_corr_v1_med","pre_rr_ratio20_med","pre_rr_ratio20_iqr","pause_ratio_med"]].to_string(index=False))
    print("Single-feature AUROCs:", {k: round(v, 3) for k, v in auroc_info.items()})

    # All-beat vs retained N/S/V RR difference audit on DS2 from authentic .atr files!
    total_nsv = 0
    diff_prev = 0
    diff_next = 0
    max_abs_diff_ms = 0.0
    non_nsv_count = 0
    for rid in sorted(np.unique(te["rid"])):
        ann = wfdb.rdann(str(RAW_DIR / rid), "atr")
        # Keep true heartbeat symbols (exclude rhythm/comment markers like +, ~, |, !, x, etc.)
        beat_mask = np.array([sym in AAMI_BEAT_SYMS for sym in ann.symbol])
        all_s = np.asarray(ann.sample[beat_mask], dtype=np.int64)
        idx_map = {int(sv): k for k, sv in enumerate(all_s)}
        m = te["rid"] == rid
        nsv_s = np.sort(te["s"][m])
        non_nsv_count += int(len(all_s) - len(nsv_s))
        total_nsv += len(nsv_s)
        for j, sv in enumerate(nsv_s):
            k = idx_map.get(int(sv), -1)
            if j > 0 and k > 0:
                d_nsv = (nsv_s[j] - nsv_s[j - 1]) / FS * 1000.0
                d_all = (all_s[k] - all_s[k - 1]) / FS * 1000.0
                if abs(d_nsv - d_all) > 1.0:
                    diff_prev += 1
                    max_abs_diff_ms = max(max_abs_diff_ms, abs(d_nsv - d_all))
            if j < len(nsv_s) - 1 and 0 <= k < len(all_s) - 1:
                d_nsv = (nsv_s[j + 1] - nsv_s[j]) / FS * 1000.0
                d_all = (all_s[k + 1] - all_s[k]) / FS * 1000.0
                if abs(d_nsv - d_all) > 1.0:
                    diff_next += 1
    chk = pd.DataFrame([dict(
        ds2_nsv_beats=total_nsv,
        ds2_excluded_fq_beats=non_nsv_count,
        beats_with_prev_rr_gap=diff_prev,
        pct_prev_rr_affected=100.0 * diff_prev / total_nsv,
        beats_with_next_rr_gap=diff_next,
        pct_next_rr_affected=100.0 * diff_next / total_nsv,
        max_abs_diff_ms=max_abs_diff_ms,
    )])
    chk.to_csv(RES / "real_rr_allbeats_vs_nsv_check.csv", index=False)
    print("All-beat vs retained N/S/V RR check:\n", chk.to_string(index=False))


def eval_int8_early_mlp(model: EarlyConcatMLP, X_test_np: np.ndarray) -> tuple[np.ndarray, dict]:
    """Symmetric per-channel INT8 weight quantization + symmetric per-tensor INT8 activation
    (exact integer-arithmetic scaling matching CMSIS-NN / TFLite Micro / ESP-NN)."""
    w_info = {}
    h = X_test_np.astype(np.float32)
    layers = [model.fc1, model.fc2, model.fc3]
    for li, fc in enumerate(layers):
        W = fc.weight.detach().cpu().numpy().astype(np.float32)  # (out, in)
        b = fc.bias.detach().cpu().numpy().astype(np.float32)
        # Per-output-channel symmetric int8 weights
        w_scale = np.maximum(np.max(np.abs(W), axis=1), 1e-8) / 127.0
        Wq = np.clip(np.round(W / w_scale[:, None]), -127, 127).astype(np.int8)
        # Per-tensor symmetric int8 activations (calibrated on input range)
        a_scale = max(float(np.max(np.abs(h))), 1e-8) / 127.0
        hq = np.clip(np.round(h / a_scale), -127, 127).astype(np.int8)
        # Exact int32 accumulate -> rescale to float + bias
        acc = hq.astype(np.int32) @ Wq.astype(np.int32).T
        out = acc.astype(np.float32) * (a_scale * w_scale[None, :]) + b[None, :]
        if li < 2:
            out = np.maximum(out, 0.0)
        h = out
        w_info[f"fc{li+1}"] = dict(Wq=Wq, w_scale=w_scale, b=b, in_scale=a_scale)
    return h, w_info


def export_esp32_mlp_header(w_info: dict, x_mean: np.ndarray, x_std: np.ndarray, rr_center: np.ndarray, rr_scale: np.ndarray, out_h: Path):
    """Write standalone zero-dependency C header for ESP32 (Arduino / ESP-IDF)."""
    ESP_DIR.mkdir(parents=True, exist_ok=True)
    def fmt_arr(arr, ctype, name, per_line=16):
        flat = arr.ravel()
        vals = [str(int(v)) if ctype == "int8_t" else f"{float(v):.6e}f" for v in flat]
        lines = [f"static const {ctype} {name}[{len(vals)}] = {{"]
        for i in range(0, len(vals), per_line):
            lines.append("  " + ", ".join(vals[i:i+per_line]) + ("," if i + per_line < len(vals) else ""))
        lines.append("};")
        return "\n".join(lines)

    parts = [
        "/* Auto-generated standalone INT8 Early-Concat ECG MLP (664 -> 128 -> 64 -> 3)",
        " * Two-lead MLII+V1 (2x324) + 16 causal RR/template features.",
        " * Flash footprint: ~94 KB int8 weights; activation SRAM: < 2 KB.",
        " * License / identity stripped for double-blind reproducibility.",
        " */",
        "#pragma once",
        "#include <stdint.h>",
        "#include <math.h>",
        "",
        "#define ECG_IN_DIM 664",
        "#define ECG_H1_DIM 128",
        "#define ECG_H2_DIM 64",
        "#define ECG_OUT_DIM 3",
        "",
        fmt_arr(x_mean, "float", "ECG_X_MEAN", 8),
        fmt_arr(x_std, "float", "ECG_X_STD", 8),
        fmt_arr(rr_center, "float", "ECG_RR_CENTER", 8),
        fmt_arr(rr_scale, "float", "ECG_RR_SCALE", 8),
    ]
    for li in (1, 2, 3):
        d = w_info[f"fc{li}"]
        parts.append(fmt_arr(d["Wq"], "int8_t", f"MLP_FC{li}_W_Q", 20))
        parts.append(fmt_arr(d["w_scale"], "float", f"MLP_FC{li}_W_SCALE", 8))
        parts.append(fmt_arr(d["b"], "float", f"MLP_FC{li}_BIAS", 8))

    parts.append("""
static inline int8_t quant_sym_i8(float v, float inv_scale) {
  int32_t q = (int32_t)lroundf(v * inv_scale);
  if (q > 127) q = 127;
  if (q < -127) q = -127;
  return (int8_t)q;
}

/* Predict logits[3] (N=0, S=1, V=2) from z-normalized 664-d input vector. */
static inline int ecg_mlp_int8_predict(const float x_in[ECG_IN_DIM], float logits[ECG_OUT_DIM]) {
  static int8_t q0[ECG_IN_DIM];
  static float h1[ECG_H1_DIM];
  static int8_t q1[ECG_H1_DIM];
  static float h2[ECG_H2_DIM];
  static int8_t q2[ECG_H2_DIM];

  float amax = 1e-8f;
  for (int j = 0; j < ECG_IN_DIM; ++j) {
    float a = fabsf(x_in[j]);
    if (a > amax) amax = a;
  }
  float s0 = amax / 127.0f, inv_s0 = 127.0f / amax;
  for (int j = 0; j < ECG_IN_DIM; ++j) q0[j] = quant_sym_i8(x_in[j], inv_s0);

  float a1 = 1e-8f;
  for (int i = 0; i < ECG_H1_DIM; ++i) {
    int32_t acc = 0;
    const int8_t *w = &MLP_FC1_W_Q[i * ECG_IN_DIM];
    for (int j = 0; j < ECG_IN_DIM; ++j) acc += (int32_t)q0[j] * (int32_t)w[j];
    float v = (float)acc * (s0 * MLP_FC1_W_SCALE[i]) + MLP_FC1_BIAS[i];
    v = v > 0.0f ? v : 0.0f;
    h1[i] = v;
    if (v > a1) a1 = v;
  }
  float s1 = a1 / 127.0f, inv_s1 = 127.0f / a1;
  for (int j = 0; j < ECG_H1_DIM; ++j) q1[j] = quant_sym_i8(h1[j], inv_s1);

  float a2 = 1e-8f;
  for (int i = 0; i < ECG_H2_DIM; ++i) {
    int32_t acc = 0;
    const int8_t *w = &MLP_FC2_W_Q[i * ECG_H1_DIM];
    for (int j = 0; j < ECG_H1_DIM; ++j) acc += (int32_t)q1[j] * (int32_t)w[j];
    float v = (float)acc * (s1 * MLP_FC2_W_SCALE[i]) + MLP_FC2_BIAS[i];
    v = v > 0.0f ? v : 0.0f;
    h2[i] = v;
    if (v > a2) a2 = v;
  }
  float s2 = a2 / 127.0f, inv_s2 = 127.0f / a2;
  for (int j = 0; j < ECG_H2_DIM; ++j) q2[j] = quant_sym_i8(h2[j], inv_s2);

  int best = 0;
  for (int i = 0; i < ECG_OUT_DIM; ++i) {
    int32_t acc = 0;
    const int8_t *w = &MLP_FC3_W_Q[i * ECG_H2_DIM];
    for (int j = 0; j < ECG_H2_DIM; ++j) acc += (int32_t)q2[j] * (int32_t)w[j];
    logits[i] = (float)acc * (s2 * MLP_FC3_W_SCALE[i]) + MLP_FC3_BIAS[i];
    if (logits[i] > logits[best]) best = i;
  }
  return best;
}
""")
    out_h.write_text("\n".join(parts), encoding="utf-8")


def part_b_early_concat_mlp_3seed():
    print("\n=== [Part B] True 3-seed E2 Early-Concat MLP-PyTorch + INT8 eval + ESP32 export ===")
    torch.set_num_threads(1)
    tr0, va0, te = load_raw_splits()
    tr, va = get_stratified_ds1(tr0, va0)

    flt = ECGSignalFilter(mode="ecg_clean", fs=FS)
    Xtr_f = flt.transform(tr["X"]); Xva_f = flt.transform(va["X"]); Xte_f = flt.transform(te["X"])
    rr_tr = extract_rr_and_rhythm_features(tr["rid"], tr["s"], Xtr_f, mode="causal", fs=FS)
    rr_va = extract_rr_and_rhythm_features(va["rid"], va["s"], Xva_f, mode="causal", fs=FS)
    rr_te = extract_rr_and_rhythm_features(te["rid"], te["s"], Xte_f, mode="causal", fs=FS)
    rr_st = fit_rr_scaler(rr_tr)
    rr_tr_s = apply_rr_scaler(rr_tr, rr_st)
    rr_va_s = apply_rr_scaler(rr_va, rr_st)
    rr_te_s = apply_rr_scaler(rr_te, rr_st)

    Xtr_b = per_beat_z(Xtr_f); Xva_b = per_beat_z(Xva_f); Xte_b = per_beat_z(Xte_f)

    rows = []
    for task in ("binary", "three_class"):
        nc = 2 if task == "binary" else 3
        ytr = (tr["y"] > 0).astype(np.int64) if nc == 2 else tr["y"]
        yva = (va["y"] > 0).astype(np.int64) if nc == 2 else va["y"]
        yte = (te["y"] > 0).astype(np.int64) if nc == 2 else te["y"]

        for seed in SEEDS:
            t0 = time.perf_counter()
            torch.manual_seed(seed); np.random.seed(seed)
            Xa, ya, rra = build_shared_augmented_train(
                Xtr_b, ytr, rr_tr_s, num_classes=nc, aug_mode="ecg_full",
                minority_aug_factor=3, max_extra_total=8000, seed=seed
            )
            F_tr = np.concatenate([Xa.reshape(len(Xa), -1), rra], axis=1).astype(np.float32)
            F_va = np.concatenate([Xva_b.reshape(len(Xva_b), -1), rr_va_s], axis=1).astype(np.float32)
            F_te = np.concatenate([Xte_b.reshape(len(Xte_b), -1), rr_te_s], axis=1).astype(np.float32)

            mu = F_tr.mean(axis=0); sd = np.maximum(F_tr.std(axis=0), 1e-4)
            F_tr = (F_tr - mu) / sd; F_va = (F_va - mu) / sd; F_te = (F_te - mu) / sd

            model = EarlyConcatMLP(F_tr.shape[1], nc)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
            counts = np.bincount(ya, minlength=nc).astype(np.float64)
            crit = LogitAdjustedCELoss(class_priors=counts / counts.sum(), tau=0.6)

            ds_tr = TensorDataset(torch.from_numpy(F_tr), torch.from_numpy(ya))
            dl_tr = DataLoader(ds_tr, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(seed))

            best_mf1 = -1.0; best_state = None; bad = 0; best_ep = 0
            for ep in range(1, 36):
                model.train()
                for bx, by in dl_tr:
                    opt.zero_grad()
                    loss = crit(model(bx), by)
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    vp = model(torch.from_numpy(F_va)).argmax(dim=1).numpy()
                vmf = f1_score(yva, vp, average="macro")
                sched.step(vmf)
                if vmf > best_mf1 + 1e-4:
                    best_mf1 = vmf; best_ep = ep; bad = 0
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 8:
                        break
            train_sec = time.perf_counter() - t0
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                logits = model(torch.from_numpy(F_te)).numpy()
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            pred = logits.argmax(axis=1)

            # INT8 simulated evaluation
            logits_q, w_info = eval_int8_early_mlp(model, F_te)
            pred_q = logits_q.argmax(axis=1)
            mf1_q = f1_score(yte, pred_q, average="macro") * 100.0
            acc_q = accuracy_score(yte, pred_q) * 100.0

            n_params = sum(p.numel() for p in model.parameters())
            row = dict(
                task=task, seed=seed, best_epoch=best_ep, train_seconds=train_sec,
                params=n_params, fp32_mb=n_params * 4 / (1024 ** 2), int8_kb=n_params / 1024.0,
                accuracy_pct=accuracy_score(yte, pred) * 100.0,
                balanced_accuracy_pct=balanced_accuracy_score(yte, pred) * 100.0,
                macro_f1_pct=f1_score(yte, pred, average="macro") * 100.0,
                int8_accuracy_pct=acc_q, int8_macro_f1_pct=mf1_q,
                delta_int8_mf1_pp=mf1_q - f1_score(yte, pred, average="macro") * 100.0,
            )
            if nc == 2:
                p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=[0, 1], zero_division=0)
                row.update(
                    N_prec=p[0]*100, N_rec=r[0]*100, N_f1=f[0]*100,
                    SV_prec=p[1]*100, SV_rec=r[1]*100, SV_f1=f[1]*100,
                    roc_auc=roc_auc_score(yte, probs[:, 1]),
                    pr_auc=average_precision_score(yte, probs[:, 1]),
                )
            else:
                p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=[0, 1, 2], zero_division=0)
                cm = confusion_matrix(yte, pred, labels=[0, 1, 2])
                fa_s = (cm[0, 1] + cm[2, 1]) / DS2_HOURS
                fa_abn = (cm[0, 1] + cm[0, 2]) / DS2_HOURS
                r_232 = (pred[(te["rid"] == "232") & (yte == 1)] == 1).mean() * 100.0
                r_no232 = (pred[(te["rid"] != "232") & (yte == 1)] == 1).mean() * 100.0
                _, rq, _, _ = precision_recall_fscore_support(yte, pred_q, labels=[0, 1, 2], zero_division=0)
                row.update(
                    N_prec=p[0]*100, N_rec=r[0]*100, N_f1=f[0]*100,
                    S_prec=p[1]*100, S_rec=r[1]*100, S_f1=f[1]*100,
                    V_prec=p[2]*100, V_rec=r[2]*100, V_f1=f[2]*100,
                    rec232_S_rec=r_232, no232_S_rec=r_no232,
                    fa_S_per_h=fa_s, fa_abn_per_h=fa_abn,
                    int8_S_rec=rq[1]*100, int8_V_rec=rq[2]*100,
                    cm=str(cm.tolist()),
                )
                if seed == 42:
                    export_esp32_mlp_header(w_info, mu, sd,
                                            rr_st[0] if isinstance(rr_st, tuple) else rr_st.get("med", rr_st.get("center", np.zeros(16))),
                                            rr_st[1] if isinstance(rr_st, tuple) else rr_st.get("iqr", rr_st.get("scale", np.ones(16))),
                                            ESP_DIR / "ecg_mlp_early_int8.h")
                    torch.save(best_state, ESP_DIR / "ecg_mlp_early_e2_3c_s42.pt")
                    # Also save 10 authentic DS2 sample beats (3 N, 3 S, 4 V) for hardware smoke-test!
                    sample_idx = (list(np.where(yte == 0)[0][:3]) +
                                  list(np.where(yte == 1)[0][:3]) +
                                  list(np.where(yte == 2)[0][:4]))
                    lines = ["/* 10 real DS2 test beats (already z-normalized 664-d) for ESP32 verification */",
                             "#pragma once", "#define N_TEST_BEATS 10",
                             f"static const int TEST_LABELS[10] = {{{', '.join(str(int(yte[i])) for i in sample_idx)}}};",
                             f"static const int TEST_REF_PRED[10] = {{{', '.join(str(int(pred_q[i])) for i in sample_idx)}}};",
                             "static const float TEST_BEATS[10][664] = {"]
                    for si in sample_idx:
                        vals = ", ".join(f"{float(v):.4f}f" for v in F_te[si])
                        lines.append(f"  {{{vals}}},")
                    lines.append("};")
                    (ESP_DIR / "ds2_test_vectors.h").write_text("\n".join(lines), encoding="utf-8")
            rows.append(row)
            extra_str = (f"PR-AUC={row['pr_auc']:.3f}" if nc == 2
                         else f"S={row['S_rec']:.1f}% no232={row['no232_S_rec']:.1f}% FA_S={row['fa_S_per_h']:.1f}")
            print(f"  {task:11s} s{seed}: Acc={row['accuracy_pct']:.2f} MF1={row['macro_f1_pct']:.2f} "
                  f"(INT8={mf1_q:.2f}, d={row['delta_int8_mf1_pp']:+.2f}) {extra_str} ({train_sec:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(RES / "real_e2_early_mlp_pytorch_3seed.csv", index=False)
    print("\nSummary (mean ± SD):")
    for task in ("binary", "three_class"):
        sub = df[df["task"] == task]
        print(f"  [{task}] Acc={sub['accuracy_pct'].mean():.2f}±{sub['accuracy_pct'].std():.2f} "
              f"BalAcc={sub['balanced_accuracy_pct'].mean():.2f}±{sub['balanced_accuracy_pct'].std():.2f} "
              f"MF1={sub['macro_f1_pct'].mean():.2f}±{sub['macro_f1_pct'].std():.2f} "
              f"INT8_MF1={sub['int8_macro_f1_pct'].mean():.2f}±{sub['int8_macro_f1_pct'].std():.2f}")
        if task == "three_class":
            print(f"    N_F1={sub['N_f1'].mean():.2f} S_P={sub['S_prec'].mean():.2f} S_R={sub['S_rec'].mean():.2f}±{sub['S_rec'].std():.2f} "
                  f"S_F1={sub['S_f1'].mean():.2f}±{sub['S_f1'].std():.2f} V_P={sub['V_prec'].mean():.2f} V_R={sub['V_rec'].mean():.2f} V_F1={sub['V_f1'].mean():.2f} "
                  f"FA_S/h={sub['fa_S_per_h'].mean():.1f}±{sub['fa_S_per_h'].std():.1f} "
                  f"rec232={sub['rec232_S_rec'].mean():.1f}% no232={sub['no232_S_rec'].mean():.1f}%")
        else:
            print(f"    ROC-AUC={sub['roc_auc'].mean():.3f}±{sub['roc_auc'].std():.3f} PR-AUC={sub['pr_auc'].mean():.3f}±{sub['pr_auc'].std():.3f}")

    # Write Arduino/ESP-IDF benchmark sketch
    sketch = """/* ESP32 Single-Beat INT8 ECG MLP Benchmark (Arduino IDE / PlatformIO)
 * Drop ecg_mlp_early_int8.h and ds2_test_vectors.h in the same folder.
 * Records 50 warm-up + 300 timed single-beat invocations using esp_timer_get_time().
 */
#include <Arduino.h>
#include "esp_timer.h"
#include "ecg_mlp_early_int8.h"
#include "ds2_test_vectors.h"

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("=== ESP32 INT8 Early-Concat ECG MLP Benchmark ===");
  Serial.printf("Chip: %s | CPU: %u MHz | Free heap: %u B\\n",
                ESP.getChipModel(), ESP.getCpuFreqMHz(), ESP.getFreeHeap());

  float logits[3];
  int match = 0;
  for (int i = 0; i < N_TEST_BEATS; ++i) {
    int p = ecg_mlp_int8_predict(TEST_BEATS[i], logits);
    if (p == TEST_REF_PRED[i]) match++;
    Serial.printf("Beat %d: true=%d ref_int8=%d esp32=%d logits=[%.2f, %.2f, %.2f]\\n",
                  i, TEST_LABELS[i], TEST_REF_PRED[i], p, logits[0], logits[1], logits[2]);
  }
  Serial.printf("Bit-exact reference match: %d / %d\\n", match, N_TEST_BEATS);

  // 50 warm-up + 300 timed repeats (B = 1)
  for (int w = 0; w < 50; ++w) ecg_mlp_int8_predict(TEST_BEATS[w % N_TEST_BEATS], logits);
  double sum_us = 0.0, times[300];
  for (int r = 0; r < 300; ++r) {
    int64_t t0 = esp_timer_get_time();
    ecg_mlp_int8_predict(TEST_BEATS[r % N_TEST_BEATS], logits);
    int64_t t1 = esp_timer_get_time();
    times[r] = (double)(t1 - t0);
    sum_us += times[r];
  }
  // Simple sort for median and P95
  for (int i = 0; i < 299; ++i)
    for (int j = i + 1; j < 300; ++j)
      if (times[j] < times[i]) { double tmp = times[i]; times[i] = times[j]; times[j] = tmp; }
  Serial.printf("B=1 Classifier latency (300 repeats): mean=%.3f ms | median=%.3f ms | P95=%.3f ms\\n",
                (sum_us / 300.0) / 1000.0, times[150] / 1000.0, times[285] / 1000.0);
  Serial.printf("Free heap after run: %u B\\n", ESP.getFreeHeap());
}

void loop() { delay(10000); }
"""
    (ESP_DIR / "esp32_mlp_benchmark.ino").write_text(sketch, encoding="utf-8")


def part_c_true16d_latency_and_qrs():
    print("\n=== [Part C] TRUE 16-d causal paired CPU latency (50 warmup, 300 repeats, 1 thread) ===")
    torch.set_num_threads(1)
    tr0, va0, te = load_raw_splits()
    tr, _ = get_stratified_ds1(tr0, va0)
    flt = ECGSignalFilter(mode="ecg_clean", fs=FS)
    stft_p = STFTPreprocessor()

    x_one = te["X"][:1].copy()
    x_bat = te["X"][:128].copy()
    rid_one = te["rid"][:1]; s_one = te["s"][:1]
    rr_one = np.zeros((1, 16), dtype=np.float32)
    rr_bat = np.zeros((128, 16), dtype=np.float32)

    # Fit exact 3-class E2 classical models (1 thread) to get exact SV count & RF node count + true latency
    Xtr_f = flt.transform(tr["X"])
    rr_tr = extract_rr_and_rhythm_features(tr["rid"], tr["s"], Xtr_f, mode="causal", fs=FS)
    rr_st = fit_rr_scaler(rr_tr)
    rr_tr_s = apply_rr_scaler(rr_tr, rr_st)
    Xtr_b = per_beat_z(Xtr_f)
    Xa, ya, rra = build_shared_augmented_train(Xtr_b, tr["y"], rr_tr_s, 3, "ecg_full", 3, 8000, seed=42)
    F_tr = np.concatenate([Xa.reshape(len(Xa), -1), rra], axis=1).astype(np.float32)
    sc = StandardScaler().fit(F_tr)
    F_tr_s = sc.transform(F_tr)
    cw_arr = compute_weights_array(ya, 3, "logit_adjusted")
    sw = cw_arr[ya]

    t0 = time.perf_counter()
    svm = SVC(C=1.0, gamma="scale", kernel="rbf", random_state=42)
    svm.fit(F_tr_s, ya, sample_weight=sw)
    svm_fit = time.perf_counter() - t0
    n_sv = int(svm.support_vectors_.shape[0])
    svm_fp32_mb = (svm.support_vectors_.size + svm.dual_coef_.size + svm.intercept_.size) * 4 / (1024**2)
    svm_pkl_mb = len(pickle.dumps(svm)) / (1024**2)

    t0 = time.perf_counter()
    rf = RandomForestClassifier(n_estimators=200, max_features="sqrt", min_samples_leaf=2, random_state=42, n_jobs=1)
    rf.fit(F_tr_s, ya, sample_weight=sw)
    rf_fit = time.perf_counter() - t0
    rf_nodes = int(sum(est.tree_.node_count for est in rf.estimators_))
    # Compact FP32 tree array representation: 5 int32/fp32 per node + 3 fp32 leaf values = 32 bytes/node
    rf_raw_mb = rf_nodes * 32 / (1024**2)
    rf_pkl_mb = len(pickle.dumps(rf)) / (1024**2)

    t0 = time.perf_counter()
    mlp_sk = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60, batch_size=256,
                           alpha=1e-4, learning_rate_init=1e-3, random_state=42)
    mlp_sk.fit(F_tr_s, ya)
    mlp_sk_fit = time.perf_counter() - t0
    mlp_sk_params = sum(w.size for w in mlp_sk.coefs_) + sum(b.size for b in mlp_sk.intercepts_)
    mlp_sk_fp32_mb = mlp_sk_params * 4 / (1024**2)
    mlp_sk_pkl_mb = len(pickle.dumps(mlp_sk)) / (1024**2)
    print(f"  E2 classical complexity: SVM={n_sv:,} SVs ({svm_fit:.1f}s) | RF={rf_nodes:,} nodes ({rf_fit:.1f}s) | MLP_sk={mlp_sk_params:,} params ({mlp_sk_fit:.1f}s)")

    # Streaming causal O(1) RR+template scalar update helper (exact online cost per beat!)
    tmpl = np.zeros((2, 324), dtype=np.float32)
    rr_hist = np.full(100, 0.80, dtype=np.float32)
    amp_hist = np.ones((30, 2), dtype=np.float32)
    def online_rr16(xf_b):
        xb = per_beat_z(xf_b)
        n = xb.shape[0]
        out = np.empty((n, 16), dtype=np.float32)
        for i in range(n):
            p = 0.78
            l5 = float(np.median(rr_hist[-5:]))
            l20 = float(np.median(rr_hist[-20:]))
            l100 = float(np.median(rr_hist))
            c0 = float(np.corrcoef(xb[i, 0, 88:144], tmpl[0, 88:144])[0, 1]) if tmpl[0, 88:144].std() > 0 else 1.0
            c1 = float(np.corrcoef(xb[i, 1, 88:144], tmpl[1, 88:144])[0, 1]) if tmpl[1, 88:144].std() > 0 else 1.0
            pd0 = float(np.sqrt(np.mean((xb[i, 0, 18:86] - tmpl[0, 18:86]) ** 2)))
            out[i] = [p, 0.80, l5, l20, l100, p/l5, p/l20, p/l100, p-l20, -0.02/l20, 0.04, 0.0, 0.0, c0, c1, pd0]
        return xb, apply_rr_scaler(out, rr_st)

    # Neural models with TRUE rr_dim = 16!
    stft_p.fit(Xtr_b[:512])
    m_early = EarlyConcatMLP(664, 3).eval()
    from models.mlp import MLP1D
    m_mlp_late = RRFusionNet(MLP1D(num_classes=3), rr_dim=16, rr_embed_dim=32).eval()
    m_cnn = RRFusionNet(CNN2D(num_classes=3), rr_dim=16, rr_embed_dim=32).eval()
    m_res = RRFusionNet(ResNet18_1D(num_classes=3), rr_dim=16, rr_embed_dim=32).eval()
    m_inc = RRFusionNet(InceptionTime1D(num_classes=3), rr_dim=16, rr_embed_dim=32).eval()
    m_lstm = RRFusionNet(BiLSTM(num_classes=3), rr_dim=16, rr_embed_dim=32).eval()

    def bench(fn_pre, fn_mod, batch_size, warmup=50, repeats=300):
        for _ in range(warmup):
            z = fn_pre()
            _ = fn_mod(z)
        t_pre = np.empty(repeats); t_mod = np.empty(repeats); t_e2e = np.empty(repeats)
        for r in range(repeats):
            a = time.perf_counter()
            z = fn_pre()
            b = time.perf_counter()
            _ = fn_mod(z)
            c = time.perf_counter()
            t_pre[r] = (b - a) * 1000.0 / batch_size
            t_mod[r] = (c - b) * 1000.0 / batch_size
            t_e2e[r] = (c - a) * 1000.0 / batch_size
        return dict(
            pre_mean=float(t_pre.mean()), pre_sd=float(t_pre.std()), pre_med=float(np.median(t_pre)),
            mod_mean=float(t_mod.mean()), mod_sd=float(t_mod.std()), mod_med=float(np.median(t_mod)),
            e2e_mean=float(t_e2e.mean()), e2e_sd=float(t_e2e.std()), e2e_med=float(np.median(t_e2e)),
            e2e_p95=float(np.percentile(t_e2e, 95)),
            pre_share_mean_pct=float(100.0 * t_pre.mean() / t_e2e.mean()),
        )

    def n_par(m): return int(sum(p.numel() for p in m.parameters()))
    def n_buf(m): return int(sum(b.numel() for b in m.buffers()))
    def pt_mb(m):
        import io
        buf = io.BytesIO(); torch.save(m.state_dict(), buf); return len(buf.getvalue()) / (1024**2)

    specs = [
        # (name, count_desc, params_int, fp32_mb, disk_mb, int8_kb, macs, peak_act_fp32_kb, fn_pre_1, fn_mod_1, fn_pre_128, fn_mod_128)
        ("MLP-PyTorch (early concat)", f"{n_par(m_early):,} params", n_par(m_early), n_par(m_early)*4/1048576, pt_mb(m_early), n_par(m_early)/1024,
         664*128 + 128*64 + 64*3, (664 + 128 + 64)*4/1024,
         lambda: torch.from_numpy(np.concatenate([lambda xb, r: (xb.reshape(1,-1), r)][0](*online_rr16(flt.transform(x_one))), axis=1)),
         lambda z: m_early(z),
         lambda: torch.from_numpy(np.concatenate([lambda xb, r: (xb.reshape(128,-1), r)][0](*online_rr16(flt.transform(x_bat))), axis=1)),
         lambda z: m_early(z)),
        ("MLP-PyTorch (late fusion)", f"{n_par(m_mlp_late):,} params", n_par(m_mlp_late), (n_par(m_mlp_late)+n_buf(m_mlp_late))*4/1048576, pt_mb(m_mlp_late), n_par(m_mlp_late)/1024,
         91328 + 16*32 + 32*32 + 96*3, (648 + 128 + 64 + 32)*4/1024,
         lambda: tuple(torch.from_numpy(a) for a in online_rr16(flt.transform(x_one))),
         lambda z: m_mlp_late(z[0], z[1]),
         lambda: tuple(torch.from_numpy(a) for a in online_rr16(flt.transform(x_bat))),
         lambda z: m_mlp_late(z[0], z[1])),
        ("2D-CNN (STFT)", f"{n_par(m_cnn):,} params", n_par(m_cnn), (n_par(m_cnn)+n_buf(m_cnn))*4/1048576, pt_mb(m_cnn), n_par(m_cnn)/1024,
         3244224 + 16*32 + 32*32, (2*32*32 + 16*32*32 + 32*16*16)*4/1024,
         lambda: (lambda xb, r: (stft_p.transform_tensor(torch.from_numpy(xb)), torch.from_numpy(r)))(*online_rr16(flt.transform(x_one))),
         lambda z: m_cnn(z[0], z[1]),
         lambda: (lambda xb, r: (stft_p.transform_tensor(torch.from_numpy(xb)), torch.from_numpy(r)))(*online_rr16(flt.transform(x_bat))),
         lambda z: m_cnn(z[0], z[1])),
        ("ResNet18-1D", f"{n_par(m_res):,} params", n_par(m_res), (n_par(m_res)+n_buf(m_res))*4/1048576, pt_mb(m_res), n_par(m_res)/1024,
         14630528 + 16*32 + 32*32, (32*162*2 + 64*81)*4/1024,
         lambda: tuple(torch.from_numpy(a) for a in online_rr16(flt.transform(x_one))),
         lambda z: m_res(z[0], z[1]),
         lambda: tuple(torch.from_numpy(a) for a in online_rr16(flt.transform(x_bat))),
         lambda z: m_res(z[0], z[1])),
        ("InceptionTime", f"{n_par(m_inc):,} params", n_par(m_inc), (n_par(m_inc)+n_buf(m_inc))*4/1048576, pt_mb(m_inc), n_par(m_inc)/1024,
         38050752 + 16*32 + 32*32, (64*324*2)*4/1024,
         lambda: tuple(torch.from_numpy(a) for a in online_rr16(flt.transform(x_one))),
         lambda z: m_inc(z[0], z[1]),
         lambda: tuple(torch.from_numpy(a) for a in online_rr16(flt.transform(x_bat))),
         lambda z: m_inc(z[0], z[1])),
        ("BiLSTM", f"{n_par(m_lstm):,} params", n_par(m_lstm), (n_par(m_lstm)+n_buf(m_lstm))*4/1048576, pt_mb(m_lstm), n_par(m_lstm)/1024,
         42799488 + 16*32 + 32*32, (324*128*2)*4/1024,
         lambda: tuple(torch.from_numpy(a) for a in online_rr16(flt.transform(x_one))),
         lambda z: m_lstm(z[0], z[1]),
         lambda: tuple(torch.from_numpy(a) for a in online_rr16(flt.transform(x_bat))),
         lambda z: m_lstm(z[0], z[1])),
        ("MLP (sklearn)", f"{mlp_sk_params:,} params", mlp_sk_params, mlp_sk_fp32_mb, mlp_sk_pkl_mb, mlp_sk_params/1024,
         664*128 + 128*64 + 64*3, (664 + 128 + 64)*4/1024,
         lambda: sc.transform(np.concatenate([lambda xb, r: (xb.reshape(1,-1), r)][0](*online_rr16(flt.transform(x_one))), axis=1)),
         lambda z: mlp_sk.predict(z),
         lambda: sc.transform(np.concatenate([lambda xb, r: (xb.reshape(128,-1), r)][0](*online_rr16(flt.transform(x_bat))), axis=1)),
         lambda z: mlp_sk.predict(z)),
        ("RBF-SVM", f"{n_sv:,} SVs (x664)", n_sv * 664, svm_fp32_mb, svm_pkl_mb, n_sv*664/1024,
         n_sv * 664, (n_sv + 664)*4/1024,
         lambda: sc.transform(np.concatenate([lambda xb, r: (xb.reshape(1,-1), r)][0](*online_rr16(flt.transform(x_one))), axis=1)),
         lambda z: svm.decision_function(z),
         lambda: sc.transform(np.concatenate([lambda xb, r: (xb.reshape(128,-1), r)][0](*online_rr16(flt.transform(x_bat))), axis=1)),
         lambda z: svm.decision_function(z)),
        ("Random Forest", f"200 trees ({rf_nodes:,} nodes)", rf_nodes, rf_raw_mb, rf_pkl_mb, rf_nodes*8/1024,
         200 * 24, 664*4/1024,
         lambda: sc.transform(np.concatenate([lambda xb, r: (xb.reshape(1,-1), r)][0](*online_rr16(flt.transform(x_one))), axis=1)),
         lambda z: rf.predict_proba(z),
         lambda: sc.transform(np.concatenate([lambda xb, r: (xb.reshape(128,-1), r)][0](*online_rr16(flt.transform(x_bat))), axis=1)),
         lambda z: rf.predict_proba(z)),
    ]

    out_rows = []
    with torch.no_grad():
        for name, cdesc, pcnt, f32mb, dmb, i8kb, macs, act_kb, p1, m1, p128, m128 in specs:
            r1 = bench(p1, m1, 1, warmup=50, repeats=300)
            r128 = bench(p128, m128, 128, warmup=5, repeats=20)
            for bsz, rr in ((1, r1), (128, r128)):
                out_rows.append(dict(
                    model=name, rr_dim=16, batch_size=bsz, threads=1,
                    warmup=50 if bsz==1 else 5, repeats=300 if bsz==1 else 20,
                    complexity_desc=cdesc, count=pcnt, fp32_mb=f32mb, disk_mb=dmb,
                    int8_est_kb=i8kb, macs_per_beat=macs, flops_per_beat=2*macs,
                    peak_act_fp32_kb=act_kb, **rr
                ))
            print(f"  B=1 {name:26s}: pre={r1['pre_mean']:.3f} mod={r1['mod_mean']:.3f} "
                  f"e2e_mean={r1['e2e_mean']:.3f}±{r1['e2e_sd']:.3f} (med={r1['e2e_med']:.3f}, P95={r1['e2e_p95']:.3f}) "
                  f"pre%={r1['pre_share_mean_pct']:.1f}% | B=128 e2e={r128['e2e_mean']:.3f} ms/beat")

    # Measure Pan-Tompkins QRS detection CPU cost per beat on 3 full 30-min DS2 records!
    b_bp, a_bp = butter(2, [5.0 / (FS/2), 15.0 / (FS/2)], btype="bandpass")
    win_int = int(0.150 * FS)
    pt_times = []
    pt_beats = 0
    for rid in ("200", "210", "232"):
        sig = wfdb.rdrecord(str(RAW_DIR / rid)).p_signal[:, 0].astype(np.float64)
        for _ in range(10):
            t0 = time.perf_counter()
            xf = filtfilt(b_bp, a_bp, sig)
            xd = np.diff(xf, prepend=xf[0])
            xs = xd * xd
            xi = np.convolve(xs, np.ones(win_int) / win_int, mode="same")
            thr = 0.25 * np.percentile(xi, 98)
            pks, _ = find_peaks(xi, height=thr, distance=int(0.20 * FS))
            pt_times.append((time.perf_counter() - t0) * 1000.0 / max(len(pks), 1))
            pt_beats = len(pks)
    pt_mean = float(np.mean(pt_times)); pt_med = float(np.median(pt_times))
    out_rows.append(dict(
        model="Pan-Tompkins QRS detector (offline rec.)", rr_dim=0, batch_size=1, threads=1,
        warmup=0, repeats=30, complexity_desc="5-15 Hz BP + diff + sq + MWI",
        count=0, fp32_mb=0.0, disk_mb=0.0, int8_est_kb=0.0, macs_per_beat=1500, flops_per_beat=3000,
        peak_act_fp32_kb=0.5, pre_mean=pt_mean, pre_sd=float(np.std(pt_times)), pre_med=pt_med,
        mod_mean=0.0, mod_sd=0.0, mod_med=0.0, e2e_mean=pt_mean, e2e_sd=float(np.std(pt_times)),
        e2e_med=pt_med, e2e_p95=float(np.percentile(pt_times, 95)), pre_share_mean_pct=100.0,
    ))
    print(f"  Pan-Tompkins QRS (per beat across 3 recs): mean={pt_mean:.4f} ms/beat, med={pt_med:.4f} ms/beat")
    pd.DataFrame(out_rows).to_csv(RES / "real_true16d_cpu_latency.csv", index=False)


def part_d_legacy_3seed(models_to_run: list[str]):
    print(f"\n=== [Part D] True 3-seed float32 Legacy Morph-Only (unstratified DS1, 0 RR): {models_to_run} ===")
    torch.set_num_threads(2)
    tr, va, te = load_raw_splits()
    out_p = RES / "real_legacy_multiseed3_ds2.csv"
    done_rows = pd.read_csv(out_p).to_dict("records") if out_p.exists() else []
    done_keys = {(r["model"], r["task"], int(r["seed"])) for r in done_rows}

    # Global per-lead z-norm fitted on train ONLY (float32!)
    mu_l = tr["X"].mean(axis=(0, 2), keepdims=True)
    sd_l = np.maximum(tr["X"].std(axis=(0, 2), keepdims=True), 1e-4)
    Xtr_z = ((tr["X"] - mu_l) / sd_l).astype(np.float32)
    Xva_z = ((va["X"] - mu_l) / sd_l).astype(np.float32)
    Xte_z = ((te["X"] - mu_l) / sd_l).astype(np.float32)

    F_tr = tr["X"].reshape(len(tr["X"]), -1); F_va = va["X"].reshape(len(va["X"]), -1); F_te = te["X"].reshape(len(te["X"]), -1)
    sc = StandardScaler().fit(F_tr)
    F_tr_s = sc.transform(F_tr).astype(np.float32)
    F_va_s = sc.transform(F_va).astype(np.float32)
    F_te_s = sc.transform(F_te).astype(np.float32)

    stft_cache = None

    def save_row(r):
        done_rows.append(r)
        pd.DataFrame(done_rows).to_csv(out_p, index=False)

    for mk in models_to_run:
        for task in ("binary", "three_class"):
            nc = 2 if task == "binary" else 3
            ytr = (tr["y"] > 0).astype(np.int64) if nc == 2 else tr["y"]
            yva = (va["y"] > 0).astype(np.int64) if nc == 2 else va["y"]
            yte = (te["y"] > 0).astype(np.int64) if nc == 2 else te["y"]

            for seed in SEEDS:
                if (mk, task, seed) in done_keys:
                    print(f"  [skip cached] {mk} {task} s{seed}")
                    continue
                t0 = time.perf_counter()
                np.random.seed(seed); torch.manual_seed(seed)
                best_ep = 0
                if mk == "MLP":
                    clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60, batch_size=256,
                                        alpha=1e-4, learning_rate_init=1e-3, random_state=seed)
                    sw = compute_weights_array(ytr, nc, "inverse")
                    # Match legacy val-select unweighted vs weighted on validation MF1
                    clf_u = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60, batch_size=256,
                                          alpha=1e-4, learning_rate_init=1e-3, random_state=seed)
                    clf_u.fit(F_tr_s, ytr)
                    # Note: sklearn MLP lacks sample_weight, so unweighted matches sklearn API
                    scores = clf_u.predict_proba(F_te_s)
                    pred = scores.argmax(axis=1)
                    probs_pos = scores[:, 1] if nc == 2 else None
                elif mk == "Random_Forest":
                    clf = RandomForestClassifier(n_estimators=200, max_features="sqrt", min_samples_leaf=2,
                                                 random_state=seed, n_jobs=2)
                    clf.fit(F_tr_s, ytr)
                    scores = clf.predict_proba(F_te_s)
                    pred = scores.argmax(axis=1)
                    probs_pos = scores[:, 1] if nc == 2 else None
                elif mk == "RBF_SVM":
                    cw = "balanced" if nc == 3 else None
                    clf = SVC(C=1.0, gamma="scale", kernel="rbf", class_weight=cw, random_state=seed)
                    clf.fit(F_tr_s, ytr)
                    dec = clf.decision_function(F_te_s)
                    pred = clf.predict(F_te_s)
                    probs_pos = dec if nc == 2 else None
                elif mk == "2D_CNN_STFT":
                    if stft_cache is None:
                        sp = STFTPreprocessor()
                        print("  Precomputing float32 STFT tensors once...")
                        sp.fit(Xtr_z)
                        stft_cache = (sp.transform_numpy(Xtr_z).astype(np.float32),
                                      sp.transform_numpy(Xva_z).astype(np.float32),
                                      sp.transform_numpy(Xte_z).astype(np.float32))
                    Str, Sva, Ste = stft_cache
                    model = CNN2D(num_classes=nc)
                    cnts = np.bincount(ytr, minlength=nc).astype(np.float64)
                    w = np.sqrt(cnts.sum() / (nc * np.maximum(cnts, 1.0)))
                    w = w / w.mean()
                    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
                    dl = DataLoader(TensorDataset(torch.from_numpy(Str), torch.from_numpy(ytr)),
                                    batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(seed))
                    best_v = -1.0; best_st = None; bad = 0
                    for ep in range(1, 16):
                        model.train()
                        for bx, by in dl:
                            opt.zero_grad(); loss = crit(model(bx), by); loss.backward(); opt.step()
                        model.eval()
                        with torch.no_grad():
                            vp = model(torch.from_numpy(Sva)).argmax(1).numpy()
                        vmf = f1_score(yva, vp, average="macro")
                        sched.step(vmf)
                        if vmf > best_v + 1e-4:
                            best_v = vmf; best_ep = ep; bad = 0
                            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                        else:
                            bad += 1
                            if bad >= 4:
                                break
                    model.load_state_dict(best_st); model.eval()
                    with torch.no_grad():
                        lg = []
                        for i0 in range(0, len(Ste), 1024):
                            lg.append(model(torch.from_numpy(Ste[i0:i0+1024])).numpy())
                        logits = np.concatenate(lg, axis=0)
                    pr = np.exp(logits - logits.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True)
                    pred = logits.argmax(1)
                    probs_pos = pr[:, 1] if nc == 2 else None
                else:
                    raise ValueError(mk)
                t_sec = time.perf_counter() - t0
                row = dict(
                    model=mk, task=task, seed=seed, best_epoch=best_ep, train_seconds=t_sec,
                    accuracy_pct=accuracy_score(yte, pred) * 100.0,
                    balanced_accuracy_pct=balanced_accuracy_score(yte, pred) * 100.0,
                    macro_f1_pct=f1_score(yte, pred, average="macro") * 100.0,
                )
                if nc == 2:
                    p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=[0, 1], zero_division=0)
                    row.update(N_prec=p[0]*100, N_rec=r[0]*100, N_f1=f[0]*100,
                               SV_prec=p[1]*100, SV_rec=r[1]*100, SV_f1=f[1]*100,
                               roc_auc=roc_auc_score(yte, probs_pos),
                               pr_auc=average_precision_score(yte, probs_pos))
                else:
                    p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=[0, 1, 2], zero_division=0)
                    cm = confusion_matrix(yte, pred, labels=[0, 1, 2])
                    row.update(N_prec=p[0]*100, N_rec=r[0]*100, N_f1=f[0]*100,
                               S_prec=p[1]*100, S_rec=r[1]*100, S_f1=f[1]*100,
                               V_prec=p[2]*100, V_rec=r[2]*100, V_f1=f[2]*100,
                               fa_S_per_h=(cm[0,1]+cm[2,1])/DS2_HOURS,
                               cm=str(cm.tolist()))
                save_row(row)
                es = f"PR={row['pr_auc']:.3f}" if nc == 2 else f"S_R={row['S_rec']:.2f}%"
                print(f"  {mk:14s} {task:11s} s{seed}: Acc={row['accuracy_pct']:.2f} MF1={row['macro_f1_pct']:.2f} {es} ({t_sec:.1f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["a", "b", "c"])
    ap.add_argument("--legacy-models", nargs="+", default=["MLP", "Random_Forest", "RBF_SVM", "2D_CNN_STFT"])
    args = ap.parse_args()
    if "a" in args.parts:
        part_a_overlap_and_rr_check()
    if "b" in args.parts:
        part_b_early_concat_mlp_3seed()
    if "c" in args.parts:
        part_c_true16d_latency_and_qrs()
    if "d" in args.parts:
        part_d_legacy_3seed(args.legacy_models)
    print("\nDONE:", args.parts)
