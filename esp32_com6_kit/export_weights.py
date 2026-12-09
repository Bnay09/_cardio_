#!/usr/bin/env python3
"""
Export trained ECG models to ESP32-S3 C headers (FP32 + INT8) and embed a
fixed stratified DS2 test subset for on-device validation.

Primary target (per user request): best model first = 2D-CNN (STFT).
Also exports the 648-D MLP (648 -> 128 -> 64 -> C) for comparison.

Inputs (run on Windows PC where MIT-BIH data + trained checkpoints live):
  - Either --data-dir containing train_raw.npz / validation_raw.npz / test_raw.npz
    (as produced by experiments/33_build_two_lead_dataset.py), OR
  - --mitbih-dir pointing at the PhysioNet MIT-BIH directory (requires wfdb).
  - --mlp-checkpoint (.joblib/.pkl sklearn MLPClassifier) and/or
    --cnn-checkpoint (.pt CNN2D state_dict or full model).
  - If a checkpoint is missing and --train-missing is given, the script trains
    seed-42 float32 models with the Part-D protocol of
    revision/15_ncci_final_measurements.py (MLP: sklearn unweighted;
    CNN: sqrt-CE, AdamW, ReduceLROnPlateau, patience=4, max 15 epochs).

Outputs (C headers for the PlatformIO firmware and Arduino IDE sketches):
  - mlp_weights_fp32.h, mlp_weights_int8.h
  - cnn2d_weights_fp32.h, cnn2d_weights_int8.h
  - ds2_embedded_beats.h (raw 2x324 beats + labels + PC FP32 predictions)
  - export_manifest.json + embedded_beats_selection.csv

Hard Rule 1: No on-device numbers are produced here. These headers only
carry weights + a fixed DS2 subset; all latency/accuracy numbers must come
from raw COM6 serial logs captured by capture_com6.py/.ps1.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

KIT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = KIT_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

PRE_SAMPLES = 108
POST_SAMPLES = 216
WINDOW = PRE_SAMPLES + POST_SAMPLES  # 324
FS = 360.0
REQUIRED_LEADS = ("MLII", "V1")
CLASS_TO_ID = {"N": 0, "S": 1, "V": 2}
AAMI_MAPPING = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
}


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_npz_splits(data_dir: Path):
    tr = np.load(data_dir / "train_raw.npz")
    va = np.load(data_dir / "validation_raw.npz")
    te = np.load(data_dir / "test_raw.npz")
    def _d(z):
        return dict(
            X=z["X"].astype(np.float32),
            y=z["y"].astype(np.int64),
            rid=z["record_id"].astype(str),
            s=z["sample_index"].astype(np.int64),
        )
    return _d(tr), _d(va), _d(te)


def extract_from_mitbih(mitbih_dir: Path):
    import wfdb  # lazy: only needed for raw extraction

    DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
           "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
           "223", "230"]
    DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
           "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
           "233", "234"]
    VAL = {"201", "203", "209", "223"}

    def _extract(rid: str):
        path = mitbih_dir / rid
        header = wfdb.rdheader(str(path))
        if not all(lead in header.sig_name for lead in REQUIRED_LEADS):
            return None
        record = wfdb.rdrecord(str(path))
        ann = wfdb.rdann(str(path), "atr")
        if record.fs != FS:
            raise ValueError(f"{rid}: unexpected fs {record.fs}")
        idx = [record.sig_name.index(lead) for lead in REQUIRED_LEADS]
        signals = record.p_signal[:, idx].astype(np.float32).T
        X, y, s = [], [], []
        for sample, symbol in zip(ann.sample, ann.symbol):
            label = AAMI_MAPPING.get(symbol)
            if label not in CLASS_TO_ID:
                continue
            start = int(sample) - PRE_SAMPLES
            end = int(sample) + POST_SAMPLES
            if start < 0 or end > signals.shape[1]:
                continue
            win = signals[:, start:end]
            if win.shape != (2, WINDOW):
                continue
            X.append(win)
            y.append(CLASS_TO_ID[label])
            s.append(int(sample))
        if not X:
            return None
        return dict(X=np.stack(X).astype(np.float32),
                    y=np.asarray(y, dtype=np.int64),
                    rid=np.full(len(y), rid, dtype="U3"),
                    s=np.asarray(s, dtype=np.int64))

    def _merge(records):
        parts = [p for p in (_extract(r) for r in records) if p is not None]
        return dict(
            X=np.concatenate([p["X"] for p in parts], axis=0),
            y=np.concatenate([p["y"] for p in parts], axis=0),
            rid=np.concatenate([p["rid"] for p in parts], axis=0),
            s=np.concatenate([p["s"] for p in parts], axis=0),
        )

    train_recs = [r for r in DS1 if r not in VAL]
    val_recs = sorted(VAL)
    return _merge(train_recs), _merge(val_recs), _merge(DS2)


# --------------------------------------------------------------------------
# MLP helpers
# --------------------------------------------------------------------------
def fit_mlp_preprocess(Xtr_flat: np.ndarray):
    """Fallback train-only preprocessing when a bundled scaler is unavailable."""
    X64 = np.asarray(Xtr_flat, dtype=np.float64)
    median = np.nanmedian(X64, axis=0)
    Xi = np.where(np.isnan(X64), median, X64)
    mean = Xi.mean(axis=0)
    std = np.maximum(Xi.std(axis=0), 1e-12)
    return (median.astype(np.float32), mean.astype(np.float32),
            (1.0 / std).astype(np.float32))


def mlp_preprocess_from_bundle(bundle: dict):
    """Use the exact SimpleImputer + StandardScaler saved by experiment 50."""
    imp = bundle.get("imputer")
    scl = bundle.get("scaler")
    if imp is None or scl is None or not hasattr(scl, "mean_"):
        return None
    median = np.asarray(imp.statistics_, dtype=np.float32)
    mean = np.asarray(scl.mean_, dtype=np.float32)
    scale = np.asarray(scl.scale_, dtype=np.float64)
    inv = (1.0 / np.maximum(scale, 1e-12)).astype(np.float32)
    return median, mean, inv


def mlp_preprocess(X_flat, median, mean, inv_std):
    X = np.where(np.isnan(X_flat), median, X_flat)
    return ((X - mean) * inv_std).astype(np.float32)


def mlp_weights_from_sklearn(clf):
    # sklearn coefs_: (in, out) -> firmware wants (out, in) row-major.
    W1 = clf.coefs_[0].T.astype(np.float32)   # [128][648]
    b1 = clf.intercepts_[0].astype(np.float32)
    W2 = clf.coefs_[1].T.astype(np.float32)   # [64][128]
    b2 = clf.intercepts_[1].astype(np.float32)
    W3 = clf.coefs_[2].T.astype(np.float32)   # [C][64]
    b3 = clf.intercepts_[2].astype(np.float32)
    return W1, b1, W2, b2, W3, b3


def mlp_export_output_weights(W3, b3):
    """Return a two-logit head for sklearn's binary single-sigmoid MLP.

    sklearn stores a binary MLPClassifier with one output row z.  Its positive
    class prediction is equivalent to argmax([-z/2, +z/2], axis=1).  Exporting
    that pair preserves the decision function while letting the firmware use
    the same C-way argmax path for binary and three-class models.  Multi-output
    heads are already in the required (out, in) layout and are not modified.
    """
    W3 = np.asarray(W3, dtype=np.float32)
    b3 = np.asarray(b3, dtype=np.float32)
    if W3.ndim != 2 or b3.ndim != 1 or W3.shape[0] != b3.shape[0]:
        raise ValueError(f"Inconsistent MLP output head: W3={W3.shape}, b3={b3.shape}")
    if W3.shape[0] == 1:
        return (np.vstack((-0.5 * W3[0], 0.5 * W3[0])).astype(np.float32),
                np.asarray([-0.5 * b3[0], 0.5 * b3[0]], dtype=np.float32))
    return W3, b3


def mlp_forward_numpy(Xn, W1, b1, W2, b2, W3, b3):
    h1 = np.maximum(Xn @ W1.T + b1, 0.0)
    h2 = np.maximum(h1 @ W2.T + b2, 0.0)
    logits = h2 @ W3.T + b3
    return logits, h1, h2


def load_mlp_checkpoint(path: Path):
    """Return (sklearn_mlp, optional_bundle) for raw or experiment-50 joblib files."""
    try:
        import joblib
        obj = joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            obj = pickle.load(f)
    if isinstance(obj, dict) and hasattr(obj.get("model"), "coefs_"):
        return obj["model"], obj
    if not hasattr(obj, "coefs_"):
        raise TypeError(f"{path} does not contain an sklearn MLPClassifier")
    return obj, None


def train_mlp(Xtr_s, ytr, seed: int):
    from sklearn.neural_network import MLPClassifier
    clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60, batch_size=256,
                        alpha=1e-4, learning_rate_init=1e-3, random_state=seed)
    clf.fit(Xtr_s, ytr)
    return clf


# --------------------------------------------------------------------------
# CNN helpers
# --------------------------------------------------------------------------
def fold_bn(conv_w: np.ndarray, bn_w, bn_b, bn_mean, bn_var, eps: float):
    scale = bn_w / np.sqrt(bn_var + eps)          # [out]
    Wf = conv_w * scale[:, None, None, None]
    bf = bn_b - bn_mean * scale
    return Wf.astype(np.float32), bf.astype(np.float32)


def cnn_weights_folded(model):
    sd = model.state_dict()
    eps = float(model.features[1].eps)
    out = {}
    for i, (ck, bk) in enumerate([(0, 1), (4, 5), (8, 9), (12, 13)], start=1):
        W = sd[f"features.{ck}.weight"].detach().cpu().numpy().astype(np.float32)
        g = sd[f"features.{bk}.weight"].detach().cpu().numpy().astype(np.float32)
        b = sd[f"features.{bk}.bias"].detach().cpu().numpy().astype(np.float32)
        m = sd[f"features.{bk}.running_mean"].detach().cpu().numpy().astype(np.float32)
        v = sd[f"features.{bk}.running_var"].detach().cpu().numpy().astype(np.float32)
        Wf, bf = fold_bn(W, g, b, m, v, eps)
        out[f"W{i}"] = Wf
        out[f"b{i}"] = bf
    out["Wfc"] = sd["classifier.2.weight"].detach().cpu().numpy().astype(np.float32)
    out["bfc"] = sd["classifier.2.bias"].detach().cpu().numpy().astype(np.float32)
    return out


def load_cnn_checkpoint(path: Path, num_classes: int):
    import torch
    from models.cnn2d_stft import CNN2D
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict"):
            if isinstance(obj.get(key), dict):
                obj = obj[key]
                break
    if isinstance(obj, dict) and any(k.startswith(("features.", "module.features.")) for k in obj):
        obj = { (k[7:] if k.startswith("module.") else k): v for k, v in obj.items() }
        model = CNN2D(num_classes=num_classes)
        model.load_state_dict(obj)
    else:
        model = obj  # full model object
    model.eval()
    return model


def train_cnn(Str, ytr, Sva, yva, seed: int, num_classes: int):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.metrics import f1_score
    from models.cnn2d_stft import CNN2D

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CNN2D(num_classes=num_classes)
    cnts = np.bincount(ytr, minlength=num_classes).astype(np.float64)
    w = np.sqrt(cnts.sum() / (num_classes * np.maximum(cnts, 1.0)))
    w = w / w.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    dl = DataLoader(TensorDataset(torch.from_numpy(Str), torch.from_numpy(ytr)),
                    batch_size=128, shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    best_v, best_st, bad = -1.0, None, 0
    for _ep in range(1, 16):
        model.train()
        for bx, by in dl:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(torch.from_numpy(Sva)).argmax(1).numpy()
        vmf = f1_score(yva, vp, average="macro")
        sched.step(vmf)
        if vmf > best_v + 1e-4:
            best_v = vmf
            bad = 0
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    model.load_state_dict(best_st)
    model.eval()
    return model


def cnn_activation_maxima(model, S_cal: np.ndarray):
    """Max |activation| per stage on calibration spectrograms (float32)."""
    import torch
    maxima = [0.0, 0.0, 0.0, 0.0, 0.0]  # a0 input, a1..a3 pooled, a4 GAP
    maxima[0] = float(np.max(np.abs(S_cal)))
    feats = model.features
    with torch.no_grad():
        for i0 in range(0, len(S_cal), 256):
            x = torch.from_numpy(S_cal[i0:i0 + 256].astype(np.float32))
            h = x
            for idx, layer in enumerate(feats):
                h = layer(h)
                if idx == 3:
                    maxima[1] = max(maxima[1], float(h.abs().max()))
                elif idx == 7:
                    maxima[2] = max(maxima[2], float(h.abs().max()))
                elif idx == 11:
                    maxima[3] = max(maxima[3], float(h.abs().max()))
                elif idx == 15:
                    maxima[4] = max(maxima[4], float(h.abs().max()))
    return maxima


# --------------------------------------------------------------------------
# Quantization + C header writers
# --------------------------------------------------------------------------
def quant_per_channel(W: np.ndarray):
    """Symmetric per-output-channel INT8 quantization. Returns (q, scale)."""
    flat = W.reshape(W.shape[0], -1)
    scale = np.maximum(np.max(np.abs(flat), axis=1), 1e-12) / 127.0
    q = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8)
    return q.reshape(W.shape), scale.astype(np.float32)


def quant_activation_scales(maxima) -> list[float]:
    """Convert absolute activation maxima to symmetric INT8 quant scales.

    Kernels consume ``scale = max_abs / 127``. Storing max_abs itself would
    collapse activations to {-1,0,1} and severely distort INT8 inference.
    """
    return [max(float(a) / 127.0, 1e-12) for a in maxima]


def _fmt_f32(v: float) -> str:
    value = float(np.float32(v))
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "INFINITY" if value > 0.0 else "(-INFINITY)"
    return repr(value)


def write_f32_array(f, name: str, arr: np.ndarray, per_line: int = 8):
    flat = np.asarray(arr, dtype=np.float32).ravel()
    f.write(f"static const float {name}[{flat.size}] = {{\n")
    for i in range(0, flat.size, per_line):
        f.write("    " + ", ".join(_fmt_f32(v) for v in flat[i:i + per_line]) + ",\n")
    f.write("};\n\n")


def write_i8_array(f, name: str, arr: np.ndarray, per_line: int = 16):
    flat = np.asarray(arr, dtype=np.int8).ravel()
    f.write(f"static const int8_t {name}[{flat.size}] = {{\n")
    for i in range(0, flat.size, per_line):
        f.write("    " + ", ".join(str(int(v)) for v in flat[i:i + per_line]) + ",\n")
    f.write("};\n\n")


def write_int_array(f, name: str, arr, per_line: int = 16):
    flat = np.asarray(arr).ravel()
    f.write(f"static const int {name}[{flat.size}] = {{\n")
    for i in range(0, flat.size, per_line):
        f.write("    " + ", ".join(str(int(v)) for v in flat[i:i + per_line]) + ",\n")
    f.write("};\n\n")


def sha256_file(path: Path | None) -> str | None:
    if path is None:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Main export
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--mitbih-dir", type=Path, default=None)
    ap.add_argument("--mlp-checkpoint", type=Path, default=None)
    ap.add_argument("--cnn-checkpoint", type=Path, default=None)
    ap.add_argument("--cnn-preprocess", type=Path, default=None,
                    help="Primary 2D-CNN preprocessing.json (experiment 40/41). "
                         "Uses its single raw-lead normalization plus STFT feature stats; "
                         "omit for the legacy double-normalized Part-D protocol.")
    ap.add_argument("--train-missing", action="store_true",
                    help="Train seed-42 float32 models if checkpoints are missing.")
    ap.add_argument("--task", choices=["three_class", "binary"], default="three_class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-per-class", type=int, default=20,
                    help="Embedded DS2 beats per class (total = n_per_class * n_classes).")
    ap.add_argument("--select-seed", type=int, default=20261210)
    ap.add_argument("--out-mlp-include", type=Path,
                    default=KIT_ROOT / "firmware" / "mlp_esp32s3" / "include")
    ap.add_argument("--out-cnn-include", type=Path,
                    default=KIT_ROOT / "firmware" / "cnn2d_esp32s3" / "include")
    ap.add_argument("--manifest", type=Path, default=None)
    args = ap.parse_args()

    if args.data_dir is None and args.mitbih_dir is None:
        ap.error("Provide --data-dir (NPZ splits) or --mitbih-dir (raw PhysioNet).")
    if args.mlp_checkpoint is None and args.cnn_checkpoint is None and not args.train_missing:
        ap.error("Provide at least one checkpoint, or use --train-missing.")

    print("[1/6] Loading splits ...")
    if args.data_dir is not None:
        tr, va, te = load_npz_splits(args.data_dir)
    else:
        tr, va, te = extract_from_mitbih(args.mitbih_dir)
    print(f"      train={len(tr['y'])} val={len(va['y'])} test={len(te['y'])}")

    nc = 3 if args.task == "three_class" else 2
    def _labels(y):
        return y if nc == 3 else (y > 0).astype(np.int64)
    ytr, yva, yte = _labels(tr["y"]), _labels(va["y"]), _labels(te["y"])

    # ---- Load MLP checkpoint first so its saved preprocessing can be reused ----
    mlp_clf = None
    mlp_bundle = None
    if args.mlp_checkpoint is not None:
        print("      Loading sklearn MLP checkpoint ...")
        mlp_clf, mlp_bundle = load_mlp_checkpoint(args.mlp_checkpoint)

    # ---- MLP preprocessing (raw flat + median imputer + StandardScaler) ----
    Ftr = tr["X"].reshape(len(tr["X"]), -1)
    Fva = va["X"].reshape(len(va["X"]), -1)
    Fte = te["X"].reshape(len(te["X"]), -1)
    bundled_pre = mlp_preprocess_from_bundle(mlp_bundle) if mlp_bundle else None
    if bundled_pre is not None:
        imp_med, scl_mean, scl_inv = bundled_pre
        print("      MLP preprocessing: reused bundled imputer + scaler")
    else:
        imp_med, scl_mean, scl_inv = fit_mlp_preprocess(Ftr)
        print("      MLP preprocessing: fitted on training split only")
    Ftr_s = mlp_preprocess(Ftr, imp_med, scl_mean, scl_inv)
    Fva_s = mlp_preprocess(Fva, imp_med, scl_mean, scl_inv)
    Fte_s = mlp_preprocess(Fte, imp_med, scl_mean, scl_inv)

    # ---- CNN preprocessing ----
    from models.cnn2d_stft import CNN2D, STFTPreprocessor  # noqa: E402
    cnn_direct_primary = args.cnn_preprocess is not None
    if cnn_direct_primary:
        # experiments/40_train_2dcnn_stft.py: one raw-lead normalization,
        # then STFT and train-fitted spectrogram normalization.
        cp = json.loads(args.cnn_preprocess.read_text())
        mu_l = np.asarray(cp["lead_mean"], dtype=np.float32).reshape(1, 2, 1)
        sd_l = np.maximum(
            np.asarray(cp["lead_std"], dtype=np.float32).reshape(1, 2, 1), 1e-6)
        sp = STFTPreprocessor(
            lead_mean=mu_l.reshape(2), lead_std=sd_l.reshape(2),
            spec_mean=np.asarray(cp["feature_mean"], dtype=np.float32),
            spec_std=np.asarray(cp["feature_std"], dtype=np.float32),
        )
        Str = sp.transform_numpy(tr["X"]).astype(np.float32)
        Sva = sp.transform_numpy(va["X"]).astype(np.float32)
        Ste = sp.transform_numpy(te["X"]).astype(np.float32)
        lead_mean = mu_l.reshape(2).astype(np.float32)
        lead_std = sd_l.reshape(2).astype(np.float32)
        spec_mean = np.asarray(cp["feature_mean"], dtype=np.float32).reshape(2)
        print(f"      CNN preprocessing: reused {args.cnn_preprocess}")
    else:
        # Legacy Part-D protocol: raw z-norm, then STFT preprocessor fitted on
        # the already-normalized training waveforms (a second ~0/1 lead norm).
        mu_l = tr["X"].mean(axis=(0, 2), keepdims=True)
        sd_l = np.maximum(tr["X"].std(axis=(0, 2), keepdims=True), 1e-4)
        Xtr_z = ((tr["X"] - mu_l) / sd_l).astype(np.float32)
        Xva_z = ((va["X"] - mu_l) / sd_l).astype(np.float32)
        Xte_z = ((te["X"] - mu_l) / sd_l).astype(np.float32)
        sp = STFTPreprocessor()
        sp.fit(Xtr_z)
        Str = sp.transform_numpy(Xtr_z).astype(np.float32)
        Sva = sp.transform_numpy(Xva_z).astype(np.float32)
        Ste = sp.transform_numpy(Xte_z).astype(np.float32)
        # Compose the two lead normalizations for one firmware operation.
        lead_mean = (mu_l.reshape(2) + sp.lead_mean.numpy().reshape(2) * sd_l.reshape(2)).astype(np.float32)
        lead_std = (sd_l.reshape(2) * sp.lead_std.numpy().reshape(2)).astype(np.float32)
        spec_mean = sp.spec_mean.numpy().reshape(2).astype(np.float32)
        print("      CNN preprocessing: fitted legacy Part-D STFT stats on train")
    lead_inv = (1.0 / np.maximum(lead_std, 1e-6)).astype(np.float32)
    spec_inv = (1.0 / np.maximum(sp.spec_std.numpy().reshape(2), 1e-6)).astype(np.float32)

    # ---- Load or train models ----
    print("[2/6] Loading / training models ...")
    cnn_model = None
    if mlp_clf is None and args.train_missing:
        print("      Training sklearn MLP (seed=%d) ..." % args.seed)
        mlp_clf = train_mlp(Ftr_s, ytr, args.seed)
    if args.cnn_checkpoint is not None:
        cnn_model = load_cnn_checkpoint(args.cnn_checkpoint, nc)
    elif args.train_missing:
        print("      Training 2D-CNN STFT float32 (seed=%d, patience=4) ..." % args.seed)
        cnn_model = train_cnn(Str, ytr, Sva, yva, args.seed, nc)

    # ---- Embedded stratified DS2 subset (fixed seed) ----
    print("[3/6] Selecting embedded DS2 subset ...")
    rng = np.random.default_rng(args.select_seed)
    sel_idx, sel_true = [], []
    for c in range(nc):
        pool = np.where(yte == c)[0]
        if len(pool) < args.n_per_class:
            raise RuntimeError(f"Class {c} has only {len(pool)} DS2 beats; "
                               f"cannot select {args.n_per_class}.")
        chosen = np.sort(rng.choice(pool, size=args.n_per_class, replace=False))
        sel_idx.extend(chosen.tolist())
        sel_true.extend([c] * args.n_per_class)
    sel_idx = np.asarray(sel_idx, dtype=np.int64)
    sel_true = np.asarray(sel_true, dtype=np.int64)
    X_emb_raw = te["X"][sel_idx].astype(np.float32)          # (N,2,324)
    X_emb_flat = X_emb_raw.reshape(len(X_emb_raw), -1)       # (N,648)
    print(f"      Embedded {len(sel_idx)} beats ({args.n_per_class} x {nc} classes), "
          f"seed={args.select_seed}")

    # ---- PC FP32 predictions on embedded subset ----
    print("[4/6] Computing PC FP32 reference predictions ...")
    mlp_pc_pred = np.full(len(sel_idx), -1, dtype=np.int64)
    cnn_pc_pred = np.full(len(sel_idx), -1, dtype=np.int64)
    if mlp_clf is not None:
        mlp_pc_pred = mlp_clf.predict(mlp_preprocess(X_emb_flat, imp_med, scl_mean, scl_inv)).astype(np.int64)
    if cnn_model is not None:
        import torch
        if cnn_direct_primary:
            S_emb = sp.transform_numpy(X_emb_raw).astype(np.float32)
        else:
            S_emb = sp.transform_numpy(
                ((X_emb_raw - mu_l) / sd_l).astype(np.float32)).astype(np.float32)
        with torch.no_grad():
            cnn_pc_pred = cnn_model(torch.from_numpy(S_emb)).argmax(1).numpy().astype(np.int64)

    # ---- Calibration maxima (training data only) ----
    print("[5/6] Calibrating INT8 activation scales on training data ...")
    cal_n = min(4096, len(Ftr_s))
    cal_rng = np.random.default_rng(args.seed)
    cal_idx = np.sort(cal_rng.choice(len(Ftr_s), size=cal_n, replace=False))
    print(f"      INT8 calibration: {cal_n} train beats, seed={args.seed}")
    mlp_act_max = [0.0, 0.0, 0.0]
    cnn_act_max = [0.0] * 5
    if mlp_clf is not None:
        W1, b1, W2, b2, W3, b3 = mlp_weights_from_sklearn(mlp_clf)
        _, h1, h2 = mlp_forward_numpy(Ftr_s[cal_idx], W1, b1, W2, b2, W3, b3)
        mlp_act_max = [float(np.max(np.abs(Ftr_s[cal_idx]))),
                       float(np.max(h1)), float(np.max(h2))]
    if cnn_model is not None:
        cnn_act_max = cnn_activation_maxima(cnn_model, Str[cal_idx])
    mlp_act = quant_activation_scales(mlp_act_max)
    cnn_act = quant_activation_scales(cnn_act_max)

    # ---- Write headers ----
    print("[6/6] Writing C headers ...")
    args.out_mlp_include.mkdir(parents=True, exist_ok=True)
    args.out_cnn_include.mkdir(parents=True, exist_ok=True)

    mlp_binary_expanded = False
    mlp_num_outputs = None
    if mlp_clf is not None:
        W1, b1, W2, b2, W3, b3 = mlp_weights_from_sklearn(mlp_clf)
        mlp_binary_expanded = (W3.shape[0] == 1)
        W3, b3 = mlp_export_output_weights(W3, b3)
        mlp_num_outputs = int(W3.shape[0])
        if mlp_num_outputs != nc:
            raise ValueError(
                f"Task declares {nc} classes but MLP export head has "
                f"{mlp_num_outputs} outputs; refusing to write inconsistent firmware")
        with open(args.out_mlp_include / "mlp_weights_fp32.h", "w") as f:
            f.write("/* Auto-generated by export_weights.py — DO NOT EDIT. */\n")
            f.write("#pragma once\n#include <stdint.h>\n#include <math.h>\n\n")
            f.write(f"#define MLP_NUM_CLASSES {mlp_num_outputs}\n\n")
            write_f32_array(f, "MLP_IMP_MEDIAN", imp_med)
            write_f32_array(f, "MLP_SCL_MEAN", scl_mean)
            write_f32_array(f, "MLP_SCL_INV_STD", scl_inv)
            write_f32_array(f, "MLP_W1_F32", W1)
            write_f32_array(f, "MLP_B1_F32", b1)
            write_f32_array(f, "MLP_W2_F32", W2)
            write_f32_array(f, "MLP_B2_F32", b2)
            write_f32_array(f, "MLP_W3_F32", W3)
            write_f32_array(f, "MLP_B3_F32", b3)
        W1q, W1s = quant_per_channel(W1)
        W2q, W2s = quant_per_channel(W2)
        W3q, W3s = quant_per_channel(W3)
        with open(args.out_mlp_include / "mlp_weights_int8.h", "w") as f:
            f.write("/* Auto-generated by export_weights.py — DO NOT EDIT. */\n")
            f.write("#pragma once\n#include <stdint.h>\n#include <math.h>\n\n")
            write_i8_array(f, "MLP_W1_I8", W1q)
            write_f32_array(f, "MLP_W1_SCALE", W1s)
            write_i8_array(f, "MLP_W2_I8", W2q)
            write_f32_array(f, "MLP_W2_SCALE", W2s)
            write_i8_array(f, "MLP_W3_I8", W3q)
            write_f32_array(f, "MLP_W3_SCALE", W3s)
            for i, a in enumerate(mlp_act):
                f.write(f"static const float MLP_ACT{i}_SCALE = {_fmt_f32(a)};\n")
            f.write("\n")

    if cnn_model is not None:
        cw = cnn_weights_folded(cnn_model)
        with open(args.out_cnn_include / "cnn2d_weights_fp32.h", "w") as f:
            f.write("/* Auto-generated by export_weights.py — DO NOT EDIT. */\n")
            f.write("#pragma once\n#include <stdint.h>\n#include <math.h>\n\n")
            f.write(f"#define CNN_NUM_CLASSES {nc}\n\n")
            write_f32_array(f, "CNN_LEAD_MEAN", lead_mean)
            write_f32_array(f, "CNN_LEAD_INV_STD", lead_inv)
            write_f32_array(f, "CNN_SPEC_MEAN", spec_mean)
            write_f32_array(f, "CNN_SPEC_INV_STD", spec_inv)
            write_f32_array(f, "CNN_W1_F32", cw["W1"])
            write_f32_array(f, "CNN_B1_F32", cw["b1"])
            write_f32_array(f, "CNN_W2_F32", cw["W2"])
            write_f32_array(f, "CNN_B2_F32", cw["b2"])
            write_f32_array(f, "CNN_W3_F32", cw["W3"])
            write_f32_array(f, "CNN_B3_F32", cw["b3"])
            write_f32_array(f, "CNN_W4_F32", cw["W4"])
            write_f32_array(f, "CNN_B4_F32", cw["b4"])
            write_f32_array(f, "CNN_WFC_F32", cw["Wfc"])
            write_f32_array(f, "CNN_BFC_F32", cw["bfc"])
        with open(args.out_cnn_include / "cnn2d_weights_int8.h", "w") as f:
            f.write("/* Auto-generated by export_weights.py — DO NOT EDIT. */\n")
            f.write("#pragma once\n#include <stdint.h>\n#include <math.h>\n\n")
            for i in range(1, 5):
                q, s = quant_per_channel(cw[f"W{i}"])
                write_i8_array(f, f"CNN_W{i}_I8", q)
                write_f32_array(f, f"CNN_W{i}_SCALE", s)
            q, s = quant_per_channel(cw["Wfc"])
            write_i8_array(f, "CNN_WFC_I8", q)
            write_f32_array(f, "CNN_WFC_SCALE", s)
            for i, a in enumerate(cnn_act):
                f.write(f"static const float CNN_ACT{i}_SCALE = {_fmt_f32(a)};\n")
            f.write("\n")

    # Embedded beats header (shared by both firmwares)
    beats_h = (
        "/* Auto-generated by export_weights.py — fixed stratified DS2 subset. */\n"
        "#pragma once\n#include <stdint.h>\n#include <math.h>\n\n"
        f"#define DS2_NUM_BEATS {len(sel_idx)}\n"
        f"#define DS2_SELECT_SEED {args.select_seed}\n\n"
    )
    with open(args.out_mlp_include / "ds2_embedded_beats.h", "w") as f:
        f.write(beats_h)
        f.write(f"static const float DS2_BEATS_RAW[DS2_NUM_BEATS][648] = {{\n")
        for row in X_emb_flat:
            f.write("    {" + ", ".join(_fmt_f32(v) for v in row) + "},\n")
        f.write("};\n\n")
        write_int_array(f, "DS2_TRUE_LABELS", sel_true)
        write_int_array(f, "DS2_MLP_PC_FP32_PRED", mlp_pc_pred)
        write_int_array(f, "DS2_CNN_PC_FP32_PRED", cnn_pc_pred)
    (args.out_cnn_include / "ds2_embedded_beats.h").write_text(
        (args.out_mlp_include / "ds2_embedded_beats.h").read_text())

    manifest = dict(
        task=args.task, seed=args.seed, select_seed=args.select_seed,
        n_per_class=args.n_per_class, n_beats=int(len(sel_idx)),
        class_counts={str(c): int(np.sum(sel_true == c)) for c in range(nc)},
        mlp_checkpoint=str(args.mlp_checkpoint) if args.mlp_checkpoint else None,
        cnn_checkpoint=str(args.cnn_checkpoint) if args.cnn_checkpoint else None,
        mlp_checkpoint_sha256=sha256_file(args.mlp_checkpoint),
        cnn_checkpoint_sha256=sha256_file(args.cnn_checkpoint),
        cnn_preprocess_json=str(args.cnn_preprocess) if args.cnn_preprocess else None,
        mlp_origin=("trained_Part-D" if args.train_missing and args.mlp_checkpoint is None
                    else "user-supplied" if args.mlp_checkpoint is not None else "not_exported"),
        cnn_origin=("trained_Part-D_float32_STFT" if args.train_missing and args.cnn_checkpoint is None
                    else "user-supplied" if args.cnn_checkpoint is not None else "not_exported"),
        checkpoint_protocol=(
            "missing model(s) trained with Part-D seed=%d; 2D-CNN uses "
            "15-epoch cap/patience 4 float32 STFT; supplied checkpoints unchanged" % args.seed
            if args.train_missing else
            "user-supplied checkpoint(s); see preprocessing provenance below"
        ),
        cnn_preprocessing=(
            "single raw-lead normalization from supplied preprocessing.json"
            if cnn_direct_primary else
            "legacy Part-D raw z-norm + fitted second ~0/1 lead norm"
        ) + " -> n_fft=64 hop=16 periodic Hann center=False -> 33x17 |STFT| -> "
            "log1p -> bilinear 32x32 (align_corners=False) -> train spectrogram z-norm",
        mlp_preprocessing=(
            "flatten 648 -> bundled experiment-50 imputer + scaler"
            if bundled_pre is not None else
            "flatten 648 -> train median-impute -> train z-scale"
        ),
        calibration_beats=int(cal_n),
        mlp_num_outputs=mlp_num_outputs,
        mlp_binary_single_sigmoid_expanded_to_two_logits=mlp_binary_expanded,
        mlp_activation_maxima=mlp_act_max,
        cnn_activation_maxima=cnn_act_max,
        mlp_activation_scales=mlp_act,
        cnn_activation_scales=cnn_act,
        lead_mean=lead_mean.tolist(), lead_inv_std=lead_inv.tolist(),
        spec_mean=spec_mean.tolist(), spec_inv_std=spec_inv.tolist(),
    )
    man_path = args.manifest or (KIT_ROOT / "logs" / "export_manifest.json")
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(manifest, indent=2))
    sel_csv = man_path.parent / "embedded_beats_selection.csv"
    with open(sel_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["beat_id", "ds2_index", "true", "mlp_pc_fp32_pred", "cnn_pc_fp32_pred",
                    "record_id", "sample_index"])
        for i, (di, t, mp, cp) in enumerate(zip(sel_idx, sel_true, mlp_pc_pred, cnn_pc_pred)):
            w.writerow([i, int(di), int(t), int(mp), int(cp),
                        str(te["rid"][di]), int(te["s"][di])])
    print(f"      Manifest: {man_path}")
    print(f"      Selection: {sel_csv}")
    print("DONE. For PlatformIO: pio run -t upload (see build_flash.ps1).")
    print("      For Arduino IDE: python arduino_ide/prepare_sketches.py, then")
    print("      open arduino_ide/cnn2d_esp32s3/ or arduino_ide/mlp_esp32s3/.")
    print("      Capture authentic COM6 logs before reporting edge results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
