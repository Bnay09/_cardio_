#!/usr/bin/env python3
"""Train the CARDIO 2D-CNN (STFT) and 648-D MLP for ESP32-S3 INT8 export.

This is a thin driver around the authentic functions in
``esp32_com6_kit/export_weights.py`` so that the checkpoints used for the
firmware export are saved for independent evaluation.

Protocol (identical to export_weights.py --train-missing):
  * MLP: sklearn MLPClassifier(128, 64), max_iter=60, alpha=1e-4, seed.
  * CNN: CNN2D, sqrt-CE class weights, AdamW, ReduceLROnPlateau, patience 4,
    15 epochs, best validation macro-F1.
  * CNN preprocessing: legacy Part-D (train raw z-norm, then STFT preprocessor
    fitted on the normalized training waveforms).
  * MLP preprocessing: train-only median imputation + z-scaling.

Outputs (per task) under esp32_deploy/artifacts/<task>/:
  mlp.joblib, cnn.pt, cnn_preprocess_stats.json, mlp_preprocess.npz,
  test_predictions_pc.csv, train_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parent
REPO = DEPLOY.parent
KIT = REPO / "esp32_com6_kit"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(KIT))

import export_weights as ew  # noqa: E402
from models.cnn2d_stft import STFTPreprocessor  # noqa: E402


def class_weights(y, nc, power):
    cnts = np.bincount(y, minlength=nc).astype(np.float64)
    w = (cnts.sum() / (nc * np.maximum(cnts, 1.0))) ** power
    return (w / w.mean()).astype(np.float32)


def train_mlp_tuned(Xtr, ytr, seed, weights, max_iter):
    from sklearn.neural_network import MLPClassifier
    clf = MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=max_iter, batch_size=256,
        alpha=1e-4, learning_rate_init=1e-3, random_state=seed,
        early_stopping=True, n_iter_no_change=12, validation_fraction=0.1,
    )
    clf.fit(Xtr, ytr, sample_weight=weights[ytr])
    return clf


def resolve_device(name):
    import torch
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_cnn_tuned(Str, ytr, Sva, yva, seed, num_classes, weights, epochs, patience,
                    device):
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score
    from models.cnn2d_stft import CNN2D

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        print(f"      CUDA device: {torch.cuda.get_device_name(0)}")
    model = CNN2D(num_classes=num_classes).to(device)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    Xtr = torch.from_numpy(Str).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    Xva = torch.from_numpy(Sva).to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    n = len(ytr_t)
    bs = 128
    best_v, best_st, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen, device=device)
        for b in range(0, n, bs):
            idx = perm[b:b + bs]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xtr[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(Xva).argmax(1).cpu().numpy()
        vmf = f1_score(yva, vp, average="macro", zero_division=0)
        sched.step(vmf)
        print(f"      epoch {ep:02d}: val macro-F1={vmf*100:.2f}%")
        if vmf > best_v + 1e-4:
            best_v = vmf
            bad = 0
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_st)
    model.cpu()
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, best_v


def tune_logit_offsets(logits, y, nc):
    """Coordinate-ascent per-class logit offsets maximizing validation macro-F1."""
    from sklearn.metrics import f1_score
    off = np.zeros(nc, dtype=np.float32)
    grid = np.arange(-4.0, 4.01, 0.25, dtype=np.float32)
    best = f1_score(y, (logits + off).argmax(1), average="macro", zero_division=0)
    for _ in range(3):
        improved = False
        for c in range(nc):
            base = off[c]
            for g in grid:
                off[c] = g
                f = f1_score(y, (logits + off).argmax(1), average="macro", zero_division=0)
                if f > best + 1e-6:
                    best, base, improved = f, g, True
            off[c] = base
        if not improved:
            break
    return off, best


def build_legacy_stft(tr, va, te):
    """Recreate the Part-D double-normalized STFT pipeline from export_weights."""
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
    lead_mean = (mu_l.reshape(2) + sp.lead_mean.numpy().reshape(2) * sd_l.reshape(2)).astype(np.float32)
    lead_std = (sd_l.reshape(2) * sp.lead_std.numpy().reshape(2)).astype(np.float32)
    spec_mean = sp.spec_mean.numpy().reshape(2).astype(np.float32)
    spec_std = sp.spec_std.numpy().reshape(2).astype(np.float32)
    stats = dict(
        protocol="legacy_part_d_raw_znorm_then_stft_fit",
        lead_mean=lead_mean.tolist(),
        lead_std=lead_std.tolist(),
        lead_inv_std=(1.0 / np.maximum(lead_std, 1e-6)).tolist(),
        feature_mean=spec_mean.tolist(),
        feature_std=spec_std.tolist(),
        feature_inv_std=(1.0 / np.maximum(spec_std, 1e-6)).tolist(),
    )
    return Str, Sva, Ste, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["three_class", "binary"], required=True)
    ap.add_argument("--data-dir", type=Path,
                    default=REPO / "outputs" / "datasets" / "resnet18_mlii_v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--balance-power", type=float, default=0.75,
                    help="Class-weight exponent: 0=unweighted, 0.5=sqrt, 1=inverse frequency")
    ap.add_argument("--mlp-max-iter", type=int, default=200)
    ap.add_argument("--cnn-epochs", type=int, default=30)
    ap.add_argument("--cnn-patience", type=int, default=6)
    ap.add_argument("--no-tune-offsets", action="store_true",
                    help="Disable validation-tuned per-class logit offsets")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch intra-op threads on CPU (0 = torch default)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="CNN training device (default: CUDA if available)")
    args = ap.parse_args()

    if args.threads > 0:
        import torch
        torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    print(f"      CNN training device: {device}")

    out = DEPLOY / "artifacts" / args.task
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading NPZ splits from {args.data_dir}")
    tr, va, te = ew.load_npz_splits(args.data_dir)
    nc = 3 if args.task == "three_class" else 2
    ytr = tr["y"] if nc == 3 else (tr["y"] > 0).astype(np.int64)
    yva = va["y"] if nc == 3 else (va["y"] > 0).astype(np.int64)
    yte = te["y"] if nc == 3 else (te["y"] > 0).astype(np.int64)
    print(f"      train={len(ytr)} val={len(yva)} test={len(yte)} classes={nc}")
    print(f"      train class counts {np.bincount(ytr, minlength=nc).tolist()}")
    print(f"      val   class counts {np.bincount(yva, minlength=nc).tolist()}")
    print(f"      test  class counts {np.bincount(yte, minlength=nc).tolist()}")
    cw = class_weights(ytr, nc, args.balance_power)
    print(f"      class weights (power={args.balance_power}): {cw.tolist()}")

    # ---- MLP ----
    print("[2/5] Training 648-D MLP (sklearn, seed=%d, max_iter=%d)" % (args.seed, args.mlp_max_iter))
    Ftr = tr["X"].reshape(len(tr["X"]), -1)
    Fva = va["X"].reshape(len(va["X"]), -1)
    Fte = te["X"].reshape(len(te["X"]), -1)
    imp_med, scl_mean, scl_inv = ew.fit_mlp_preprocess(Ftr)
    Ftr_s = ew.mlp_preprocess(Ftr, imp_med, scl_mean, scl_inv)
    Fva_s = ew.mlp_preprocess(Fva, imp_med, scl_mean, scl_inv)
    Fte_s = ew.mlp_preprocess(Fte, imp_med, scl_mean, scl_inv)
    mlp = train_mlp_tuned(Ftr_s, ytr, args.seed, cw, args.mlp_max_iter)
    import joblib
    W1, b1, W2, b2, W3, b3 = ew.mlp_weights_from_sklearn(mlp)
    W3e, b3e = ew.mlp_export_output_weights(W3, b3)
    val_logits, _, _ = ew.mlp_forward_numpy(Fva_s, W1, b1, W2, b2, W3e, b3e)
    off_mlp = np.zeros(nc, dtype=np.float32)
    if not args.no_tune_offsets:
        off_mlp, vmf = tune_logit_offsets(val_logits, yva, nc)
        if nc == 2 and mlp.intercepts_[-1].size == 1:
            delta = float(off_mlp[1] - off_mlp[0])
            mlp.intercepts_[-1] = (mlp.intercepts_[-1] + delta).astype(np.float64)
        else:
            mlp.intercepts_[-1] = (mlp.intercepts_[-1] + off_mlp).astype(np.float64)
        print(f"      MLP val-tuned offsets: {off_mlp.tolist()} (val macro-F1={vmf*100:.2f}%)")
    joblib.dump(mlp, out / "mlp.joblib")
    np.savez(out / "mlp_preprocess.npz", median=imp_med, mean=scl_mean,
             inv_std=scl_inv)
    mlp_pred_te = mlp.predict(Fte_s).astype(np.int64)
    mlp_pred_va = mlp.predict(Fva_s).astype(np.int64)
    print(f"      MLP val acc={np.mean(mlp_pred_va == yva)*100:.2f}% "
          f"test acc={np.mean(mlp_pred_te == yte)*100:.2f}%")

    # ---- CNN ----
    print("[3/5] Building STFT features (legacy Part-D protocol)")
    Str, Sva, Ste, cnn_stats = build_legacy_stft(tr, va, te)
    (out / "cnn_preprocess_stats.json").write_text(json.dumps(cnn_stats, indent=2))
    print("[4/5] Training 2D-CNN (seed=%d, cap=%d epochs, patience=%d)"
          % (args.seed, args.cnn_epochs, args.cnn_patience))
    cnn, best_vmf = train_cnn_tuned(Str, ytr, Sva, yva, args.seed, nc, cw,
                                    args.cnn_epochs, args.cnn_patience, device)
    import torch
    off_cnn = np.zeros(nc, dtype=np.float32)
    if not args.no_tune_offsets:
        with torch.no_grad():
            val_logits = cnn(torch.from_numpy(Sva)).numpy()
        off_cnn, vmf = tune_logit_offsets(val_logits, yva, nc)
        with torch.no_grad():
            cnn.classifier[2].bias.add_(torch.tensor(off_cnn))
        print(f"      CNN val-tuned offsets: {off_cnn.tolist()} (val macro-F1={vmf*100:.2f}%)")
    torch.save(cnn.state_dict(), out / "cnn.pt")
    with torch.no_grad():
        cnn_pred_va = cnn(torch.from_numpy(Sva)).argmax(1).numpy().astype(np.int64)
        cnn_pred_te = cnn(torch.from_numpy(Ste)).argmax(1).numpy().astype(np.int64)
    print(f"      CNN val acc={np.mean(cnn_pred_va == yva)*100:.2f}% "
          f"test acc={np.mean(cnn_pred_te == yte)*100:.2f}%")

    # ---- Save the exact DS2 test arrays used by the host C evaluation ----
    test_dir = DEPLOY / "artifacts" / "test_data"
    test_dir.mkdir(parents=True, exist_ok=True)
    te["X"].astype(np.float32).tofile(test_dir / "X_test.bin")
    te["y"].astype(np.int32).tofile(test_dir / "y_test_multiclass.bin")
    (test_dir / "test_meta.json").write_text(json.dumps(dict(
        n=len(te["y"]), shape=list(te["X"].shape), classes=["N", "S", "V"],
        records=sorted(set(te["rid"].tolist())),
        counts_multiclass=np.bincount(te["y"], minlength=3).tolist(),
    ), indent=2))

    summary = dict(
        task=args.task, nc=nc, seed=args.seed,
        n_train=len(ytr), n_val=len(yva), n_test=len(yte),
        balance_power=args.balance_power,
        class_weights=cw.tolist(),
        cnn_train_device=str(device),
        mlp_max_iter=args.mlp_max_iter,
        cnn_epochs_cap=args.cnn_epochs,
        cnn_best_val_macro_f1_pct=float(best_vmf * 100),
        mlp_logit_offsets=off_mlp.tolist(),
        cnn_logit_offsets=off_cnn.tolist(),
        mlp_val_accuracy_pct=float(np.mean(mlp_pred_va == yva) * 100),
        mlp_test_accuracy_pct=float(np.mean(mlp_pred_te == yte) * 100),
        cnn_val_accuracy_pct=float(np.mean(cnn_pred_va == yva) * 100),
        cnn_test_accuracy_pct=float(np.mean(cnn_pred_te == yte) * 100),
        mlp_n_iter=int(mlp.n_iter_),
        cnn_params=int(sum(p.numel() for p in cnn.parameters())),
        mlp_params=int(sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)),
    )
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print("[5/5] Saved:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
