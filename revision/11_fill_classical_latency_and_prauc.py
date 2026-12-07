#!/usr/bin/env python3
"""
Train exact `paper_ds1` (N_train=36,557, N_val=10,528, N_test=41,889) classical
models matching `experiments/50_classical_twolead_controlled.py` to populate all
previously pending RBF-SVM & Random Forest complexity/latency rows (Table VII-A/B)
and real `paper_ds1` binary ROC-AUC / PR-AUC values.

Outputs:
  - revision/results/classical_paper_ds1_complexity_latency.csv
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "revision" / "results"
DATA = Path("/tmp/mitbih_npz")
SEED = 42


def load_raw(split: str):
    with np.load(DATA / f"{split}_raw.npz", allow_pickle=False) as d:
        X = d["X"].astype(np.float32).reshape(-1, 648)
        y3 = d["y"].astype(np.int64)
    return X, y3


def time_pipeline(imp, scl, model, X_sample: np.ndarray, batch_size: int,
                  warmup: int, repeats: int, is_rf: bool, threads: int):
    if is_rf:
        model.set_params(n_jobs=threads)
    xb = np.ascontiguousarray(X_sample[:batch_size], dtype=np.float32)

    # Warm-up
    for _ in range(warmup):
        xp = scl.transform(imp.transform(xb))
        _ = model.predict(xp)

    pre_ms, mod_ms, e2e_ms = [], [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        xp = scl.transform(imp.transform(xb))
        t1 = time.perf_counter()
        _ = model.predict(xp)
        t2 = time.perf_counter()
        pre_ms.append((t1 - t0) * 1000.0 / batch_size)
        mod_ms.append((t2 - t1) * 1000.0 / batch_size)
        e2e_ms.append((t2 - t0) * 1000.0 / batch_size)

    pre_med = float(np.median(pre_ms))
    mod_med = float(np.median(mod_ms))
    e2e_med = float(np.median(e2e_ms))
    e2e_p95 = float(np.percentile(e2e_ms, 95))
    pre_share = 100.0 * pre_med / max(e2e_med, 1e-12)
    return pre_med, mod_med, e2e_med, e2e_p95, pre_share


def measure_complexity(family: str, model, imp, scl, X_val_s: np.ndarray):
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        joblib.dump({"imputer": imp, "scaler": scl, "model": model}, tmp_path, compress=0)
        disk_mb = tmp_path.stat().st_size / (1024.0 * 1024.0)
    finally:
        tmp_path.unlink(missing_ok=True)

    if family == "RBF_SVM":
        n_sv = int(model.support_vectors_.shape[0])
        n_feat = int(model.support_vectors_.shape[1])
        # Support vectors (n_sv x 648) + dual_coef + intercept
        n_elems = model.support_vectors_.size + model.dual_coef_.size + model.intercept_.size
        raw_fp64_mb = n_elems * 8.0 / (1024.0 * 1024.0)
        raw_fp32_mb = n_elems * 4.0 / (1024.0 * 1024.0)
        # Forward RBF kernel ops: ~n_sv * n_feat MACs (squared diff + dot)
        macs_per_beat = float(n_sv * n_feat)
        desc = f"{n_sv:,} SVs × {n_feat}"
        extra = n_sv
    elif family == "Random_Forest":
        trees = model.estimators_
        total_nodes = int(sum(t.tree_.node_count for t in trees))
        total_leaves = int(sum(t.tree_.n_leaves for t in trees))
        # Per node: feature(i4), threshold(f8), left(i4), right(i4) + value(n_classes f8)
        n_classes = int(model.n_classes_)
        raw_bytes = sum(
            t.tree_.children_left.nbytes
            + t.tree_.children_right.nbytes
            + t.tree_.feature.nbytes
            + t.tree_.threshold.nbytes
            + t.tree_.value.nbytes
            for t in trees
        )
        raw_fp64_mb = raw_bytes / (1024.0 * 1024.0)
        raw_fp32_mb = (total_nodes * (4 * 3 + 4 + 4 * n_classes)) / (1024.0 * 1024.0)
        # Mean comparisons per beat across all 200 trees on validation subset
        dp = model.decision_path(X_val_s[:1000])[0]
        mean_comps = float(dp.sum(axis=1).mean()) - len(trees)  # internal splits
        macs_per_beat = mean_comps
        desc = f"200 trees ({total_nodes:,} nodes)"
        extra = total_nodes
    else:
        n_params = int(sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_))
        raw_fp64_mb = n_params * 8.0 / (1024.0 * 1024.0)
        raw_fp32_mb = n_params * 4.0 / (1024.0 * 1024.0)
        macs_per_beat = float(sum(w.size for w in model.coefs_))
        desc = f"{n_params:,} params"
        extra = n_params
    return desc, extra, raw_fp32_mb, raw_fp64_mb, disk_mb, macs_per_beat


def main():
    X_tr, y3_tr = load_raw("train")
    X_va, y3_va = load_raw("validation")
    X_te, y3_te = load_raw("test")
    assert len(X_tr) == 36557 and len(X_va) == 10528 and len(X_te) == 41889

    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    X_tr_s = scl.fit_transform(imp.fit_transform(X_tr)).astype(np.float32)
    X_va_s = scl.transform(imp.transform(X_va)).astype(np.float32)
    X_te_s = scl.transform(imp.transform(X_te)).astype(np.float32)

    rows = []
    for task in ["binary", "three_class"]:
        if task == "binary":
            y_tr = (y3_tr != 0).astype(np.int64)
            y_va = (y3_va != 0).astype(np.int64)
            y_te = (y3_te != 0).astype(np.int64)
        else:
            y_tr, y_va, y_te = y3_tr, y3_va, y3_te

        for family in ["RBF_SVM", "Random_Forest", "MLP"]:
            best = None
            t_search = 0.0
            for weighted in [False, True]:
                t0 = time.perf_counter()
                if family == "RBF_SVM":
                    clf = SVC(kernel="rbf", C=1.0, gamma="scale",
                              class_weight="balanced" if weighted else None,
                              cache_size=1000, random_state=SEED)
                    clf.fit(X_tr_s, y_tr)
                elif family == "Random_Forest":
                    clf = RandomForestClassifier(
                        n_estimators=200, max_features="sqrt", min_samples_leaf=2,
                        class_weight="balanced_subsample" if weighted else None,
                        random_state=SEED, n_jobs=2,
                    )
                    clf.fit(X_tr_s, y_tr)
                else:
                    clf = MLPClassifier(
                        hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
                        alpha=1e-4, batch_size=256, learning_rate_init=1e-3,
                        max_iter=50, early_stopping=True, validation_fraction=0.1,
                        n_iter_no_change=6, random_state=SEED,
                    )
                    if weighted:
                        sw = compute_sample_weight("balanced", y_tr)
                        clf.fit(X_tr_s, y_tr, sample_weight=sw)
                    else:
                        clf.fit(X_tr_s, y_tr)
                fit_s = time.perf_counter() - t0
                t_search += fit_s
                vp = clf.predict(X_va_s)
                vf1 = float(f1_score(y_va, vp, average="macro", zero_division=0))
                print(f"[{task}|{family}] weighted={weighted} val_mf1={vf1*100:.2f}% fit={fit_s:.1f}s", flush=True)
                if best is None or vf1 > best[0]:
                    best = (vf1, weighted, clf, fit_s)

            vf1, weighted, clf, fit_s = best
            tp = clf.predict(X_te_s)
            acc = accuracy_score(y_te, tp) * 100.0
            mf1 = f1_score(y_te, tp, average="macro", zero_division=0) * 100.0

            roc_auc = np.nan
            pr_auc = np.nan
            if task == "binary":
                if family == "RBF_SVM":
                    scores = clf.decision_function(X_te_s)
                else:
                    scores = clf.predict_proba(X_te_s)[:, 1]
                roc_auc = float(roc_auc_score(y_te, scores))
                pr_auc = float(average_precision_score(y_te, scores))

            desc, count_val, raw32, raw64, disk_mb, ops = measure_complexity(
                family, clf, imp, scl, X_va_s
            )
            is_rf = (family == "Random_Forest")
            b1_rep = 80 if family != "Random_Forest" else 40
            b128_rep = 12 if family == "RBF_SVM" else 20

            b1_t1 = time_pipeline(imp, scl, clf, X_te, 1, 15, b1_rep, is_rf, 1)
            b128_t1 = time_pipeline(imp, scl, clf, X_te, 128, 3, b128_rep, is_rf, 1)
            b1_t2 = time_pipeline(imp, scl, clf, X_te, 1, 15, b1_rep, is_rf, 2)
            b128_t2 = time_pipeline(imp, scl, clf, X_te, 128, 3, b128_rep, is_rf, 2)

            rows.append({
                "task": task, "model": family, "selected_weighted": weighted,
                "val_macro_f1_pct": vf1 * 100.0,
                "test_acc_pct": acc, "test_macro_f1_pct": mf1,
                "binary_roc_auc": roc_auc, "binary_pr_auc": pr_auc,
                "complexity_desc": desc, "complexity_count": count_val,
                "raw_fp32_mb": raw32, "raw_fp64_mb": raw64, "joblib_disk_mb": disk_mb,
                "ops_or_macs_per_beat": ops,
                "fit_seconds": fit_s, "total_search_seconds": t_search,
                "b1_t1_pre_ms": b1_t1[0], "b1_t1_mod_ms": b1_t1[1],
                "b1_t1_e2e_ms": b1_t1[2], "b1_t1_p95_ms": b1_t1[3], "b1_t1_pre_share_pct": b1_t1[4],
                "b128_t1_pre_ms": b128_t1[0], "b128_t1_mod_ms": b128_t1[1],
                "b128_t1_e2e_ms": b128_t1[2], "b128_t1_p95_ms": b128_t1[3], "b128_t1_pre_share_pct": b128_t1[4],
                "b1_t2_e2e_ms": b1_t2[2], "b128_t2_e2e_ms": b128_t2[2],
            })
            print(
                f"  >>> {task}/{family} (w={weighted}): acc={acc:.2f}% mf1={mf1:.2f}% "
                f"AUC={roc_auc:.4f} PR-AUC={pr_auc:.4f} | {desc} | fp32={raw32:.3f}MB fp64={raw64:.3f}MB "
                f"disk={disk_mb:.3f}MB ops={ops:,.0f} | B1_t1={b1_t1[2]:.4f}ms (pre={b1_t1[0]:.4f}, mod={b1_t1[1]:.4f}, p95={b1_t1[3]:.4f}) "
                f"| B128_t1={b128_t1[2]:.4f}ms | B1_t2={b1_t2[2]:.4f}ms B128_t2={b128_t2[2]:.4f}ms",
                flush=True,
            )

    out = RES / "classical_paper_ds1_complexity_latency.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
