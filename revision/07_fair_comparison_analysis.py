"""Step 7: Strictly Fair Cross-Model Comparison Analysis (Binary & Three-Class).

Computes full metric parity, exact 95% Wilson confidence intervals, alert-load /
operating-point bias diagnostics, cross-task degradation shifts, multi-criteria
composite rankings under three transparent clinical weighting profiles, unified
Pareto frontiers (paired CPU E2E latency + raw FP32 & serialized disk size), and
the 10-axis experimental confound audit matrix — strictly from verified, audited
N=41,889 confusion matrices and controlled paired CPU benchmarks (ZERO fabricated
metrics).

Outputs:
  - revision/results/fair_comparison_binary_41889.csv
  - revision/results/fair_comparison_three_class_41889.csv
  - revision/results/fair_comparison_cross_task_summary.csv
  - revision/results/fair_comparison_composite_rankings.csv
  - revision/results/fair_comparison_confound_audit.csv
  - revision/figures/fig10_fair_unified_comparison.png (300 DPI)
  - revision/figures/fig10_fair_unified_comparison.pdf (vector)
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "revision" / "results"
FIG_DIR = ROOT / "revision" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    "2D-CNN (STFT)",
    "MLP",
    "Random Forest",
    "RBF-SVM",
    "ResNet18-1D",
    "InceptionTime",
    "BiLSTM",
]
MODEL_SHORT = {
    "2D-CNN (STFT)": "2D-CNN\n(STFT)",
    "MLP": "MLP",
    "Random Forest": "Random\nForest",
    "RBF-SVM": "RBF-SVM",
    "ResNet18-1D": "ResNet18\n-1D",
    "InceptionTime": "Inception\nTime",
    "BiLSTM": "BiLSTM",
}
MODEL_COLORS = {
    "2D-CNN (STFT)": "#0B5FA5",
    "MLP": "#D95F02",
    "Random Forest": "#1B9E77",
    "RBF-SVM": "#7570B3",
    "ResNet18-1D": "#C51B7D",
    "InceptionTime": "#B8860B",
    "BiLSTM": "#555555",
}
MODEL_MARKERS = {
    "2D-CNN (STFT)": "o",
    "MLP": "s",
    "Random Forest": "^",
    "RBF-SVM": "D",
    "ResNet18-1D": "P",
    "InceptionTime": "v",
    "BiLSTM": "X",
}


def wilson_ci_pct(k: float, n: float, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval (returned in percentage points)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def fbeta_from_counts(tp: float, fp: float, fn: float, beta: float = 2.0) -> float:
    b2 = beta * beta
    denom = (1.0 + b2) * tp + b2 * fn + fp
    return (1.0 + b2) * tp / denom * 100.0 if denom > 0 else 0.0


def mark_pareto_3d(qual: np.ndarray, size: np.ndarray, lat: np.ndarray) -> list[bool]:
    """Non-dominated front: maximize qual, minimize size, minimize lat."""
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
                qual[j] >= qual[i]
                and size[j] <= size[i]
                and lat[j] <= lat[i]
                and (qual[j] > qual[i] or size[j] < size[i] or lat[j] < lat[i])
            ):
                flags[i] = False
                break
    return flags


def minmax_norm(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    s = series.astype(float)
    lo, hi = s.min(), s.max()
    if np.isnan(lo) or hi <= lo:
        return pd.Series(np.full(len(s), 0.5), index=s.index)
    norm = (s - lo) / (hi - lo)
    return norm if higher_is_better else (1.0 - norm)


def build_latency_lookup(lat_df: pd.DataFrame) -> dict[tuple[str, str, int, int], dict]:
    lut = {}
    for _, r in lat_df.iterrows():
        m = r["model"]
        key_name = "MLP" if m == "MLP (sklearn)" else m
        lut[(r["task"], key_name, int(r["num_threads"]), int(r["batch_size"]))] = r.to_dict()
        if m == "MLP (NumPy FP32)":
            lut[(r["task"], "MLP (NumPy FP32)", int(r["num_threads"]), int(r["batch_size"]))] = r.to_dict()
    return lut


def build_arch_lookup(arch_df: pd.DataFrame) -> dict[tuple[str, str], dict]:
    return {(r["task"], r["model"]): r.to_dict() for _, r in arch_df.iterrows()}


def build_binary_fair_table(bin_df: pd.DataFrame, lat_lut: dict, arch_lut: dict) -> pd.DataFrame:
    rows = []
    for _, r in bin_df.iterrows():
        m = r["model"]
        N_tot = float(r["total_beats"])
        tn, fp, fn, tp = float(r["tn"]), float(r["fp"]), float(r["fn"]), float(r["tp"])
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        fpr = fp / (fp + tn)
        fnr = fn / (tp + fn)
        lr_pos = sens / fpr if fpr > 0 else float("inf")
        lr_neg = fnr / spec if spec > 0 else float("inf")
        dor = lr_pos / lr_neg if (lr_neg > 0 and math.isfinite(lr_pos)) else float("inf")
        gmean = math.sqrt(sens * spec) * 100.0
        youden_j = (sens + spec - 1.0) * 100.0
        sv_f2 = fbeta_from_counts(tp, fp, fn, beta=2.0)
        n_f2 = fbeta_from_counts(tn, fn, fp, beta=2.0)
        macro_f2 = 0.5 * (n_f2 + sv_f2)

        acc_lo, acc_hi = wilson_ci_pct(tp + tn, N_tot)
        sens_lo, sens_hi = wilson_ci_pct(tp, tp + fn)
        spec_lo, spec_hi = wilson_ci_pct(tn, tn + fp)
        ppv_lo, ppv_hi = wilson_ci_pct(tp, tp + fp)
        npv_lo, npv_hi = wilson_ci_pct(tn, tn + fn)

        true_prev_pct = (tp + fn) / N_tot * 100.0
        alert_rate_pct = (tp + fp) / N_tot * 100.0

        l1 = lat_lut.get(("binary", m, 1, 1), {})
        l128 = lat_lut.get(("binary", m, 1, 128), {})
        l1_t2 = lat_lut.get(("binary", m, 2, 1), {})
        l128_t2 = lat_lut.get(("binary", m, 2, 128), {})
        arch = arch_lut.get(("binary", m), {})

        rows.append({
            "model": m,
            "family": "Classical ML" if m in {"RBF-SVM", "Random Forest", "MLP"} else (
                "2D Spectrogram DL" if "2D-CNN" in m else "1D Waveform DL"
            ),
            "test_beats": int(N_tot),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "accuracy_pct": float(r["accuracy_pct"]),
            "acc_ci95_lo": acc_lo, "acc_ci95_hi": acc_hi,
            "balanced_accuracy_pct": float(r["balanced_accuracy_pct"]),
            "g_mean_pct": gmean,
            "youden_j_pct": youden_j,
            "macro_f1_pct": float(r["macro_f1_pct"]),
            "macro_f2_pct": macro_f2,
            "weighted_f1_pct": float(r["weighted_f1_pct"]),
            "mcc": float(r["mcc"]),
            "cohen_kappa": float(r["cohen_kappa"]),
            "N_specificity_pct": spec * 100.0,
            "spec_ci95_lo": spec_lo, "spec_ci95_hi": spec_hi,
            "NPV_pct": npv * 100.0,
            "npv_ci95_lo": npv_lo, "npv_ci95_hi": npv_hi,
            "SV_precision_ppv_pct": ppv * 100.0,
            "ppv_ci95_lo": ppv_lo, "ppv_ci95_hi": ppv_hi,
            "SV_recall_sens_pct": sens * 100.0,
            "sens_ci95_lo": sens_lo, "sens_ci95_hi": sens_hi,
            "SV_f1_pct": float(r["SV_f1_pct"]),
            "SV_f2_pct": sv_f2,
            "fpr_pct": fpr * 100.0,
            "fnr_pct": fnr * 100.0,
            "lr_positive": lr_pos,
            "lr_negative": lr_neg,
            "diagnostic_odds_ratio": dor,
            "true_prevalence_pct": true_prev_pct,
            "pred_alert_rate_pct": alert_rate_pct,
            "alert_to_prevalence_ratio": alert_rate_pct / true_prev_pct,
            "fp_per_1000_beats": fp / N_tot * 1000.0,
            "fn_per_1000_beats": fn / N_tot * 1000.0,
            "fp_per_tp": fp / tp if tp > 0 else float("inf"),
            "trainable_params": arch.get("trainable_params", float("nan")),
            "macs_per_beat": arch.get("macs_per_beat", float("nan")),
            "fp32_weights_mb": arch.get("fp32_param_memory_mb", float("nan")),
            "disk_size_mb": float(r["orig_size_mb"]),
            "disk_to_fp32_ratio": (
                float(r["orig_size_mb"]) / float(arch["fp32_param_memory_mb"])
                if "fp32_param_memory_mb" in arch else float("nan")
            ),
            "paired_b1_t1_pre_ms": l1.get("preprocess_median_ms", float("nan")),
            "paired_b1_t1_mod_ms": l1.get("model_only_median_ms", float("nan")),
            "paired_b1_t1_e2e_ms": l1.get("end_to_end_median_ms", float("nan")),
            "paired_b1_t1_p95_ms": l1.get("end_to_end_p95_ms", float("nan")),
            "paired_b1_t1_pre_share_pct": l1.get("preprocess_share_of_e2e_pct", float("nan")),
            "paired_b128_t1_e2e_ms": l128.get("end_to_end_median_ms", float("nan")),
            "paired_b1_t2_e2e_ms": l1_t2.get("end_to_end_median_ms", float("nan")),
            "paired_b128_t2_e2e_ms": l128_t2.get("end_to_end_median_ms", float("nan")),
            "legacy_model_only_ms": float(r["orig_latency_ms"]),
            "legacy_weight_scheme": (
                "val_select(none vs inverse)" if m in {"RBF-SVM", "Random Forest", "MLP"} else "sqrt"
            ),
            "legacy_epochs_max": (
                "sklearn" if m in {"RBF-SVM", "Random Forest", "MLP"}
                else ("30 (pat=6, RLROP)" if "2D-CNN" in m else ("20 (pat=5, none)" if "ResNet" in m else "15 (pat=4, none)"))
            ),
            "legacy_noise_aug": "0.01 Gaussian" if m in {"ResNet18-1D", "InceptionTime", "BiLSTM"} else "None",
        })

    df = pd.DataFrame(rows)
    # Ranks across all 7 models (1 = best)
    df["rank_macro_f1"] = df["macro_f1_pct"].rank(ascending=False, method="min").astype(int)
    df["rank_bal_acc"] = df["balanced_accuracy_pct"].rank(ascending=False, method="min").astype(int)
    df["rank_g_mean"] = df["g_mean_pct"].rank(ascending=False, method="min").astype(int)
    df["rank_mcc"] = df["mcc"].rank(ascending=False, method="min").astype(int)
    df["rank_sv_rec"] = df["SV_recall_sens_pct"].rank(ascending=False, method="min").astype(int)
    df["rank_sv_f2"] = df["SV_f2_pct"].rank(ascending=False, method="min").astype(int)
    df["rank_disk_size"] = df["disk_size_mb"].rank(ascending=True, method="min").astype(int)

    # Pareto fronts on the 5 models with controlled paired CPU E2E latency
    df["pareto5_mf1_disk_e2e"] = mark_pareto_3d(
        df["macro_f1_pct"].to_numpy(), df["disk_size_mb"].to_numpy(), df["paired_b1_t1_e2e_ms"].to_numpy()
    )
    df["pareto5_bacc_disk_e2e"] = mark_pareto_3d(
        df["balanced_accuracy_pct"].to_numpy(), df["disk_size_mb"].to_numpy(), df["paired_b1_t1_e2e_ms"].to_numpy()
    )
    df["pareto5_gmean_fp32_e2e"] = mark_pareto_3d(
        df["g_mean_pct"].to_numpy(), df["fp32_weights_mb"].to_numpy(), df["paired_b1_t1_e2e_ms"].to_numpy()
    )
    # Also using legacy model-only latency across all 7 models (clearly labeled!)
    df["pareto7_mf1_disk_legacy"] = mark_pareto_3d(
        df["macro_f1_pct"].to_numpy(), df["disk_size_mb"].to_numpy(), df["legacy_model_only_ms"].to_numpy()
    )
    df["pareto7_bacc_disk_legacy"] = mark_pareto_3d(
        df["balanced_accuracy_pct"].to_numpy(), df["disk_size_mb"].to_numpy(), df["legacy_model_only_ms"].to_numpy()
    )
    # Order by MODEL_ORDER
    df["_ord"] = df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    return df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)


def build_three_class_fair_table(
    tc_df: pd.DataFrame, s_err_df: pd.DataFrame, lat_lut: dict, arch_lut: dict
) -> pd.DataFrame:
    s_lut = {r["model"]: r.to_dict() for _, r in s_err_df.iterrows()}
    rows = []
    for _, r in tc_df.iterrows():
        m = r["model"]
        N_tot = float(r["total_beats"])
        nn, ns, nv = float(r["cm_N_N"]), float(r["cm_N_S"]), float(r["cm_N_V"])
        sn, ss, sv = float(r["cm_S_N"]), float(r["cm_S_S"]), float(r["cm_S_V"])
        vn, vs, vv = float(r["cm_V_N"]), float(r["cm_V_S"]), float(r["cm_V_V"])

        n_sup, s_sup, v_sup = nn + ns + nv, sn + ss + sv, vn + vs + vv
        n_pred, s_pred, v_pred = nn + sn + vn, ns + ss + vs, nv + sv + vv
        rn, rs, rv = nn / n_sup, ss / s_sup, vv / v_sup
        gmean3 = (max(0.0, rn) * max(0.0, rs) * max(0.0, rv)) ** (1.0 / 3.0) * 100.0

        n_f2 = fbeta_from_counts(nn, sn + vn, ns + nv, 2.0)
        s_f2 = fbeta_from_counts(ss, ns + vs, sn + sv, 2.0)
        v_f2 = fbeta_from_counts(vv, nv + sv, vn + vs, 2.0)
        macro_f2 = (n_f2 + s_f2 + v_f2) / 3.0

        acc_lo, acc_hi = wilson_ci_pct(nn + ss + vv, N_tot)
        sr_lo, sr_hi = wilson_ci_pct(ss, s_sup)
        sp_lo, sp_hi = wilson_ci_pct(ss, s_pred) if s_pred > 0 else (0.0, 0.0)
        vr_lo, vr_hi = wilson_ci_pct(vv, v_sup)
        vp_lo, vp_hi = wilson_ci_pct(vv, v_pred) if v_pred > 0 else (0.0, 0.0)

        p_true = np.array([n_sup, s_sup, v_sup]) / N_tot
        p_pred = np.array([n_pred, s_pred, v_pred]) / N_tot
        tvd_pct = 0.5 * float(np.abs(p_pred - p_true).sum()) * 100.0

        s_fp = ns + vs
        v_fp = nv + sv
        s_fp_per_tp = s_fp / ss if ss > 0 else float("inf")
        v_fp_per_tp = v_fp / vv if vv > 0 else float("inf")

        l1 = lat_lut.get(("three_class", m, 1, 1), {})
        l128 = lat_lut.get(("three_class", m, 1, 128), {})
        l1_t2 = lat_lut.get(("three_class", m, 2, 1), {})
        l128_t2 = lat_lut.get(("three_class", m, 2, 128), {})
        arch = arch_lut.get(("three_class", m), {})
        se = s_lut.get(m, {})

        rows.append({
            "model": m,
            "family": "Classical ML" if m in {"RBF-SVM", "Random Forest", "MLP"} else (
                "2D Spectrogram DL" if "2D-CNN" in m else "1D Waveform DL"
            ),
            "test_beats": int(N_tot),
            "accuracy_pct": float(r["accuracy_pct"]),
            "acc_ci95_lo": acc_lo, "acc_ci95_hi": acc_hi,
            "balanced_accuracy_pct": float(r["balanced_accuracy_pct"]),
            "g_mean_3cls_pct": gmean3,
            "macro_f1_pct": float(r["macro_f1_pct"]),
            "macro_f2_pct": macro_f2,
            "weighted_f1_pct": float(r["weighted_f1_pct"]),
            "mcc": float(r["mcc"]),
            "cohen_kappa": float(r["cohen_kappa"]),
            "N_precision_pct": float(r["N_precision_pct"]),
            "N_recall_pct": float(r["N_recall_pct"]),
            "N_f1_pct": float(r["N_f1_pct"]),
            "S_tp": int(ss), "S_fp": int(s_fp), "S_fn": int(sn + sv),
            "S_precision_pct": float(r["S_precision_pct"]),
            "S_prec_ci95_lo": sp_lo, "S_prec_ci95_hi": sp_hi,
            "S_recall_pct": float(r["S_recall_pct"]),
            "S_rec_ci95_lo": sr_lo, "S_rec_ci95_hi": sr_hi,
            "S_f1_pct": float(r["S_f1_pct"]),
            "S_f2_pct": s_f2,
            "S_to_N_pct": sn / s_sup * 100.0,
            "S_to_V_pct": sv / s_sup * 100.0,
            "S_fp_per_tp": s_fp_per_tp,
            "V_tp": int(vv), "V_fp": int(v_fp), "V_fn": int(vn + vs),
            "V_precision_pct": float(r["V_precision_pct"]),
            "V_prec_ci95_lo": vp_lo, "V_prec_ci95_hi": vp_hi,
            "V_recall_pct": float(r["V_recall_pct"]),
            "V_rec_ci95_lo": vr_lo, "V_rec_ci95_hi": vr_hi,
            "V_f1_pct": float(r["V_f1_pct"]),
            "V_f2_pct": v_f2,
            "V_to_N_pct": vn / v_sup * 100.0,
            "V_fp_per_tp": v_fp_per_tp,
            "pred_share_N_pct": p_pred[0] * 100.0,
            "pred_share_S_pct": p_pred[1] * 100.0,
            "pred_share_V_pct": p_pred[2] * 100.0,
            "dist_tvd_pct": tvd_pct,
            "trainable_params": arch.get("trainable_params", float("nan")),
            "macs_per_beat": arch.get("macs_per_beat", float("nan")),
            "fp32_weights_mb": arch.get("fp32_param_memory_mb", float("nan")),
            "disk_size_mb": float(r["orig_size_mb"]),
            "disk_to_fp32_ratio": (
                float(r["orig_size_mb"]) / float(arch["fp32_param_memory_mb"])
                if "fp32_param_memory_mb" in arch else float("nan")
            ),
            "paired_b1_t1_pre_ms": l1.get("preprocess_median_ms", float("nan")),
            "paired_b1_t1_mod_ms": l1.get("model_only_median_ms", float("nan")),
            "paired_b1_t1_e2e_ms": l1.get("end_to_end_median_ms", float("nan")),
            "paired_b1_t1_p95_ms": l1.get("end_to_end_p95_ms", float("nan")),
            "paired_b1_t1_pre_share_pct": l1.get("preprocess_share_of_e2e_pct", float("nan")),
            "paired_b128_t1_e2e_ms": l128.get("end_to_end_median_ms", float("nan")),
            "paired_b1_t2_e2e_ms": l1_t2.get("end_to_end_median_ms", float("nan")),
            "paired_b128_t2_e2e_ms": l128_t2.get("end_to_end_median_ms", float("nan")),
            "legacy_model_only_ms": float(r["orig_latency_ms"]),
            "legacy_weight_scheme": (
                "val_select(none vs inverse w_S=38.81)" if m in {"RBF-SVM", "Random Forest", "MLP"}
                else ("sqrt (w_S=6.23)" if "2D-CNN" in m else "inverse (w_S=38.81)")
            ),
            "legacy_epochs_max": (
                "sklearn" if m in {"RBF-SVM", "Random Forest", "MLP"}
                else ("30 (pat=6, RLROP)" if "2D-CNN" in m else ("20 (pat=5, none)" if "ResNet" in m else "15 (pat=4, none)"))
            ),
            "legacy_noise_aug": "0.01 Gaussian" if m in {"ResNet18-1D", "InceptionTime", "BiLSTM"} else "None",
        })

    df = pd.DataFrame(rows)
    df["rank_macro_f1"] = df["macro_f1_pct"].rank(ascending=False, method="min").astype(int)
    df["rank_bal_acc"] = df["balanced_accuracy_pct"].rank(ascending=False, method="min").astype(int)
    df["rank_g_mean"] = df["g_mean_3cls_pct"].rank(ascending=False, method="min").astype(int)
    df["rank_mcc"] = df["mcc"].rank(ascending=False, method="min").astype(int)
    df["rank_s_f1"] = df["S_f1_pct"].rank(ascending=False, method="min").astype(int)
    df["rank_v_f1"] = df["V_f1_pct"].rank(ascending=False, method="min").astype(int)
    df["rank_disk_size"] = df["disk_size_mb"].rank(ascending=True, method="min").astype(int)

    df["pareto5_mf1_disk_e2e"] = mark_pareto_3d(
        df["macro_f1_pct"].to_numpy(), df["disk_size_mb"].to_numpy(), df["paired_b1_t1_e2e_ms"].to_numpy()
    )
    df["pareto5_bacc_disk_e2e"] = mark_pareto_3d(
        df["balanced_accuracy_pct"].to_numpy(), df["disk_size_mb"].to_numpy(), df["paired_b1_t1_e2e_ms"].to_numpy()
    )
    df["pareto5_gmean_fp32_e2e"] = mark_pareto_3d(
        df["g_mean_3cls_pct"].to_numpy(), df["fp32_weights_mb"].to_numpy(), df["paired_b1_t1_e2e_ms"].to_numpy()
    )
    df["pareto7_mf1_disk_legacy"] = mark_pareto_3d(
        df["macro_f1_pct"].to_numpy(), df["disk_size_mb"].to_numpy(), df["legacy_model_only_ms"].to_numpy()
    )
    df["pareto7_bacc_disk_legacy"] = mark_pareto_3d(
        df["balanced_accuracy_pct"].to_numpy(), df["disk_size_mb"].to_numpy(), df["legacy_model_only_ms"].to_numpy()
    )
    df["_ord"] = df["model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    return df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)


def build_composite_rankings(bdf: pd.DataFrame, tdf: pd.DataFrame) -> pd.DataFrame:
    """Three transparent clinical & edge weighting profiles (min-max normalized [0, 100])."""
    rows = []

    # ---- Binary (all 7 models, performance + disk size; separate 5-model w/ paired E2E) ----
    b_mf1 = minmax_norm(bdf["macro_f1_pct"], True)
    b_ba = minmax_norm(bdf["balanced_accuracy_pct"], True)
    b_gm = minmax_norm(bdf["g_mean_pct"], True)
    b_mcc = minmax_norm(bdf["mcc"], True)
    b_sens = minmax_norm(bdf["SV_recall_sens_pct"], True)
    b_npv = minmax_norm(bdf["NPV_pct"], True)
    b_ppv = minmax_norm(bdf["SV_precision_ppv_pct"], True)
    b_spec = minmax_norm(bdf["N_specificity_pct"], True)
    b_sz = minmax_norm(np.log10(bdf["disk_size_mb"]), False)

    # Profile A: Balanced Discrimination (equal clinical precision/recall balance)
    b_profA = (0.35 * b_mf1 + 0.35 * b_ba + 0.30 * b_mcc) * 100.0
    # Profile B: High-Sensitivity Screening (minimize missed abnormal beats)
    b_profB = (0.40 * b_sens + 0.25 * b_ba + 0.20 * b_gm + 0.15 * b_npv) * 100.0
    # Profile C: Low-Alarm Compact Edge (precision + specificity + footprint, perf+size across all 7)
    b_profC = (0.30 * b_mf1 + 0.25 * b_ppv + 0.20 * b_spec + 0.25 * b_sz) * 100.0

    # ---- 3-Class (all 7 models) ----
    t_mf1 = minmax_norm(tdf["macro_f1_pct"], True)
    t_ba = minmax_norm(tdf["balanced_accuracy_pct"], True)
    t_gm = minmax_norm(tdf["g_mean_3cls_pct"], True)
    t_mcc = minmax_norm(tdf["mcc"], True)
    t_sr = minmax_norm(tdf["S_recall_pct"], True)
    t_vr = minmax_norm(tdf["V_recall_pct"], True)
    t_mf2 = minmax_norm(tdf["macro_f2_pct"], True)
    t_nrec = minmax_norm(tdf["N_recall_pct"], True)
    t_vp = minmax_norm(tdf["V_precision_pct"], True)
    t_sz = minmax_norm(np.log10(tdf["disk_size_mb"]), False)

    t_profA = (0.35 * t_mf1 + 0.35 * t_ba + 0.30 * t_mcc) * 100.0
    t_profB = (0.30 * t_ba + 0.25 * t_sr + 0.25 * t_vr + 0.20 * t_mf2) * 100.0
    t_profC = (0.30 * t_mf1 + 0.25 * t_vp + 0.20 * t_nrec + 0.25 * t_sz) * 100.0

    # Paired-E2E latency bonus strictly for the 5 benchmarked models
    b_has_lat = bdf["paired_b1_t1_e2e_ms"].notna()
    t_has_lat = tdf["paired_b1_t1_e2e_ms"].notna()
    b_lat_s = pd.Series(np.nan, index=bdf.index)
    t_lat_s = pd.Series(np.nan, index=tdf.index)
    b_lat_s.loc[b_has_lat] = minmax_norm(np.log10(bdf.loc[b_has_lat, "paired_b1_t1_e2e_ms"]), False)
    t_lat_s.loc[t_has_lat] = minmax_norm(np.log10(tdf.loc[t_has_lat, "paired_b1_t1_e2e_ms"]), False)

    for i, m in enumerate(bdf["model"]):
        b_e2e_c = (0.25 * b_mf1[i] + 0.20 * b_ppv[i] + 0.15 * b_spec[i] + 0.20 * b_sz[i] + 0.20 * b_lat_s[i]) * 100.0 if b_has_lat[i] else float("nan")
        t_e2e_c = (0.25 * t_mf1[i] + 0.20 * t_vp[i] + 0.15 * t_nrec[i] + 0.20 * t_sz[i] + 0.20 * t_lat_s[i]) * 100.0 if t_has_lat[i] else float("nan")
        rows.append({
            "model": m,
            "bin_profileA_balanced": float(b_profA[i]),
            "bin_profileB_screening": float(b_profB[i]),
            "bin_profileC_low_alarm_compact": float(b_profC[i]),
            "bin_profileC_with_paired_e2e_5mod": float(b_e2e_c),
            "tc_profileA_balanced": float(t_profA[i]),
            "tc_profileB_screening": float(t_profB[i]),
            "tc_profileC_low_alarm_compact": float(t_profC[i]),
            "tc_profileC_with_paired_e2e_5mod": float(t_e2e_c),
            "cross_task_profileA_avg": float(0.5 * (b_profA[i] + t_profA[i])),
            "cross_task_profileB_avg": float(0.5 * (b_profB[i] + t_profB[i])),
            "cross_task_profileC_avg": float(0.5 * (b_profC[i] + t_profC[i])),
        })

    out = pd.DataFrame(rows)
    for col in [
        "bin_profileA_balanced", "bin_profileB_screening", "bin_profileC_low_alarm_compact",
        "tc_profileA_balanced", "tc_profileB_screening", "tc_profileC_low_alarm_compact",
        "cross_task_profileA_avg", "cross_task_profileB_avg", "cross_task_profileC_avg",
    ]:
        out[f"rank_{col}"] = out[col].rank(ascending=False, method="min").astype(int)
    return out


def build_cross_task_summary(bdf: pd.DataFrame, tdf: pd.DataFrame) -> pd.DataFrame:
    merged = bdf[[
        "model", "family", "accuracy_pct", "balanced_accuracy_pct", "g_mean_pct",
        "macro_f1_pct", "mcc", "SV_recall_sens_pct", "SV_precision_ppv_pct",
        "disk_size_mb", "fp32_weights_mb", "paired_b1_t1_e2e_ms",
        "rank_macro_f1", "rank_bal_acc",
    ]].merge(
        tdf[[
            "model", "accuracy_pct", "balanced_accuracy_pct", "g_mean_3cls_pct",
            "macro_f1_pct", "mcc", "S_recall_pct", "S_f1_pct", "V_recall_pct", "V_f1_pct",
            "disk_size_mb", "paired_b1_t1_e2e_ms",
            "rank_macro_f1", "rank_bal_acc",
        ]],
        on="model",
        suffixes=("_bin", "_tc"),
    )
    merged["delta_acc_pp"] = merged["accuracy_pct_tc"] - merged["accuracy_pct_bin"]
    merged["delta_bacc_pp"] = merged["balanced_accuracy_pct_tc"] - merged["balanced_accuracy_pct_bin"]
    merged["delta_mf1_pp"] = merged["macro_f1_pct_tc"] - merged["macro_f1_pct_bin"]
    merged["delta_mcc"] = merged["mcc_tc"] - merged["mcc_bin"]
    merged["rank_shift_mf1"] = merged["rank_macro_f1_bin"] - merged["rank_macro_f1_tc"]
    merged["rank_shift_bacc"] = merged["rank_bal_acc_bin"] - merged["rank_bal_acc_tc"]
    merged["avg_rank_mf1"] = 0.5 * (merged["rank_macro_f1_bin"] + merged["rank_macro_f1_tc"])
    merged["avg_rank_bacc"] = 0.5 * (merged["rank_bal_acc_bin"] + merged["rank_bal_acc_tc"])
    return merged


def build_confound_audit() -> pd.DataFrame:
    items = [
        ("A1", "Critical", "Class-weighting search budget",
         "Classical ML tried 2 configs (unweighted vs weighted) on val; DL fixed to 1 config.",
         "Classical ML (RBF-SVM, RF, MLP)",
         "Equal candidate set for ALL models: fixed {none, sqrt, inverse} OR 3-way val_select for every model.",
         "Resolved in 03_ --protocol strict_fair"),
        ("A2", "Critical", "3-class weighting severity",
         "2D-CNN used dampened sqrt weights (w_S=6.23); 1D DL & classical used full inverse weights (w_S=38.81).",
         "2D-CNN (higher prec/Macro-F1); 1D DL (higher V recall, lower prec)",
         "Identical formula across ALL 8 models (sample_weight for classical, CrossEntropyLoss(weight) for DL); default sqrt.",
         "Resolved in 03_ --protocol strict_fair"),
        ("A3", "Critical", "Unmatched decision thresholds / alert rates",
         "Binary default alert rate spans 7.31% (2D-CNN, 3,063 alerts) to 29.56% (InceptionTime, 12,381) vs 11.98% true prevalence (4.04x gap).",
         "2D-CNN on Macro-F1/Acc; MLP & InceptionTime on BalAcc/Recall",
         "Evaluates identical val-only rules on ALL models: default, val_max_macro_f1, val_max_bal_acc, val_spec95, val_sens80.",
         "Resolved in 03_ & flagged in Fig. 10(a)"),
        ("A4", "High", "Unequal DL training budgets & LR scheduler",
         "2D-CNN: 30 epochs, patience 6, ReduceLROnPlateau; ResNet18-1D: 20/5/none; InceptionTime & BiLSTM: 15/4/none; grad clip BiLSTM only.",
         "2D-CNN (STFT)",
         "Unified recipe for ALL PyTorch models (incl. MLP_PyTorch): AdamW(1e-3, 1e-4), B=128, 30 ep, pat=6, RLROP(0.5, pat=2), clip=1.0.",
         "Resolved in 03_ --protocol strict_fair"),
        ("A5", "High", "Private online Gaussian noise augmentation",
         "sigma=0.01 raw noise applied only to 1D waveform DL models; omitted from 2D-CNN & classical ML.",
         "1D Waveform DL (regularization)",
         "Unified --noise-std (default 0.0) applied identically to raw (2,324) train waveforms BEFORE flattening / 1D / STFT.",
         "Resolved in 03_ --protocol strict_fair"),
        ("A6", "High", "DS1 validation record imbalance",
         "4 val records (201,203,209,223) hold 586/900 (65.11%) of DS1 S beats; only 314 S beats remain for training (107.2:1 N:S).",
         "All models penalized severely on S-class generalization",
         "Retains exact paper_ds1 for comparability + adds --split-mode stratified_ds1 balancing DS1 while keeping DS2 untouched.",
         "Resolved in 03_ --split-mode"),
        ("A7", "High", "Framework wrapper & checkpoint overhead on MLP",
         "sklearn MLP includes SimpleImputer+StandardScaler dispatch (33-38x slower at B=1 than NumPy FP32) and Adam m,v buffers (4.07x disk size).",
         "Penalizes MLP vs PyTorch CNNs in disk & B=1 timing",
         "Reports BOTH raw FP32 weights-only MB & disk MB, NumPy FP32 MLP timing, AND weight-equivalent PyTorch MLP1D (models/mlp.py).",
         "Resolved in models/mlp.py, 02_, 03_, Fig. 10(d)"),
        ("A8", "Moderate", "Input feature normalization granularity",
         "Classical ML used 648-feature StandardScaler (1,296 stats + imputer); DL used dataset-wide per-lead z-norm (4 stats).",
         "Depends on R-peak temporal alignment",
         "--norm-mode lead_z (default in strict_fair) shares identical 2-lead z-norm across classical & DL; per_model_default optional.",
         "Resolved in 03_ --norm-mode"),
        ("A9", "Moderate", "CPU thread parity & timing warm-up/repeats",
         "Legacy RandomForest used n_jobs=-1 vs single-threaded PyTorch; old 03_ ran 20/100 classical vs 30/150 DL repeats; legacy Table omitted binary E2E.",
         "RandomForest & batch throughput comparisons",
         "Enforces identical --threads across OMP/MKL/OPENBLAS, torch, and RF(n_jobs); identical warm-up/repeats; adds Binary + 3-Class E2E tables.",
         "Resolved in 03_ & manuscript Table VII"),
        ("A10", "Moderate", "Single-seed evaluation & legacy CSV bugs",
         "Audited N=41,889 CMs reflect seed 42 only; legacy master_test_results.csv mixed N=49,294 cohorts and had a 1,000x binary classical latency unit bug.",
         "Undermines variance estimates if read from raw CSV",
         "All verified tables recomputed from exact N=41,889 CMs with 95% Wilson CIs; 03_ adds 5-seed mean±SD, Holm-corrected McNemar & DS2 Wilcoxon.",
         "Audited in 01_, CI in 07_, multi-seed in 03_"),
    ]
    return pd.DataFrame(items, columns=[
        "axis_id", "severity", "confound_axis", "legacy_asymmetry",
        "affected_models", "strict_fair_control", "status",
    ])


def generate_fig10(bdf: pd.DataFrame, tdf: pd.DataFrame, comp_df: pd.DataFrame, lat_df: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.0), dpi=300)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.918, bottom=0.078, wspace=0.29, hspace=0.33)
    fig.suptitle(
        "Unified Fair Cross-Model Comparison on Held-Out MIT-BIH DS2 (N = 41,889 Beats, MLII + V1)",
        fontsize=11.6, fontweight="bold", y=0.970,
    )

    # ---- Panel (a): Binary Operating-Point Space (Spec vs Sens + iso-BalAcc contours) ----
    ax = axes[0, 0]
    xx, yy = np.meshgrid(np.linspace(72, 100.5, 200), np.linspace(38, 88, 200))
    ba_grid = 0.5 * (xx + yy)
    cs = ax.contour(xx, yy, ba_grid, levels=[60, 65, 70, 75, 80, 85], colors="#CBD5E1", linewidths=0.85, linestyles="--")
    ax.clabel(cs, fmt="BalAcc %d%%", fontsize=6.1, inline=True, colors="#64748B",
              manual=[(79.0, 41.0), (79.0, 51.0), (77.0, 63.0), (88.0, 62.0), (86.0, 74.0), (96.0, 74.0)])

    # Bubble area proportional to alert load %
    label_pos_a = {
        "2D-CNN (STFT)": (92.0, 58.2),
        "RBF-SVM": (85.2, 40.2),
        "Random Forest": (79.8, 63.2),
        "MLP": (82.0, 82.8),
        "InceptionTime": (73.8, 73.2),
        "ResNet18-1D": (83.2, 51.8),
        "BiLSTM": (73.8, 42.2),
    }
    for _, r in bdf.iterrows():
        m = r["model"]
        sp, se = r["N_specificity_pct"], r["SV_recall_sens_pct"]
        alert = r["pred_alert_rate_pct"]
        ax.scatter(
            sp, se, s=alert * 11.2, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
            edgecolor="white", linewidth=0.9, zorder=5, alpha=0.92,
        )
        tx, ty = label_pos_a[m]
        short = m.replace(" (STFT)", "").replace("Random Forest", "RF")
        ax.annotate(
            f"{short}\n(alert {alert:.1f}%, PPV {r['SV_precision_ppv_pct']:.0f}%)",
            xy=(sp, se), xytext=(tx, ty),
            fontsize=6.25, color="#1E293B", fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=1, shrinkB=4),
            zorder=6,
        )
    ax.set_xlim(73, 100.8)
    ax.set_ylim(38, 88.5)
    ax.set_xlabel("Normal Specificity (%)  [True Negative Rate]")
    ax.set_ylabel("Abnormal (S+V) Sensitivity (%)  [Recall]")
    ax.set_title("(a) Binary Operating-Point Mismatch (True Prevalence = 11.98%)")
    ax.text(
        99.9, 86.2,
        "Bubble area ∝ predicted alert rate\n(7.3%–29.6%; 4.04× gap).\nUnmatched thresholds drive\nMacro-F1 vs. BalAcc disagreement.",
        fontsize=6.15, color="#334155", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75),
    )

    # ---- Panel (b): Cross-Task Shift (Binary -> 3-Class Slopegraph: Macro-F1 & BalAcc) ----
    ax = axes[0, 1]
    x_pos = np.array([0.0, 1.0, 1.88, 2.88])
    ax.axvspan(-0.18, 1.18, color="#EFF6FF", alpha=0.55, zorder=0)
    ax.axvspan(1.70, 3.06, color="#FEF3C7", alpha=0.45, zorder=0)

    b_lut = bdf.set_index("model")
    t_lut = tdf.set_index("model")
    for m in MODEL_ORDER:
        c = MODEL_COLORS[m]
        mk = MODEL_MARKERS[m]
        bf1, tf1 = b_lut.loc[m, "macro_f1_pct"], t_lut.loc[m, "macro_f1_pct"]
        bba, tba = b_lut.loc[m, "balanced_accuracy_pct"], t_lut.loc[m, "balanced_accuracy_pct"]
        ax.plot([0, 1], [bf1, tf1], color=c, lw=1.7, marker=mk, ms=5.4, zorder=4)
        ax.plot([1.88, 2.88], [bba, tba], color=c, lw=1.7, marker=mk, ms=5.4, linestyle="-", zorder=4)

    # Explicitly spaced y-targets (no overlaps!)
    y_mf1_targets = {
        "2D-CNN (STFT)": 56.5,
        "RBF-SVM": 52.0,
        "Random Forest": 49.4,
        "ResNet18-1D": 46.9,
        "BiLSTM": 44.4,
        "MLP": 41.9,
        "InceptionTime": 38.8,
    }
    for m, ty in y_mf1_targets.items():
        v = t_lut.loc[m, "macro_f1_pct"]
        tag = m.replace(" (STFT)", "").replace("Random Forest", "RF").replace("InceptionTime", "IncTime").replace("ResNet18-1D", "ResNet")
        ax.plot([1.01, 1.06], [v, ty], color="#CBD5E1", lw=0.6, zorder=2)
        ax.text(1.07, ty, f"{tag} {v:.1f}", fontsize=5.85, va="center", color=MODEL_COLORS[m], fontweight="bold")

    y_ba_targets = {
        "ResNet18-1D": 61.0,
        "2D-CNN (STFT)": 58.3,
        "Random Forest": 55.8,
        "RBF-SVM": 53.3,
        "BiLSTM": 50.9,
        "InceptionTime": 48.6,
        "MLP": 46.1,
    }
    for m, ty in y_ba_targets.items():
        v = t_lut.loc[m, "balanced_accuracy_pct"]
        tag = m.replace(" (STFT)", "").replace("Random Forest", "RF").replace("InceptionTime", "IncTime").replace("ResNet18-1D", "ResNet")
        ax.plot([2.89, 2.94], [v, ty], color="#CBD5E1", lw=0.6, zorder=2)
        ax.text(2.95, ty, f"{tag} {v:.1f}", fontsize=5.85, va="center", color=MODEL_COLORS[m], fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Binary\nMacro-F1", "3-Class\nMacro-F1", "Binary\nBal. Acc", "3-Class\nBal. Acc"])
    ax.set_xlim(-0.18, 3.65)
    ax.set_ylim(34.5, 85.0)
    ax.set_ylabel("Score (%) on Held-Out DS2")
    ax.set_title("(b) Cross-Task Performance & Rank Reversals (Binary → 3-Class)")
    ax.grid(axis="y", color="#E2E8F0", lw=0.7)
    ax.annotate("MLP: #1 → #7\n(−32.1 pp)", xy=(2.86, 48.1), xytext=(1.95, 38.0),
                fontsize=6.15, color="#B45309", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#D95F02", lw=0.85))
    ax.annotate("ResNet: #6 → #1\n(only −6.5 pp)", xy=(2.87, 60.2), xytext=(2.48, 72.0),
                fontsize=6.15, color="#9D174D", fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color="#C51B7D", lw=0.85))

    # ---- Panel (c): Multi-Profile Normalized Composite Score Heatmap (Binary & 3-Class) ----
    ax = axes[1, 0]
    cols = [
        "bin_profileA_balanced", "bin_profileB_screening", "bin_profileC_low_alarm_compact",
        "tc_profileA_balanced", "tc_profileB_screening", "tc_profileC_low_alarm_compact",
    ]
    col_labels = [
        "Bin: A\nBalanced", "Bin: B\nScreening", "Bin: C\nLow-Alarm\n& Compact",
        "3C: A\nBalanced", "3C: B\nScreening", "3C: C\nLow-Alarm\n& Compact",
    ]
    ordered = comp_df.set_index("model").loc[MODEL_ORDER]
    mat = ordered[cols].to_numpy()
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    for r_i in range(mat.shape[0]):
        for c_j in range(mat.shape[1]):
            val = mat[r_i, c_j]
            rank = int(ordered[f"rank_{cols[c_j]}"].iloc[r_i])
            txt_color = "white" if val >= 62 else "#0F172A"
            star = " ★" if rank == 1 else ""
            ax.text(c_j, r_i, f"{val:.1f}\n(#{rank}){star}", ha="center", va="center",
                    fontsize=6.35, color=txt_color, fontweight="bold" if rank == 1 else "normal")
    ax.axvline(2.5, color="white", lw=2.5)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=7.0)
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels([m.replace(" (STFT)", " (STFT)") for m in MODEL_ORDER], fontsize=7.5)
    ax.set_title("(c) Objective-Dependent Composite Scores (0–100, ★ = #1 Rank)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.025)
    cbar.set_label("Min–Max Composite Score", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.6)

    # ---- Panel (d): Fair Paired CPU E2E Latency (B=1, 1 thr) vs. Footprint (FP32 vs Disk) ----
    ax = axes[1, 1]
    l_sub = lat_df[(lat_df["num_threads"] == 1) & (lat_df["batch_size"] == 1)].copy()
    models_plot = [
        ("MLP (NumPy FP32)", "MLP (NumPy FP32)\n[no wrapper]", "#16A34A", 0.349, 0.349),
        ("MLP (sklearn)", "MLP (sklearn)\n[+Adam m,v]", "#D95F02", 1.421, 1.424),
        ("2D-CNN (STFT)", "2D-CNN (STFT)\n[incl. STFT pre]", "#0B5FA5", 0.241, 0.242),
        ("ResNet18-1D", "ResNet18-1D", "#C51B7D", 3.734, 3.735),
        ("InceptionTime", "InceptionTime", "#B8860B", 0.494, 0.494),
        ("BiLSTM", "BiLSTM", "#555555", 0.519, 0.519),
    ]
    y_idx = np.arange(len(models_plot))
    bar_h = 0.34
    for i, (mkey, label, col, b_mb, t_mb) in enumerate(models_plot):
        rb = l_sub[(l_sub["task"] == "binary") & (l_sub["model"] == mkey)].iloc[0]
        rt = l_sub[(l_sub["task"] == "three_class") & (l_sub["model"] == mkey)].iloc[0]
        # Binary stacked bar (pre + model)
        b_pre, b_mod = rb["preprocess_median_ms"], rb["model_only_median_ms"]
        t_pre, t_mod = rt["preprocess_median_ms"], rt["model_only_median_ms"]
        ax.barh(i + bar_h / 2, b_pre, height=bar_h, color="#94A3B8", edgecolor="white", lw=0.4,
                label="Preproc (STFT / scaler)" if i == 0 else "")
        ax.barh(i + bar_h / 2, b_mod, left=b_pre, height=bar_h, color=col, alpha=0.68, edgecolor="white", lw=0.4)
        ax.text(b_pre + b_mod + 0.05, i + bar_h / 2, f"Bin: {rb['end_to_end_median_ms']:.3f} ms",
                va="center", fontsize=6.2, color="#334155")
        # 3-Class stacked bar
        ax.barh(i - bar_h / 2, t_pre, height=bar_h, color="#475569", edgecolor="white", lw=0.4)
        ax.barh(i - bar_h / 2, t_mod, left=t_pre, height=bar_h, color=col, alpha=0.98, edgecolor="white", lw=0.4)
        ax.text(t_pre + t_mod + 0.05, i - bar_h / 2, f"3C: {rt['end_to_end_median_ms']:.3f} ms  ({t_mb:.2f} MB)",
                va="center", fontsize=6.15, color="#0F172A", fontweight="bold")

    ax.set_yticks(y_idx)
    ax.set_yticklabels([x[1] for x in models_plot], fontsize=7.1)
    ax.set_xlim(0, 5.25)
    ax.set_xlabel("Paired End-to-End CPU Latency per Beat (ms)  [B = 1, 1 Thread]")
    ax.set_title("(d) Binary & 3-Class Paired E2E Latency (Wrapper Effect Exposed)")
    ax.grid(axis="x", color="#E2E8F0", lw=0.7)
    ax.invert_yaxis()
    ax.text(
        2.62, 0.45,
        "MLP wrapper overhead:\n32.9× (Bin) / 38.0× (3C)\n& 4.07× disk bloat (Adam m,v)",
        fontsize=6.2, color="#14532D",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.8),
    )
    ax.text(
        2.62, 1.92,
        "Note: SVM & RF lack raw\ntrained .joblib checkpoints;\nre-run 03_ for E2E timing.",
        fontsize=6.0, color="#475569",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.4)

    for ext in ("png", "pdf"):
        out_p = FIG_DIR / f"fig10_fair_unified_comparison.{ext}"
        fig.savefig(out_p, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'fig10_fair_unified_comparison.png'} and .pdf")


def main() -> None:
    bin_df = pd.read_csv(RES_DIR / "binary_full_metrics_41889.csv")
    tc_df = pd.read_csv(RES_DIR / "three_class_full_metrics_41889.csv")
    s_err_df = pd.read_csv(RES_DIR / "s_class_error_breakdown_41889.csv")
    lat_df = pd.read_csv(RES_DIR / "controlled_cpu_latency.csv")
    arch_df = pd.read_csv(RES_DIR / "architecture_complexity.csv")

    lat_lut = build_latency_lookup(lat_df)
    arch_lut = build_arch_lookup(arch_df)

    fair_bin = build_binary_fair_table(bin_df, lat_lut, arch_lut)
    fair_tc = build_three_class_fair_table(tc_df, s_err_df, lat_lut, arch_lut)
    comp_df = build_composite_rankings(fair_bin, fair_tc)
    xtask_df = build_cross_task_summary(fair_bin, fair_tc)
    conf_df = build_confound_audit()

    fair_bin.to_csv(RES_DIR / "fair_comparison_binary_41889.csv", index=False)
    fair_tc.to_csv(RES_DIR / "fair_comparison_three_class_41889.csv", index=False)
    comp_df.to_csv(RES_DIR / "fair_comparison_composite_rankings.csv", index=False)
    xtask_df.to_csv(RES_DIR / "fair_comparison_cross_task_summary.csv", index=False)
    conf_df.to_csv(RES_DIR / "fair_comparison_confound_audit.csv", index=False)

    generate_fig10(fair_bin, fair_tc, comp_df, lat_df)

    # Concise stdout summary for verification
    print("\n=== BINARY FAIR COMPARISON (N=41,889) ===")
    print(fair_bin[[
        "model", "accuracy_pct", "balanced_accuracy_pct", "g_mean_pct", "macro_f1_pct",
        "SV_precision_ppv_pct", "SV_recall_sens_pct", "SV_f2_pct", "pred_alert_rate_pct",
        "mcc", "paired_b1_t1_e2e_ms", "pareto5_mf1_disk_e2e", "pareto5_bacc_disk_e2e",
    ]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n=== THREE-CLASS FAIR COMPARISON (N=41,889) ===")
    print(fair_tc[[
        "model", "accuracy_pct", "balanced_accuracy_pct", "g_mean_3cls_pct", "macro_f1_pct",
        "macro_f2_pct", "S_recall_pct", "S_f1_pct", "V_recall_pct", "V_f1_pct",
        "dist_tvd_pct", "mcc", "paired_b1_t1_e2e_ms", "pareto5_mf1_disk_e2e", "pareto5_bacc_disk_e2e",
    ]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n=== MULTI-PROFILE COMPOSITE RANKINGS (0–100) ===")
    print(comp_df[[
        "model", "bin_profileA_balanced", "bin_profileB_screening", "bin_profileC_low_alarm_compact",
        "tc_profileA_balanced", "tc_profileB_screening", "tc_profileC_low_alarm_compact",
        "cross_task_profileA_avg", "cross_task_profileB_avg", "cross_task_profileC_avg",
    ]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    print("\n=== CROSS-TASK RANK SHIFTS (Binary -> 3-Class) ===")
    print(xtask_df[[
        "model", "rank_macro_f1_bin", "rank_macro_f1_tc", "delta_mf1_pp",
        "rank_bal_acc_bin", "rank_bal_acc_tc", "delta_bacc_pp",
    ]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
