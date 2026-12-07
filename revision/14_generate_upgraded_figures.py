#!/usr/bin/env python3
"""
Step 14: Generate 5 clean, 300-DPI, strictly double-blind IEEE figures for the
refactored thesis-driven conference paper (`conference_paper_revised.pdf`).

  - fig14_loo_ablation.png            : 3-model Leave-One-Out component ablation
  - fig15_per_record_ds2_dominance.png: DS2 rec-232 dominance + bootstrap CIs
  - fig16_rpeak_robustness.png        : R-peak jitter (±0..±20 smp) + Pan-Tompkins
  - fig17_enhanced_pareto.png         : Pareto frontiers on ENHANCED E2/E3/E1 models
  - fig18_exact_delay_distribution.png: Exact max(600, RR_next)-600 ms empirical delay
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "revision" / "results"
FIG = ROOT / "revision" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# IEEE publication typography (STIXGeneral serif, colorblind-safe Okabe-Ito-inspired palette)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.6,
    "legend.fontsize": 6.9,
})

C_BLUE = "#1D4ED8"
C_TEAL = "#0F766E"
C_ORANGE = "#C2410C"
C_PURPLE = "#6D28D9"
C_GRAY = "#4B5563"
C_RED = "#B91C1C"
C_GOLD = "#B45309"


def make_fig14_loo():
    df = pd.read_csv(RES / "real_ds2_loo_ablation.csv")
    order = [
        ("minus_stratified_split", "− Stratified DS1 split (721→314 S)"),
        ("minus_rr_and_template", "− All RR & template (morph. only)"),
        ("minus_template_only", "− Huber template (11 pure RR)"),
        ("minus_rr_only", "− RR intervals (5 template only)"),
        ("minus_ecg_clean", "− ECG filter (raw unfiltered mV)"),
        ("minus_beat_z", "− Per-beat z-norm (global z)"),
        ("minus_minority_aug", "− 3× minority augmentation"),
        ("minus_imbalance_loss", "− Imbalance loss (unweighted CE)"),
        ("plus_post_rr_E3", "+ Post-RR (+4 feats, E3 full-RR)"),
    ]
    models = [("MLP", "MLP (sklearn, early concat)", C_BLUE),
              ("MLP_PyTorch", "MLP-PyTorch (late RRFusion)", C_ORANGE),
              ("2D_CNN_STFT", "2D-CNN STFT (late RRFusion)", C_TEAL)]

    base = df[df["config"] == "full_E2_causal"].set_index("model")
    y_pos = np.arange(len(order))
    h = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.55, 3.05), sharey=True)
    for mi, (mk, lbl, col) in enumerate(models):
        sub = df[df["model"] == mk].set_index("config")
        dmf1 = [float(sub.loc[c, "macro_f1_pct"] - base.loc[mk, "macro_f1_pct"]) for c, _ in order]
        srec = [float(sub.loc[c, "S_recall_pct"]) for c, _ in order]
        offs = (mi - 1) * h
        ax1.barh(y_pos + offs, dmf1, height=h, color=col, alpha=0.88, label=lbl, edgecolor="white", linewidth=0.3)
        ax2.barh(y_pos + offs, srec, height=h, color=col, alpha=0.88, edgecolor="white", linewidth=0.3)

    ax1.axvline(0, color="#111111", linewidth=0.8)
    ax1.axhline(7.5, color="#6B7280", linestyle="--", linewidth=0.6)
    ax2.axhline(7.5, color="#6B7280", linestyle="--", linewidth=0.6)
    for mk, _, col in models:
        ax2.axvline(float(base.loc[mk, "S_recall_pct"]), color=col, linestyle=":", linewidth=0.8, alpha=0.75)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in order], fontsize=7.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("Δ Three-Class Macro-F1 vs. Full E2 Causal (pp)")
    ax1.set_title("(a) Leave-One-Out Macro-F1 Change", fontweight="bold")
    ax1.set_xlim(-22, 11)

    ax2.set_xlabel("DS2 S-Class Recall (%) [dotted = Full E2]")
    ax2.set_title("(b) Resulting S-Class Recall on DS2", fontweight="bold")
    ax2.set_xlim(0, 95)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True,
               facecolor="white", edgecolor="#D1D5DB", bbox_to_anchor=(0.55, 1.005))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig14_loo_ablation.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig15_per_record():
    pr = pd.read_csv(RES / "real_ds2_per_record_breakdown.csv")
    bt = pd.read_csv(RES / "real_ds2_bootstrap_ci_summary.csv")

    # (a) True S-beat counts per DS2 record (from any model)
    m0 = pr[pr["model"] == "E2_MLP (def)"].sort_values("S_sup", ascending=False)
    recs = m0["record"].astype(str).tolist()
    scnts = m0["S_sup"].astype(int).tolist()

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.55, 2.55), gridspec_kw={"width_ratios": [1.15, 1.2, 1.15]})
    bar_cols = [C_RED if r == "232" else (C_ORANGE if r == "222" else C_BLUE) for r in recs]
    ax1.bar(np.arange(len(recs)), scnts, color=bar_cols, edgecolor="white", linewidth=0.3)
    ax1.set_xticks(np.arange(len(recs)))
    ax1.set_xticklabels(recs, rotation=60, fontsize=6.1)
    ax1.set_ylabel("True S Beats (n)")
    ax1.set_title("(a) DS2 S-Beat Skew (18 Records)", fontweight="bold")
    ax1.text(0.4, 1290, "Rec 232:\n1,382 (76.7%)", fontsize=6.2, color=C_RED, fontweight="bold")
    ax1.text(1.7, 300, "Rec 222:\n209 (11.6%)", fontsize=5.8, color=C_ORANGE)
    ax1.set_ylim(0, 1540)

    # (b) Pooled all-18 vs Rec 232 vs excl-232 (17 recs) vs Macro-13 S recall
    pick = [
        ("E2_MLP (def)", "MLP"),
        ("E2_RBF_SVM (def)", "SVM"),
        ("E2_DS1SelEns (RBF_SVM+Random_Forest)", "SVM+RF"),
        ("E2_Random_Forest (def)", "RF"),
        ("E2_2D_CNN_STFT (def)", "2D-CNN"),
        ("E2_MLP_PyTorch (def)", "MLP-PT"),
    ]
    bidx = bt.set_index("model")
    xp = np.arange(len(pick))
    w = 0.26
    ax2.bar(xp - w, [bidx.loc[k, "s_rec_pct"] for k, _ in pick], width=w, color=C_BLUE, label="All 18 pooled (1,801 S)")
    ax2.bar(xp,     [bidx.loc[k, "rec232_s_rec_pct"] for k, _ in pick], width=w, color=C_RED, label="Rec 232 only (1,382 S)")
    ax2.bar(xp + w, [bidx.loc[k, "no232_s_rec_pct"] for k, _ in pick], width=w, color=C_TEAL, label="Excl. 232 (419 S, 17 rec.)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([l for _, l in pick], fontsize=6.0, rotation=18, ha="right")
    ax2.set_ylabel("S-Class Recall (%)")
    ax2.set_title("(b) Record 232 vs. Other 17 Records", fontweight="bold")
    ax2.set_ylim(0, 102)
    ax2.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="white")

    # (c) 18-record cluster-bootstrap 95% CIs for 3-class Macro-F1
    pick_c = pick + [("Legacy_2D_CNN_STFT (morph)", "Morph.\n2D-CNN"), ("Legacy_MLP (morph)", "Morph.\nMLP")]
    yc = np.arange(len(pick_c))
    vals = [bidx.loc[k, "mf1_pct"] for k, _ in pick_c]
    lo = [bidx.loc[k, "mf1_pct"] - bidx.loc[k, "mf1_ci_lo"] for k, _ in pick_c]
    hi = [bidx.loc[k, "mf1_ci_hi"] - bidx.loc[k, "mf1_pct"] for k, _ in pick_c]
    cols_c = [C_GRAY if "Legacy" in k else C_BLUE for k, _ in pick_c]
    for i in range(len(pick_c)):
        ax3.errorbar(vals[i], yc[i], xerr=[[lo[i]], [hi[i]]], fmt="o", color=cols_c[i],
                     markersize=4.5, capsize=2.8, linewidth=1.2)
    ax3.axhline(5.5, color="#9CA3AF", linestyle="--", linewidth=0.6)
    ax3.set_yticks(yc)
    ax3.set_yticklabels([l.replace("\n", " ") for _, l in pick_c], fontsize=6.4)
    ax3.invert_yaxis()
    ax3.set_xlabel("3-Class Macro-F1 (%) [95% Boot CI]")
    ax3.set_title("(c) Record-Cluster Bootstrap CIs", fontweight="bold")
    ax3.set_xlim(32, 87)

    fig.tight_layout(w_pad=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig15_per_record_ds2_dominance.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig16_rpeak():
    df = pd.read_csv(RES / "real_ds2_rpeak_robustness.csv")
    jit = df[df["condition"].str.startswith("jitter_")].copy()
    pt = df[df["condition"] == "pan_tompkins_150ms"].copy().set_index("model")
    j_vals = [0, 5, 10, 15, 20]
    j_labels = ["0\n(0 ms)", "±5\n(±14)", "±10\n(±28)", "±15\n(±42)", "±20\n(±56)", "Pan-\nTompk."]
    specs = [
        ("2D_CNN_STFT", "2D-CNN (STFT) [shift-robust]", C_TEAL, "s", "-"),
        ("MLP", "MLP (sklearn, flattened)", C_BLUE, "o", "-"),
        ("DS1SelEns", "SVM+RF (DS1-selected ens.)", C_PURPLE, "^", "--"),
        ("MLP_PyTorch", "MLP-PyTorch (flattened)", C_ORANGE, "D", ":"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 2.5))
    xs = np.arange(len(j_vals))
    x_pt = 5.25
    for mk, lbl, col, mksh, ls in specs:
        sub = jit[jit["model"] == mk].set_index("jitter_samples")
        mf = [float(sub.loc[j, "macro_f1_pct"]) for j in j_vals]
        vr = [float(sub.loc[j, "V_recall_pct"]) for j in j_vals]
        ax1.plot(xs, mf, color=col, marker=mksh, linestyle=ls, linewidth=1.45, markersize=4.8, label=lbl)
        ax1.scatter([x_pt], [float(pt.loc[mk, "macro_f1_pct"])], color=col, marker=mksh, s=46, edgecolor="#111111", linewidth=0.7, zorder=5)
        ax2.plot(xs, vr, color=col, marker=mksh, linestyle=ls, linewidth=1.45, markersize=4.8)
        ax2.scatter([x_pt], [float(pt.loc[mk, "e2e_V_recall_of_3216_pct"])], color=col, marker=mksh, s=46, edgecolor="#111111", linewidth=0.7, zorder=5)

    for ax in (ax1, ax2):
        ax.axvline(4.55, color="#6B7280", linestyle="--", linewidth=0.7)
        ax.set_xticks(list(xs) + [x_pt])
        ax.set_xticklabels(j_labels, fontsize=6.6)
        ax.set_xlabel("Uniform R-Peak Jitter (samples / ms)  |  Automated QRS")
    ax1.set_ylabel("3-Class Macro-F1 (%)")
    ax1.set_title("(a) 3-Class Macro-F1 vs. R-Peak Error", fontweight="bold")
    ax1.set_ylim(18, 82)
    ax1.annotate("2D-CNN overtakes\nflattened models\nat ±5 smp (±14 ms)", xy=(1.03, 62.5), xytext=(1.65, 67.5),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8), fontsize=5.8, color=C_TEAL, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec="#99F6E4", lw=0.5))
    ax1.text(x_pt, 21.5, "Se 96.8%\n+P 99.9%\nmed 0 ms", ha="center", fontsize=5.1, color="#374151")
    ax1.set_xlim(-0.35, 5.72)
    ax2.set_xlim(-0.35, 5.72)

    ax2.set_ylabel("V-Class Sensitivity (%) [PT = end-to-end]")
    ax2.set_title("(b) Ventricular (V) Sensitivity Under Jitter", fontweight="bold")
    ax2.set_ylim(10, 100)

    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=6.4, frameon=True,
               facecolor="white", edgecolor="#D1D5DB", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig16_rpeak_robustness.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def pareto_indices(costs: np.ndarray, quals: np.ndarray) -> list[int]:
    idx = []
    for i in range(len(costs)):
        dom = False
        for j in range(len(costs)):
            if i == j:
                continue
            if costs[j] <= costs[i] and quals[j] >= quals[i] and (costs[j] < costs[i] or quals[j] > quals[i]):
                dom = True
                break
        if not dom:
            idx.append(i)
    return sorted(idx, key=lambda i: costs[i])


def make_fig17_enhanced_pareto():
    """Pareto frontiers on ENHANCED harmonized 3-seed E2 (causal +0 ms) & E1 (cap-2500)."""
    ms = pd.read_csv(RES / "real_ds2_multiseed3_summary.csv")
    e2_3 = ms[(ms["regime"] == "E2_causal") & (ms["task"] == "three_class") & (ms["decision_rule"] == "default")].set_index("model")
    e2_b = ms[(ms["regime"] == "E2_causal") & (ms["task"] == "binary") & (ms["decision_rule"] == "default")].set_index("model")
    el = pd.read_csv(RES / "real_cpu_enhanced_latency.csv")
    el_c = el[(el["preset"] == "fair_enhanced_causal") & (el["task"] == "three_class") & (el["batch_size"] == 1)].set_index("model")

    # Verified enhanced E2 3-seed models (size MB, B=1 E2E ms, bin MF1, 3C MF1, 3C BalAcc)
    e2_pts = [
        ("2D-CNN (STFT)", "2D_CNN_STFT", float(el_c.loc["2D-CNN (STFT)", "fp32_mb"]), float(el_c.loc["2D-CNN (STFT)", "e2e_med_ms"]), C_TEAL, "s"),
        ("MLP-PyTorch",   "MLP_PyTorch", float(el_c.loc["MLP_PyTorch", "fp32_mb"]),   float(el_c.loc["MLP_PyTorch", "e2e_med_ms"]),   C_ORANGE, "D"),
        ("MLP (sklearn)", "MLP",         float(e2_3.loc["MLP", "raw_fp32_mb_mean"]),  float(e2_3.loc["MLP", "lat_b1_e2e_ms_mean"]),   C_BLUE, "o"),
        ("ResNet18-1D",   "ResNet18_1D", float(el_c.loc["ResNet18-1D", "fp32_mb"]),   float(el_c.loc["ResNet18-1D", "e2e_med_ms"]),   C_PURPLE, "^"),
        ("RBF-SVM",       "RBF_SVM",     float(e2_3.loc["RBF_SVM", "raw_fp32_mb_mean"]), float(e2_3.loc["RBF_SVM", "lat_b1_e2e_ms_mean"]), C_GOLD, "P"),
        ("Random Forest", "Random_Forest", float(e2_3.loc["Random_Forest", "checkpoint_size_mb_mean"]) * 0.5, float(e2_3.loc["Random_Forest", "lat_b1_e2e_ms_mean"]), C_GRAY, "v"),
    ]
    # Note: RF raw_fp32_mb_mean in summary CSV may be NaN -> use checkpoint_size_mb_mean cleanly if NaN
    sizes, lats, mf3, mf3_sd, mfb, mfb_sd, ba3 = [], [], [], [], [], [], []
    labels, cols, mks = [], [], []
    for disp, mk, sz, lt, col, msh in e2_pts:
        if np.isnan(sz):
            sz = float(e2_3.loc[mk, "checkpoint_size_mb_mean"])
        if mk == "Random_Forest":
            sz = float(e2_3.loc[mk, "checkpoint_size_mb_mean"])  # serialized MB when raw FP32 undefined
        sizes.append(sz); lats.append(lt)
        mf3.append(float(e2_3.loc[mk, "macro_f1_pct_mean"])); mf3_sd.append(float(e2_3.loc[mk, "macro_f1_pct_std"]))
        mfb.append(float(e2_b.loc[mk, "macro_f1_pct_mean"])); mfb_sd.append(float(e2_b.loc[mk, "macro_f1_pct_std"]))
        ba3.append(float(e2_3.loc[mk, "balanced_accuracy_pct_mean"]))
        labels.append(disp); cols.append(col); mks.append(msh)

    sizes, lats, mf3, mfb, ba3 = map(np.array, (sizes, lats, mf3, mfb, ba3))

    # Also plot morphology-only legacy peak reference line!
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.55, 2.5))
    panels = [
        (ax1, sizes, mf3, mf3_sd, "Model Size (MB, log scale)", "3-Class Macro-F1 (%)", "(a) E2 3-Class: Size vs. MF1", 56.17, (53, 79)),
        (ax2, lats,  mf3, mf3_sd, "B=1 E2E CPU Latency (ms, log)", "3-Class Macro-F1 (%)", "(b) E2 3-Class: Latency vs. MF1", 56.17, (53, 79)),
        (ax3, lats,  mfb, mfb_sd, "B=1 E2E CPU Latency (ms, log)", "Binary Macro-F1 (%)", "(c) E2 Binary: Latency vs. MF1", 78.34, (72, 93)),
    ]
    panel_offsets = [
        {   # (a) Size vs 3C MF1
            "2D-CNN (STFT)": (2, -13), "MLP-PyTorch": (6, 4), "MLP (sklearn)": (6, -3),
            "ResNet18-1D": (-20, 7), "RBF-SVM": (-16, -12), "Random Forest": (-42, -11),
        },
        {   # (b) Latency vs 3C MF1
            "2D-CNN (STFT)": (-20, -13), "MLP-PyTorch": (4, 8), "MLP (sklearn)": (5, -2),
            "ResNet18-1D": (5, 4), "RBF-SVM": (5, -10), "Random Forest": (-42, -11),
        },
        {   # (c) Latency vs Binary MF1
            "2D-CNN (STFT)": (-24, -22), "MLP-PyTorch": (6, -3), "MLP (sklearn)": (6, 4),
            "ResNet18-1D": (5, -10), "RBF-SVM": (5, 4), "Random Forest": (-42, 6),
        },
    ]
    for pi, (ax, cx, qy, qsd, xl, yl, ttl, ref_y, ylim) in enumerate(panels):
        pidx = pareto_indices(cx, qy)
        ax.plot(cx[pidx], qy[pidx], "--", color="#111111", linewidth=0.95, zorder=2, label="E2 Pareto frontier")
        ax.axhline(ref_y, color=C_RED, linestyle=":", linewidth=0.85, label="Morph-only peak")
        for i in range(len(labels)):
            ax.errorbar(cx[i], qy[i], yerr=qsd[i], fmt=mks[i], color=cols[i], markersize=5.6,
                        capsize=2.0, linewidth=0.9, markeredgecolor="#111111" if i in pidx else "white",
                        markeredgewidth=0.75 if i in pidx else 0.3, zorder=4)
            dx, dy = panel_offsets[pi][labels[i]]
            ax.annotate(labels[i].replace(" (sklearn)", " (sk)"), (cx[i], qy[i]),
                        xytext=(dx, dy), textcoords="offset points", fontsize=5.5, color=cols[i],
                        fontweight="bold" if i in pidx else "normal")
        ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(ttl, fontweight="bold")
        ax.set_ylim(*ylim)
    ax1.set_xlim(0.18, 22)
    ax2.set_xlim(0.65, 22)
    ax3.set_xlim(0.65, 22)
    ax1.legend(loc="lower right", fontsize=5.8, frameon=True, facecolor="white")
    fig.tight_layout(w_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig17_enhanced_pareto.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig18_delay():
    ds_stat = pd.read_csv(RES / "real_ds2_delay_stats.csv").iloc[0]
    # Recompute exact extra_ms histogram from cached /tmp/mitbih_npz/test_raw.npz
    z = np.load("/tmp/mitbih_npz/test_raw.npz")
    rids, sidx = z["record_id"], z["sample_index"]
    rr_next = []
    for r in np.unique(rids):
        si = np.sort(sidx[rids == r])
        d = np.diff(si) / 360.0 * 1000.0
        if len(d) > 0:
            rr_next.append(np.append(d, d[-1]))
    rr_next = np.concatenate(rr_next)
    extra = np.clip(np.maximum(600.0, rr_next) - 600.0, 0, 1200)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.25), gridspec_kw={"width_ratios": [1.05, 1.15]})
    # (a) Window vs Heart Rate schematic
    hrs = [60, 100, 120, 180]
    labels_hr = ["60 bpm\n(RR=1000 ms)", "100 bpm\n(RR=600 ms)", "120 bpm\n(RR=500 ms)", "180 bpm\n(RR=333 ms)"]
    for i, hr in enumerate(hrs):
        rr = 60000.0 / hr
        ax1.barh(i, 300, left=-300, height=0.52, color="#CBD5E1", edgecolor="#475569", linewidth=0.6)
        ax1.barh(i, 600, left=0, height=0.52, color="#FED7AA", edgecolor="#C2410C", linewidth=0.6)
        if rr > 600:
            ax1.barh(i, rr - 600, left=600, height=0.52, color="#FCA5A5", edgecolor=C_RED, linewidth=0.6, hatch="///")
        ax1.plot([rr], [i], "v", color=C_RED, markersize=5)
    ax1.axvline(0, color="#111111", linewidth=0.9)
    ax1.set_yticks(range(4)); ax1.set_yticklabels(labels_hr, fontsize=6.5)
    ax1.set_xlabel("Time Relative to Current R-Peak (ms)")
    ax1.set_title("(a) Post-R Buffer (600 ms) vs. Extra Next-R Wait", fontweight="bold")
    ax1.set_xlim(-340, 1220)
    from matplotlib.patches import Patch
    ax1.legend(handles=[
        Patch(facecolor="#CBD5E1", edgecolor="#475569", label="Pre-R (300 ms)"),
        Patch(facecolor="#FED7AA", edgecolor="#C2410C", label="Post-R (600 ms)"),
        Patch(facecolor="#FCA5A5", edgecolor=C_RED, hatch="///", label="Extra wait"),
    ], loc="upper right", fontsize=5.5, frameon=True, facecolor="white")

    # (b) Empirical extra delay distribution across all 41,889 DS2 beats
    bins = np.linspace(0, 1000, 41)
    ax2.hist(extra, bins=bins, color=C_BLUE, alpha=0.80, edgecolor="white", linewidth=0.3, density=False)
    ax2.axvline(ds_stat["extra_delay_median_ms"], color=C_RED, linestyle="--", linewidth=1.1,
                label=f"Median = {ds_stat['extra_delay_median_ms']:.1f} ms")
    ax2.axvline(ds_stat["extra_delay_p95_ms"], color=C_ORANGE, linestyle=":", linewidth=1.1,
                label=f"P95 = {ds_stat['extra_delay_p95_ms']:.1f} ms")
    ax2.set_xlabel("Extra Wait for Full-RR: max(600, RR_next) − 600 (ms)")
    ax2.set_ylabel("DS2 Beat Count")
    ax2.set_title("(b) Empirical Full-RR Extra Delay on DS2 (n = 41,889)", fontweight="bold")
    ax2.set_ylim(0, 11400)
    ax2.annotate(f"{ds_stat['pct_zero_extra_delay']:.1f}% of beats:\n0 ms extra wait\n(RR_next ≤ 600 ms)",
                 xy=(15, 9800), xytext=(175, 7600),
                 arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=0.75),
                 fontsize=5.8, color="#1E3A8A", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#93C5FD", lw=0.6))
    ax2.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig18_exact_delay_distribution.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig14_loo()
    make_fig15_per_record()
    make_fig16_rpeak()
    make_fig17_enhanced_pareto()
    make_fig18_delay()
    print("Generated fig14..fig18 successfully!")
