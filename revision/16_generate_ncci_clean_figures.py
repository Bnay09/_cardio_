#!/usr/bin/env python3
"""Generate clean, zero-leak, 300-DPI IEEE figures for the NCCI 2026 revision."""
from __future__ import annotations
import ast
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "revision" / "results"
FIG = ROOT / "revision" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.dpi": 300,
})

C_NAVY = "#1B365D"
C_TEAL = "#1F7A8C"
C_CORAL = "#C8553D"
C_AMBER = "#D99100"
C_SLATE = "#5C6B73"
C_GREEN = "#2E7D5B"
C_LIGHT = "#A9BCD0"


def make_fig2_overlap_and_ablation():
    ov = pd.read_csv(RES / "real_morphological_overlap_ds2.csv")
    loo = pd.read_csv(RES / "real_ds2_loo_ablation.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.72), gridspec_kw={"width_ratios": [1.02, 1.18]})

    # (a) Single-feature AUROC + median values comparison
    feats = ["QRS corr.\n(MLII)", "Pre-RR / loc20\n(causal)", "Pause ratio\n(1-beat look.)"]
    r0 = ov.iloc[0]
    s_vs_n = [r0["qrs_corr_mlii_S_vs_N"], r0["pre_rr_ratio20_S_vs_N"], r0["pause_ratio_S_vs_N"]]
    v_vs_n = [r0["qrs_corr_mlii_V_vs_N"], r0["pre_rr_ratio20_V_vs_N"], 0.0]
    x = np.arange(len(feats))
    w = 0.34
    b1 = ax1.bar(x - w/2, s_vs_n, w, color=C_CORAL, edgecolor="white", label="S vs. N (AUROC)")
    b2 = ax1.bar(x[:2] + w/2, v_vs_n[:2], w, color=C_NAVY, edgecolor="white", label="V vs. N (AUROC)")
    ax1.axhline(0.5, color="#444444", lw=0.8, ls=":", label="Chance (0.50)")
    for rect, val in zip(b1, s_vs_n):
        ax1.text(rect.get_x() + rect.get_width()/2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_CORAL)
    for rect, val in zip(b2, v_vs_n[:2]):
        ax1.text(rect.get_x() + rect.get_width()/2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_NAVY)
    ax1.set_xticks(x); ax1.set_xticklabels(feats)
    ax1.set_ylim(0.40, 1.19)
    ax1.set_ylabel("Single-Feature ROC-AUC on DS2")
    ax1.set_title("(a) Measured Morphology vs. Timing Separability")
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.92, fontsize=5.6, columnspacing=0.8, handlelength=1.2)
    ax1.text(0.5, 0.03,
             "Median QRS corr. (MLII): N = 0.995, S = 0.993, V = 0.620",
             transform=ax1.transAxes, ha="center", fontsize=5.8, color="#222222",
             bbox=dict(boxstyle="round,pad=0.20", fc="#F4F6F9", ec="#CCD5E0", lw=0.6))

    # (b) Leave-one-out ablation (delta macro-F1 pp relative to full causal pipeline)
    piv = loo.pivot(index="config", columns="model", values="macro_f1_pct")
    base = piv.loc["full_E2_causal"]
    items = [
        ("minus_rr_and_template", "Remove RR + template"),
        ("minus_stratified_split", "Unstratified DS1 split"),
        ("minus_minority_aug", "Remove 3× augmentation"),
        ("minus_template_only", "Remove template only"),
        ("minus_rr_only", "Remove RR intervals only"),
        ("minus_beat_z", "Remove per-beat z-norm"),
        ("minus_ecg_clean", "Remove bandpass + notch"),
        ("minus_imbalance_loss", "Unweighted cross-entropy"),
        ("plus_post_rr_E3", "Add 4 lookahead features"),
    ]
    labels = [lb for _, lb in items]
    y = np.arange(len(items))
    h = 0.27
    d_mlp = [piv.loc[k, "MLP"] - base["MLP"] for k, _ in items]
    d_cnn = [piv.loc[k, "2D_CNN_STFT"] - base["2D_CNN_STFT"] for k, _ in items]
    d_pt  = [piv.loc[k, "MLP_PyTorch"] - base["MLP_PyTorch"] for k, _ in items]
    ax2.barh(y + h, d_mlp, h, color=C_NAVY, label="MLP")
    ax2.barh(y,     d_cnn, h, color=C_TEAL, label="2D-CNN (STFT)")
    ax2.barh(y - h, d_pt,  h, color=C_AMBER, label="MLP-PyTorch (late)")
    ax2.axvline(0.0, color="#222222", lw=0.8)
    ax2.set_yticks(y); ax2.set_yticklabels(labels, fontsize=6.6)
    ax2.invert_yaxis()
    ax2.set_xlim(-21.5, 8.2)
    ax2.set_xlabel("Δ 3-Class Macro-F1 (pp) vs. Full Causal Pipeline")
    ax2.set_title("(b) Leave-One-Out Factor Ablation (Single Seed 42)")
    ax2.legend(loc="center left", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.8)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG / "fig_ncci_2_overlap_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_legacy_vs_causal():
    leg = pd.read_csv(RES / "real_legacy_multiseed3_ds2.csv")
    ms = pd.read_csv(RES / "real_ds2_multiseed3_per_seed.csv")
    c_e2 = ms[(ms.preset == "fair_enhanced_causal") & (ms.task == "three_class") & (ms.decision_rule == "default")]
    l_3c = leg[leg.task == "three_class"]

    fig = plt.figure(figsize=(7.15, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.92, 0.92], wspace=0.34)
    ax0 = fig.add_subplot(gs[0, 0])

    models = [("RBF_SVM", "RBF-SVM"), ("Random_Forest", "RF"), ("MLP", "MLP"), ("2D_CNN_STFT", "2D-CNN")]
    x = np.arange(len(models))
    w = 0.35
    lm = [l_3c[l_3c.model == k].macro_f1_pct.mean() for k, _ in models]
    ls = [l_3c[l_3c.model == k].macro_f1_pct.std() for k, _ in models]
    em = [c_e2[c_e2.model == k].macro_f1_pct.mean() for k, _ in models]
    es = [c_e2[c_e2.model == k].macro_f1_pct.std() for k, _ in models]
    ax0.bar(x - w/2, lm, w, yerr=ls, capsize=2.5, color=C_LIGHT, edgecolor=C_SLATE, lw=0.6, label="Morphology-only (3-seed)")
    ax0.bar(x + w/2, em, w, yerr=es, capsize=2.5, color=C_NAVY, edgecolor="white", label="Causal rhythm+tmpl (3-seed)")
    for i in range(len(models)):
        ax0.text(x[i] - w/2, lm[i] + ls[i] + 1.3, f"{lm[i]:.1f}", ha="center", fontsize=6.0, color="#333")
        ax0.text(x[i] + w/2, em[i] + es[i] + 1.3, f"{em[i]:.1f}", ha="center", fontsize=6.0, fontweight="bold", color=C_NAVY)
    ax0.set_xticks(x); ax0.set_xticklabels([lb for _, lb in models])
    ax0.set_ylim(0, 96)
    ax0.set_ylabel("DS2 3-Class Macro-F1 (%)")
    ax0.set_title("(a) Morphology-Only vs. Causal Pipeline")
    ax0.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.94, fontsize=5.9)

    def plot_cm(ax, cm, title):
        cm = np.asarray(cm, dtype=float)
        row_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                col = "white" if row_pct[i, j] > 55 else "#111111"
                ax.text(j, i, f"{row_pct[i,j]:.1f}%\n({int(cm[i,j]):,})", ha="center", va="center", fontsize=5.8, color=col, fontweight="bold" if i==j else "normal")
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["N", "S", "V"])
        ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["N", "S", "V"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(title, fontsize=7.9)
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)

    # Seed-42 representative confusion matrices (exact sum = 41,889!)
    cm_leg = ast.literal_eval(l_3c[(l_3c.model == "2D_CNN_STFT") & (l_3c.seed == 42)].iloc[0]["cm"])
    cm_res = ast.literal_eval(c_e2[(c_e2.model == "ResNet18_1D") & (c_e2.seed == 42)].iloc[0]["confusion_matrix"])
    plot_cm(fig.add_subplot(gs[0, 1]), cm_leg, "(b) Legacy 2D-CNN (seed 42)")
    plot_cm(fig.add_subplot(gs[0, 2]), cm_res, "(c) Causal ResNet18-1D (seed 42)")

    fig.savefig(FIG / "fig_ncci_3_legacy_vs_causal.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_per_record_bootstrap():
    pw = pd.read_csv(RES / "real_ds2_bootstrap_pairwise.csv")
    bc = pd.read_csv(RES / "real_ds2_bootstrap_ci_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.55), gridspec_kw={"width_ratios": [1.05, 1.15]})

    name_map = {
        "E2_RBF_SVM (def)": "RBF-SVM",
        "E2_MLP (def)": "MLP (early)",
        "E2_DS1SelEns (RBF_SVM+Random_Forest)": "CV-sel. SVM+RF",
        "E2_Random_Forest (def)": "Random Forest",
        "E2_2D_CNN_STFT (def)": "2D-CNN (STFT)",
        "E2_MLP_PyTorch (def)": "MLP-PT (late)",
    }
    order = list(name_map.keys())
    pw_m = pw.set_index("model_a").loc[order]
    y = np.arange(len(order))
    means = pw_m["delta_mf1_mean_pp"].values
    lo = means - pw_m["ci_lo_pp"].values
    hi = pw_m["ci_hi_pp"].values - means
    colors = [C_GREEN if p < 0.05 else C_CORAL for p in pw_m["p_boot_2sided"].values]
    ax1.axvline(0.0, color="#222222", lw=0.9, ls="--")
    for i in range(len(order)):
        ax1.errorbar(means[i], y[i], xerr=[[lo[i]], [hi[i]]], fmt="o", color=colors[i],
                     ecolor=colors[i], elinewidth=1.6, capsize=3, markersize=5.2)
        p = pw_m["p_boot_2sided"].values[i]
        ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        ax1.text(pw_m["ci_hi_pp"].values[i] + 0.7, y[i], ptxt, va="center", fontsize=6.0, color=colors[i], fontweight="bold")
    ax1.set_yticks(y); ax1.set_yticklabels([name_map[k] for k in order], fontsize=6.9)
    ax1.invert_yaxis()
    ax1.set_xlim(-16, 39)
    ax1.set_xlabel("Δ Macro-F1 (pp) vs. Legacy 2D-CNN (95% CI)")
    ax1.set_title("(a) 18-Rec. Bootstrap ΔMF1 (2,000 Res.)")

    # (b) Record 232 (76.7% of S) vs remaining 17 records S recall
    bc_order = ["E2_RBF_SVM (def)", "E2_MLP (def)", "E2_Random_Forest (def)", "E2_2D_CNN_STFT (def)", "E2_MLP_PyTorch (def)", "Legacy_2D_CNN_STFT (morph)"]
    bc_lbl = ["RBF-SVM", "MLP", "RF", "2D-CNN", "MLP-PT\n(late)", "Legacy\n2D-CNN"]
    bm = bc.set_index("model").loc[bc_order]
    x = np.arange(len(bc_order)); w = 0.36
    ax2.bar(x - w/2, bm["rec232_s_rec_pct"], w, color=C_CORAL, edgecolor="white", label="Record 232 only (n = 1,382 S)")
    ax2.bar(x + w/2, bm["no232_s_rec_pct"], w, color=C_TEAL, edgecolor="white", label="Other 17 records (n = 419 S)")
    for i, (r1, r2, fa) in enumerate(zip(bm["rec232_s_rec_pct"], bm["no232_s_rec_pct"], bm["false_S_per_h"])):
        ax2.text(x[i] - w/2, r1 + 1.5, f"{r1:.0f}%", ha="center", fontsize=5.6, color=C_CORAL)
        ax2.text(x[i] + w/2, r2 + 1.5, f"{r2:.0f}%", ha="center", fontsize=5.6, color=C_TEAL)
        ax2.text(x[i], max(r1, r2) + 8.0, f"{fa:.0f}/h", ha="center", fontsize=5.3, color="#444444", style="italic")
    ax2.set_xticks(x); ax2.set_xticklabels(bc_lbl, fontsize=6.6)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("DS2 Supraventricular (S) Recall (%)")
    ax2.set_title("(b) Record-232 Skew & False S Alerts / h (Italic)")
    ax2.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG / "fig_ncci_4_per_record_bootstrap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5_latency_pareto():
    lat = pd.read_csv(RES / "real_true16d_cpu_latency.csv")
    b1 = lat[(lat.batch_size == 1) & (lat.rr_dim == 16)].copy()
    ms = pd.read_csv(RES / "real_ds2_multiseed3_per_seed.csv")
    c_e2 = ms[(ms.preset == "fair_enhanced_causal") & (ms.task == "three_class") & (ms.decision_rule == "default")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.68), gridspec_kw={"width_ratios": [1.18, 1.0]})

    order = [
        "MLP-PyTorch (early concat)",
        "MLP-PyTorch (late fusion)",
        "MLP (sklearn)",
        "2D-CNN (STFT)",
        "ResNet18-1D",
        "InceptionTime",
        "RBF-SVM",
        "BiLSTM",
        "Random Forest",
    ]
    short = [
        "MLP-PT (early)",
        "MLP-PT (late)",
        "MLP (sklearn)",
        "2D-CNN (STFT)",
        "ResNet18-1D",
        "InceptionTime*",
        "RBF-SVM",
        "BiLSTM*",
        "Random Forest",
    ]
    bm = b1.set_index("model").loc[order]
    y = np.arange(len(order))
    pre = bm["pre_mean"].values
    mod = bm["mod_mean"].values
    tot = bm["e2e_mean"].values
    shr = bm["pre_share_mean_pct"].values
    ax1.barh(y, pre, color=C_TEAL, height=0.62, label="Preprocessing (filter + 16-d RR [+ STFT])")
    ax1.barh(y, mod, left=pre, color=C_NAVY, height=0.62, label="Model forward pass")
    for i in range(len(order)):
        ax1.text(tot[i] + 0.22, y[i], f"{tot[i]:.2f} ms ({shr[i]:.0f}% pre)", va="center", fontsize=5.8, color="#111")
    ax1.set_yticks(y); ax1.set_yticklabels(short, fontsize=6.7)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 23.0)
    ax1.set_xlabel("Single-Beat (B = 1) CPU Latency (ms / beat, mean)")
    ax1.set_title("(a) Paired True 16-d Latency Decomposition")
    ax1.legend(loc="upper right", fontsize=5.7, frameon=True, facecolor="white", framealpha=0.94)
    ax1.text(0.98, 0.72, "Pan-Tompkins QRS:\n+0.013 ms/beat", transform=ax1.transAxes,
             ha="right", va="top", fontsize=5.5, color="#333", style="italic",
             bbox=dict(boxstyle="round,pad=0.18", fc="#F4F6F9", ec="#CCD5E0", lw=0.5))

    # (b) 3-class Macro-F1 vs B=1 E2E latency scatter (bubble area ~ FP32 weight MB)
    pts = [
        ("MLP (sklearn)", c_e2[c_e2.model=="MLP"].macro_f1_pct.mean(), C_GREEN, (-28, 7), "MLP\n(0.36 MB)"),
        ("MLP-PyTorch (early concat)", pd.read_csv(RES/"real_e2_early_mlp_pytorch_3seed.csv").query("task=='three_class'").macro_f1_pct.mean(), "#26996A", (6, -12), "MLP-PT early\n(τ=0.6, 91 KB INT8)"),
        ("MLP-PyTorch (late fusion)", c_e2[c_e2.model=="MLP_PyTorch"].macro_f1_pct.mean(), C_AMBER, (6, 2), "MLP-PT late†\n(high FA)"),
        ("2D-CNN (STFT)", c_e2[c_e2.model=="2D_CNN_STFT"].macro_f1_pct.mean(), C_TEAL, (6, -11), "2D-CNN\n(0.24 MB)"),
        ("ResNet18-1D", c_e2[c_e2.model=="ResNet18_1D"].macro_f1_pct.mean(), C_NAVY, (6, 3), "ResNet18-1D\n(3.70 MB)"),
        ("RBF-SVM", c_e2[c_e2.model=="RBF_SVM"].macro_f1_pct.mean(), C_CORAL, (6, -8), "RBF-SVM\n(10.4 MB)"),
        ("Random Forest", c_e2[c_e2.model=="Random_Forest"].macro_f1_pct.mean(), C_SLATE, (-42, 7), "RF\n(5.4 MB)"),
    ]
    for mk, mf1, col, (dx, dy), lbl in pts:
        r = bm.loc[mk]
        sz = 45 + 38 * np.sqrt(max(r["fp32_mb"], 0.1))
        ax2.scatter(r["e2e_mean"], mf1, s=sz, color=col, alpha=0.88, edgecolors="white", lw=0.8, zorder=4)
        ax2.annotate(lbl, (r["e2e_mean"], mf1), xytext=(dx, dy), textcoords="offset points",
                     fontsize=5.7, color="#1a1a1a", fontweight="bold" if "MLP" in lbl and "late" not in lbl or "ResNet" in lbl else "normal")
    # Pareto frontier (non-dominated in low latency & high MF1, excl. unstable late MLP-PT)
    px = [bm.loc["MLP-PyTorch (early concat)", "e2e_mean"], bm.loc["MLP (sklearn)", "e2e_mean"], bm.loc["ResNet18-1D", "e2e_mean"]]
    py = [pts[1][1], pts[0][1], pts[4][1]]
    ax2.plot(px, py, ls=":", color=C_GREEN, lw=1.2, zorder=2, label="Low-FA Pareto frontier")
    ax2.set_xscale("log")
    ax2.set_xlim(0.65, 22)
    ax2.set_ylim(63.2, 75.8)
    ax2.set_xticks([0.8, 1, 2, 4, 8, 16]); ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax2.set_xlabel("B = 1 End-to-End CPU Latency (ms / beat, log)")
    ax2.set_ylabel("DS2 3-Class Macro-F1 (%) [3-seed mean]")
    ax2.set_title("(b) Accuracy–Latency–Size Trade-Off")
    ax2.legend(loc="lower left", fontsize=5.9, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG / "fig_ncci_5_latency_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig2_overlap_and_ablation()
    make_fig3_legacy_vs_causal()
    make_fig4_per_record_bootstrap()
    make_fig5_latency_pareto()
    print("Generated 4 clean NCCI 2026 figures in revision/figures/")
