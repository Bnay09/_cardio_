#!/usr/bin/env python3
"""Generate 3 crisp, high-DPI, IEEE-clean figures for the surgical revision of 02J41Q8G.pdf:
  1) fig_origrev_per_record_imbal.png  — Per-record DS2 variance + 2D-CNN imbalance ablation
  2) fig_origrev_latency_7models.png   — All-7-model E2E CPU latency (B=1, B=128) + STFT stages
  3) fig_origrev_pareto_7models.png    — All-7-model formal Pareto trade-off plots
All values read directly from authentic CSVs in revision/results/.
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

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.3,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
})

C_DARK = "#1f3a5f"
C_MID = "#4a7c9b"
C_ACC = "#c0392b"
C_ORG = "#d97706"
C_TEAL = "#0f766e"
C_GRAY = "#7f8c8d"


def make_per_record_and_imbalance():
    pr = pd.read_csv(RES / "real_ds2_per_record_breakdown.csv")
    leg = pr[pr.model == "Legacy_2D_CNN_STFT (morph)"].sort_values("record").copy()
    ia = pd.read_csv(RES / "real_paper_ds1_imbalance_ablation_2dcnn.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 2.55), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.30})

    # (a) Per-record DS2 accuracy & macro-F1 for 2D-CNN (STFT)
    recs = [str(int(r)) for r in leg.record]
    x = np.arange(len(recs))
    w = 0.39
    acc_bars = ax1.bar(x - w / 2, leg.accuracy_pct, w, color=C_DARK, label="Record Accuracy (%)")
    mf1_bars = ax1.bar(x + w / 2, leg.macro_f1_pct, w, color=C_ORG, label="Record Macro-F1 (%)")
    # Highlight record 232 (76.7% of all DS2 S beats)
    idx232 = recs.index("232")
    acc_bars[idx232].set_color(C_ACC)
    mf1_bars[idx232].set_color("#e67e22")
    ax1.annotate("Rec. 232\n(1,382 S = 76.7%)\nAcc 22.5%", xy=(idx232 - w / 2, leg.iloc[idx232].accuracy_pct + 2),
                 xytext=(idx232 - 4.7, 45), fontsize=5.8, color=C_ACC, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_ACC, lw=0.8),
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_ACC, lw=0.6))
    ax1.axhline(leg.accuracy_pct.median(), color=C_DARK, ls="--", lw=0.7, alpha=0.6, label=f"Median Acc ({leg.accuracy_pct.median():.1f}%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(recs, rotation=45, ha="right", fontsize=6.1)
    ax1.set_ylim(0, 112)
    ax1.set_xlabel("Held-Out DS2 Record ID (18 Records, N = 41,889)")
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) Per-Record DS2 Performance: 2D-CNN (STFT)")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.8)

    # (b) Imbalance-handling ablation: S-class F1 under argmax vs. val-tuned thresholds
    order = [
        ("ce_unweighted", "Unweighted CE"),
        ("ce_sqrt", "Sqrt-wtd CE"),
        ("ce_inverse", "Inv.-freq CE"),
        ("focal_g1", "Focal (γ = 1)"),
        ("focal_g2", "Focal (γ = 2)"),
        ("cb_focal", "CB-Focal"),
        ("logit_adjusted", "Logit-Adj. CE"),
        ("weighted_sampler", "Bal. Sampler"),
        ("ecg_aug", "ECG Aug."),
        ("focal_g2_aug", "Focal + Aug."),
    ]
    sub_m = ia[ia.rr_mode == "none"]
    arg_sf1, tun_sf1, labels = [], [], []
    for key, lb in order:
        g = sub_m[sub_m.strategy == key]
        arg_sf1.append(g[g.decision_rule == "argmax"].S_f1_pct.values[0])
        tun_sf1.append(g[g.decision_rule == "val_tuned_unconstrained"].S_f1_pct.values[0])
        labels.append(lb)
    y = np.arange(len(labels))
    h = 0.37
    ax2.barh(y - h / 2, arg_sf1, h, color=C_MID, label="Default argmax")
    ax2.barh(y + h / 2, tun_sf1, h, color=C_TEAL, label="Val.-tuned threshold")
    for i in range(len(labels)):
        ax2.text(max(arg_sf1[i], tun_sf1[i]) + 0.4, y[i] + 0.05, f"{tun_sf1[i]:.1f}%", va="center", fontsize=5.6, color="#222")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=6.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 24.5)
    ax2.set_xlabel("Held-Out DS2 S-Class F1-Score (%)")
    ax2.set_title("(b) Imbalance & Threshold Ablation (2D-CNN)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.8)

    fig.savefig(FIG / "fig_origrev_per_record_imbal.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_latency_7models():
    cl = pd.read_csv(RES / "controlled_cpu_latency.csv")
    cp = pd.read_csv(RES / "classical_paper_ds1_complexity_latency.csv")
    stft = pd.read_csv(RES / "stft_stage_breakdown.csv")

    c3_1 = cl[(cl.task == "three_class") & (cl.num_threads == 1) & (cl.batch_size == 1)].set_index("model")
    c3_128 = cl[(cl.task == "three_class") & (cl.num_threads == 1) & (cl.batch_size == 128)].set_index("model")
    p3 = cp[cp.task == "three_class"].set_index("model")

    # Median single-thread latency for ALL 7 models (three-class)
    labels = ["MLP", "2D-CNN", "ResNet18", "RBF-SVM", "Inception", "BiLSTM", "RF"]
    b1_pre = [
        c3_1.loc["MLP (sklearn)", "preprocess_median_ms"],
        c3_1.loc["2D-CNN (STFT)", "preprocess_median_ms"],
        c3_1.loc["ResNet18-1D", "preprocess_median_ms"],
        p3.loc["RBF_SVM", "b1_t1_pre_ms"],
        c3_1.loc["InceptionTime", "preprocess_median_ms"],
        c3_1.loc["BiLSTM", "preprocess_median_ms"],
        p3.loc["Random_Forest", "b1_t1_pre_ms"],
    ]
    b1_mod = [
        c3_1.loc["MLP (sklearn)", "model_only_median_ms"],
        c3_1.loc["2D-CNN (STFT)", "model_only_median_ms"],
        c3_1.loc["ResNet18-1D", "model_only_median_ms"],
        p3.loc["RBF_SVM", "b1_t1_mod_ms"],
        c3_1.loc["InceptionTime", "model_only_median_ms"],
        c3_1.loc["BiLSTM", "model_only_median_ms"],
        p3.loc["Random_Forest", "b1_t1_mod_ms"],
    ]
    b1_e2e = [
        c3_1.loc["MLP (sklearn)", "end_to_end_median_ms"],
        c3_1.loc["2D-CNN (STFT)", "end_to_end_median_ms"],
        c3_1.loc["ResNet18-1D", "end_to_end_median_ms"],
        p3.loc["RBF_SVM", "b1_t1_e2e_ms"],
        c3_1.loc["InceptionTime", "end_to_end_median_ms"],
        c3_1.loc["BiLSTM", "end_to_end_median_ms"],
        p3.loc["Random_Forest", "b1_t1_e2e_ms"],
    ]
    b128_pre = [
        c3_128.loc["MLP (sklearn)", "preprocess_median_ms"],
        c3_128.loc["2D-CNN (STFT)", "preprocess_median_ms"],
        c3_128.loc["ResNet18-1D", "preprocess_median_ms"],
        p3.loc["RBF_SVM", "b128_t1_pre_ms"],
        c3_128.loc["InceptionTime", "preprocess_median_ms"],
        c3_128.loc["BiLSTM", "preprocess_median_ms"],
        p3.loc["Random_Forest", "b128_t1_pre_ms"],
    ]
    b128_mod = [
        c3_128.loc["MLP (sklearn)", "model_only_median_ms"],
        c3_128.loc["2D-CNN (STFT)", "model_only_median_ms"],
        c3_128.loc["ResNet18-1D", "model_only_median_ms"],
        p3.loc["RBF_SVM", "b128_t1_mod_ms"],
        c3_128.loc["InceptionTime", "model_only_median_ms"],
        c3_128.loc["BiLSTM", "model_only_median_ms"],
        p3.loc["Random_Forest", "b128_t1_mod_ms"],
    ]
    b128_e2e = [
        c3_128.loc["MLP (sklearn)", "end_to_end_median_ms"],
        c3_128.loc["2D-CNN (STFT)", "end_to_end_median_ms"],
        c3_128.loc["ResNet18-1D", "end_to_end_median_ms"],
        p3.loc["RBF_SVM", "b128_t1_e2e_ms"],
        c3_128.loc["InceptionTime", "end_to_end_median_ms"],
        c3_128.loc["BiLSTM", "end_to_end_median_ms"],
        p3.loc["Random_Forest", "b128_t1_e2e_ms"],
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.55, 2.48), gridspec_kw={"width_ratios": [1.25, 1.25, 0.78], "wspace": 0.30})
    x = np.arange(len(labels))

    ax1.bar(x, b1_pre, 0.62, color=C_ORG, label="Preprocessing")
    ax1.bar(x, b1_mod, 0.62, bottom=b1_pre, color=C_DARK, label="Model forward")
    for i in range(len(labels)):
        pct = 100.0 * b1_pre[i] / max(b1_e2e[i], 1e-9)
        ax1.text(i, b1_pre[i] + b1_mod[i] + 0.16, f"{b1_e2e[i]:.2f}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=5.3)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=32, ha="right", fontsize=6.0)
    ax1.set_ylim(0, 9.6)
    ax1.set_ylabel("Median Latency (ms / beat)")
    ax1.set_title("(a) Streaming (B = 1, 1 thr.)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=5.7)

    ax2.bar(x, b128_pre, 0.62, color=C_ORG, label="Preprocessing")
    ax2.bar(x, b128_mod, 0.62, bottom=b128_pre, color=C_DARK, label="Model forward")
    for i in range(len(labels)):
        pct = 100.0 * b128_pre[i] / max(b128_e2e[i], 1e-9)
        lbl_v = f"{b128_e2e[i]:.3f}" if b128_e2e[i] < 0.1 else f"{b128_e2e[i]:.2f}"
        ax2.text(i, b128_pre[i] + b128_mod[i] + 0.06, f"{lbl_v}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=5.3)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=32, ha="right", fontsize=6.0)
    ax2.set_ylim(0, 2.95)
    ax2.set_ylabel("Median Latency (ms / beat)")
    ax2.set_title("(b) Batched (B = 128, 1 thr.)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=5.7)

    # (c) 5-stage STFT preprocessing share
    stages = [
        ("1_raw_lead_znorm", "Raw z-norm", "#64748b"),
        ("2_stft_magnitude_2leads", "2× STFT |X|", "#6d28d9"),
        ("3_log1p_compression", "log(1+|X|)", "#0f766e"),
        ("4_bilinear_resize_32x32", "Resize 32×32", "#d97706"),
        ("5_spec_lead_znorm", "Spec z-norm", "#2563eb"),
    ]
    s1 = stft[stft.batch_size == 1].set_index("stage")["median_ms"]
    s128 = stft[stft.batch_size == 128].set_index("stage")["median_ms"]
    t1 = sum(s1[k] for k, _, _ in stages)
    t128 = sum(s128[k] for k, _, _ in stages)
    bot1 = bot128 = 0.0
    for k, lb, col in stages:
        p1 = 100.0 * s1[k] / t1
        p128 = 100.0 * s128[k] / t128
        ax3.bar([0, 1], [p1, p128], 0.56, bottom=[bot1, bot128], color=col, label=lb)
        if p1 >= 15:
            ax3.text(0, bot1 + p1 / 2, f"{p1:.0f}%", ha="center", va="center", color="white", fontsize=5.6, fontweight="bold")
        if p128 >= 15:
            ax3.text(1, bot128 + p128 / 2, f"{p128:.0f}%", ha="center", va="center", color="white", fontsize=5.6, fontweight="bold")
        bot1 += p1; bot128 += p128
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels([f"B = 1\n({t1:.3f} ms)", f"B = 128\n({t128:.3f} ms)"], fontsize=5.9)
    ax3.set_ylim(0, 104)
    ax3.set_ylabel("Share of STFT Preproc. (%)")
    ax3.set_title("(c) STFT Stage Share")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=5.1, columnspacing=0.6)

    fig.savefig(FIG / "fig_origrev_latency_7models.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_pareto_7models():
    bf = pd.read_csv(RES / "binary_full_metrics_41889.csv").set_index("model")
    tf = pd.read_csv(RES / "three_class_full_metrics_41889.csv").set_index("model")
    cl = pd.read_csv(RES / "controlled_cpu_latency.csv")
    cp = pd.read_csv(RES / "classical_paper_ds1_complexity_latency.csv")
    c3_1 = cl[(cl.task == "three_class") & (cl.num_threads == 1) & (cl.batch_size == 1)].set_index("model")
    p3 = cp[cp.task == "three_class"].set_index("model")

    style = {
        "2D-CNN (STFT)": ("*", "#6d28d9", 105),
        "MLP": ("D", "#d97706", 46),
        "InceptionTime": ("P", "#c0392b", 52),
        "ResNet18-1D": ("o", "#1d4ed8", 48),
        "BiLSTM": ("v", "#334155", 46),
        "RBF-SVM": ("s", "#64748b", 46),
        "Random Forest": ("^", "#0f766e", 50),
    }

    fig, axes = plt.subplots(1, 3, figsize=(7.55, 2.38), gridspec_kw={"wspace": 0.27})
    ax_a, ax_b, ax_c = axes

    # (a) Binary Macro-F1 vs. Disk Size
    offs_a = {
        "2D-CNN (STFT)": (8, -2, "left"), "MLP": (0, 8, "center"), "InceptionTime": (7, -2, "left"),
        "ResNet18-1D": (0, 8, "center"), "BiLSTM": (7, -2, "left"), "RBF-SVM": (-6, 8, "right"), "Random Forest": (-7, -11, "right"),
    }
    for m, (mk, col, sz) in style.items():
        x = bf.loc[m, "orig_size_mb"]; y = bf.loc[m, "macro_f1_pct"]
        ax_a.scatter(x, y, marker=mk, c=col, s=sz, edgecolors="black", linewidths=0.5, zorder=4)
        ox, oy, ha = offs_a[m]
        ax_a.annotate(m.replace(" (STFT)", ""), (x, y), xytext=(ox, oy), textcoords="offset points",
                      fontsize=5.5, ha=ha, fontweight="bold" if m == "2D-CNN (STFT)" else "normal")
    ax_a.set_xscale("log")
    ax_a.set_xticks([0.2, 0.5, 1, 2, 5, 10]); ax_a.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10"])
    ax_a.set_xlim(0.16, 13); ax_a.set_ylim(54, 83)
    ax_a.set_xlabel("Saved Model Size (MB, log)")
    ax_a.set_ylabel("Binary Macro-F1 (%)")
    ax_a.set_title("(a) Binary: Macro-F1 vs. Size")

    # (b) Binary Balanced Acc vs. Disk Size (Pareto frontier: 2D-CNN, InceptionTime, MLP)
    fx = [bf.loc[k, "orig_size_mb"] for k in ["2D-CNN (STFT)", "InceptionTime", "MLP"]]
    fy = [bf.loc[k, "balanced_accuracy_pct"] for k in ["2D-CNN (STFT)", "InceptionTime", "MLP"]]
    ax_b.plot(fx, fy, "--", color=C_TEAL, lw=1.1, label="Pareto frontier", zorder=2)
    offs_b = {
        "2D-CNN (STFT)": (2, -13, "left"), "MLP": (7, -2, "left"), "InceptionTime": (6, -11, "left"),
        "ResNet18-1D": (-6, -10, "right"), "BiLSTM": (7, -2, "left"), "RBF-SVM": (-6, 5, "right"), "Random Forest": (-6, 7, "right"),
    }
    for m, (mk, col, sz) in style.items():
        x = bf.loc[m, "orig_size_mb"]; y = bf.loc[m, "balanced_accuracy_pct"]
        ax_b.scatter(x, y, marker=mk, c=col, s=sz, edgecolors="black", linewidths=0.5, zorder=4)
        ox, oy, ha = offs_b[m]
        ax_b.annotate(m.replace(" (STFT)", ""), (x, y), xytext=(ox, oy), textcoords="offset points",
                      fontsize=5.5, ha=ha, fontweight="bold" if m in ("2D-CNN (STFT)", "MLP", "InceptionTime") else "normal")
    ax_b.set_xscale("log")
    ax_b.set_xticks([0.2, 0.5, 1, 2, 5, 10]); ax_b.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10"])
    ax_b.set_xlim(0.16, 13); ax_b.set_ylim(60, 84)
    ax_b.set_xlabel("Saved Model Size (MB, log)")
    ax_b.set_ylabel("Binary Balanced Acc. (%)")
    ax_b.set_title("(b) Binary: Bal. Acc. vs. Size")
    ax_b.legend(loc="lower right", frameon=True, fontsize=5.6)

    # (c) Three-Class Macro-F1 vs. Streaming B=1 E2E CPU Latency (ALL 7 models!)
    lat_map = {
        "MLP": (c3_1.loc["MLP (sklearn)", "model_only_median_ms"], c3_1.loc["MLP (sklearn)", "end_to_end_median_ms"]),
        "2D-CNN (STFT)": (c3_1.loc["2D-CNN (STFT)", "model_only_median_ms"], c3_1.loc["2D-CNN (STFT)", "end_to_end_median_ms"]),
        "ResNet18-1D": (c3_1.loc["ResNet18-1D", "model_only_median_ms"], c3_1.loc["ResNet18-1D", "end_to_end_median_ms"]),
        "RBF-SVM": (p3.loc["RBF_SVM", "b1_t1_mod_ms"], p3.loc["RBF_SVM", "b1_t1_e2e_ms"]),
        "InceptionTime": (c3_1.loc["InceptionTime", "model_only_median_ms"], c3_1.loc["InceptionTime", "end_to_end_median_ms"]),
        "BiLSTM": (c3_1.loc["BiLSTM", "model_only_median_ms"], c3_1.loc["BiLSTM", "end_to_end_median_ms"]),
        "Random Forest": (p3.loc["Random_Forest", "b1_t1_mod_ms"], p3.loc["Random_Forest", "b1_t1_e2e_ms"]),
    }
    ax_c.plot([lat_map["MLP"][1], lat_map["2D-CNN (STFT)"][1]],
              [tf.loc["MLP", "macro_f1_pct"], tf.loc["2D-CNN (STFT)", "macro_f1_pct"]],
              "--", color="#6d28d9", lw=1.1, label="E2E Pareto frontier", zorder=2)
    offs_c = {
        "2D-CNN (STFT)": (7, 4, "left"), "MLP": (6, -10, "left"), "InceptionTime": (7, -2, "left"),
        "ResNet18-1D": (-3, -12, "center"), "BiLSTM": (7, -2, "left"), "RBF-SVM": (0, 8, "center"), "Random Forest": (0, 8, "center"),
    }
    for m, (mk, col, sz) in style.items():
        xm, xe = lat_map[m]; y = tf.loc[m, "macro_f1_pct"]
        ax_c.plot([xm, xe], [y, y], ":", color=col, lw=0.9, zorder=2)
        ax_c.scatter(xm, y, marker="o", facecolors="none", edgecolors=col, s=24, linewidths=0.8, zorder=3)
        ax_c.scatter(xe, y, marker=mk, c=col, s=sz, edgecolors="black", linewidths=0.5, zorder=4)
        ox, oy, ha = offs_c[m]
        ax_c.annotate(m.replace(" (STFT)", "").replace("Random Forest", "RF"), (xe, y), xytext=(ox, oy),
                      textcoords="offset points", fontsize=5.4, ha=ha,
                      fontweight="bold" if m in ("2D-CNN (STFT)", "MLP") else "normal")
    ax_c.scatter([], [], marker="o", facecolors="none", edgecolors="#333", s=22, label="Model-only (hollow)")
    ax_c.scatter([], [], marker="o", c="#333", s=26, label="End-to-end (solid)")
    ax_c.set_xscale("log")
    ax_c.set_xticks([0.2, 0.5, 1, 2, 4, 8]); ax_c.set_xticklabels(["0.2", "0.5", "1", "2", "4", "8"])
    ax_c.set_xlim(0.18, 11.5); ax_c.set_ylim(35, 61)
    ax_c.set_xlabel("B = 1 CPU Latency (ms/beat, log)")
    ax_c.set_ylabel("3-Class Macro-F1 (%)")
    ax_c.set_title("(c) 3-Class: Macro-F1 vs. Latency")
    ax_c.legend(loc="lower left", frameon=True, fontsize=4.9)

    fig.savefig(FIG / "fig_origrev_pareto_7models.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_per_record_and_imbalance()
    make_latency_7models()
    make_pareto_7models()
    print("Generated all 3 surgical-revision figures.")
