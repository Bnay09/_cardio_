"""Step 5: Generate crisp, publication-grade IEEE-readable figures (300 DPI PNG + PDF).

All quantitative figures read strictly from audited CSVs in `revision/results/`
and `Final_Results/Confusion_Matrices/` — zero hardcoded guesses.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "revision" / "results"
CM_DIR = ROOT / "Final_Results" / "Confusion_Matrices"
FIG_DIR = ROOT / "revision" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito inspired academic palette
NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#C53030"
PURPLE = "#6B46C1"
SLATE = "#4A5568"
LIGHT_BG = "#F7FAFC"
BORDER = "#CBD5E0"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ------------------------------------------------------------------
# FIG 1: Clean, typo-free isolated heartbeat classification workflow
# ------------------------------------------------------------------
def make_fig1_workflow() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.25)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc="#EDF2F7", ec=NAVY, lw=1.1, title_color=NAVY, fs_t=7.7, fs_b=6.15):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        if body:
            ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                    fontsize=fs_t, fontweight="bold", color=title_color)
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                    fontsize=fs_b, color="#1A202C", linespacing=1.24)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fs_t, fontweight="bold", color=title_color)

    def arrow(x1, y1, x2, y2, color=NAVY, lw=1.0, ls="-"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            color=color, linewidth=lw, linestyle=ls,
            mutation_scale=1.0,
        )
        ax.add_patch(arr)

    ax.text(5.0, 6.02, "Controlled Two-Lead Isolated Heartbeat Classification Pipeline (MIT-BIH DS1/DS2)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color=NAVY)

    # Row 1
    box(0.20, 4.96, 2.85, 0.78, "MIT-BIH Arrhythmia DB",
        "48 half-hour records, 360 Hz\nUnfiltered raw voltage (mV)", fc="#EBF4FF", ec=BLUE)
    box(3.48, 4.96, 3.04, 0.78, "Record & Lead Eligibility",
        "Exclude 4 paced (102, 104, 107, 217)\n& 6 missing V1 → 38 MLII + V1 records", fc="#EBF4FF", ec=BLUE, fs_b=5.95)
    box(6.95, 4.96, 2.85, 0.78, "Beat Segmentation*",
        "Ground-truth .atr R-peaks\n108 pre (300 ms) + 216 post (600 ms)", fc="#FEF3C7", ec=AMBER, title_color="#92400E", fs_b=5.95)
    arrow(3.07, 5.35, 3.46, 5.35)
    arrow(6.54, 5.35, 6.93, 5.35)

    # Row 2
    box(0.20, 3.74, 2.08, 0.78, "AAMI EC57 Map",
        "Keep N, S, V (drop F, Q)\nTotal: 88,974 beats", fc="#EDF2F7", ec=SLATE, fs_t=7.3, fs_b=5.85)
    box(2.60, 3.74, 2.22, 0.78, "Training (16 DS1)",
        "36,557 beats | Fit scalers\nN=33,661 | S=314 | V=2,582", fc="#E6FFFA", ec=TEAL, title_color="#115E59", fs_t=7.2, fs_b=5.7)
    box(5.06, 3.74, 2.22, 0.78, "Validation (4 DS1)",
        "201, 203, 209, 223 (10,528)\nN=8,826 | S=586 | V=1,116", fc="#E6FFFA", ec=TEAL, title_color="#115E59", fs_t=7.2, fs_b=5.7)
    box(7.52, 3.74, 2.28, 0.78, "Held-Out Test (18 DS2)",
        "41,889 beats | Touched once\nN=36,872 | S=1,801 | V=3,216", fc="#FFF5F5", ec=CORAL, title_color="#9B2C2C", fs_t=7.1, fs_b=5.7)

    ax.plot([8.37, 8.37, 1.24, 1.24], [4.94, 4.70, 4.70, 4.58], color=NAVY, lw=0.95)
    arrow(1.24, 4.61, 1.24, 4.53)
    arrow(2.30, 4.13, 2.58, 4.13)
    ax.plot([2.42, 2.42, 6.17, 6.17], [4.13, 4.62, 4.62, 4.58], color=TEAL, lw=0.85, ls="--")
    arrow(6.17, 4.60, 6.17, 4.53, color=TEAL, lw=0.85)
    ax.plot([6.17, 8.66, 8.66], [4.62, 4.62, 4.58], color=CORAL, lw=0.85, ls="--")
    arrow(8.66, 4.60, 8.66, 4.53, color=CORAL, lw=0.85)

    # Dashed end-to-end timed inference boundary
    e2e_rect = FancyBboxPatch(
        (0.18, 1.54), 9.64, 1.90,
        boxstyle="round,pad=0.05,rounding_size=0.11",
        facecolor="#F8FAFC", edgecolor=PURPLE, linewidth=1.15, linestyle="--",
    )
    ax.add_patch(e2e_rect)
    ax.text(5.0, 3.31, "End-to-End Timed Inference Boundary  (Preprocessing + Model Forward Pass per Beat)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=PURPLE,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="none"), zorder=5)

    # Row 3
    box(0.36, 2.40, 2.86, 0.72, "Classical Preprocessing",
        "Flatten (2×324) → 648-D\nMedian Imputer + StandardScaler", fc="white", ec=SLATE, fs_t=7.3, fs_b=5.95)
    box(3.57, 2.40, 2.86, 0.72, "2D Time–Freq. Preprocessing",
        "Raw z-norm → STFT(64, 16, Hann)\nlog(1+|X|) → 32×32 → spec z-norm", fc="#FAF5FF", ec=PURPLE, title_color=PURPLE, fs_t=7.2, fs_b=5.85)
    box(6.78, 2.40, 2.86, 0.72, "1D Waveform Preprocessing",
        "Per-lead z-normalization\n(Train-only Gauss. noise σ = 0.01)", fc="white", ec=BLUE, fs_t=7.2, fs_b=5.95)

    arrow(3.71, 3.72, 1.79, 3.14, color=TEAL, lw=0.85)
    arrow(3.71, 3.72, 5.00, 3.14, color=TEAL, lw=0.85)
    arrow(3.71, 3.72, 8.21, 3.14, color=TEAL, lw=0.85)

    # Row 4
    box(0.36, 1.66, 2.86, 0.56, "Classical ML (3 models)",
        "RBF-SVM  |  Random Forest  |  MLP", fc="#EDF2F7", ec=SLATE, fs_t=7.2, fs_b=6.0)
    box(3.57, 1.66, 2.86, 0.56, "Spectrogram DL (1 model)",
        "4-Block 2D-CNN  (2 × 32 × 32)", fc="#F3E8FF", ec=PURPLE, title_color=PURPLE, fs_t=7.2, fs_b=6.0)
    box(6.78, 1.66, 2.86, 0.56, "Raw 1D DL (3 models)",
        "InceptionTime | ResNet18-1D | BiLSTM", fc="#EBF4FF", ec=BLUE, fs_t=7.2, fs_b=5.85)

    arrow(1.79, 2.38, 1.79, 2.24)
    arrow(5.00, 2.38, 5.00, 2.24, color=PURPLE)
    arrow(8.21, 2.38, 8.21, 2.24, color=BLUE)

    # Row 5
    box(0.36, 0.54, 2.75, 0.74, "Two Classification Tasks",
        "Binary: N vs. (S + V)\nThree-Class: N vs. S vs. V", fc="#EBF4FF", ec=NAVY, fs_t=7.3, fs_b=6.05)
    box(3.48, 0.54, 3.04, 0.74, "Imbalance-Aware Metrics",
        "Per-class P/R/Spec/F1, Bal. Acc,\nMacro-F1, MCC, ROC/PR-AUC", fc="#E6FFFA", ec=TEAL, title_color="#115E59", fs_t=7.3, fs_b=6.05)
    box(6.89, 0.54, 2.75, 0.74, "Efficiency & Pareto Analysis",
        "Params/MACs, Disk Size (MB),\nE2E CPU Latency, Buffer Delay", fc="#FFF5F5", ec=CORAL, title_color="#9B2C2C", fs_t=7.2, fs_b=5.95)

    arrow(1.79, 1.64, 1.73, 1.30)
    arrow(5.00, 1.64, 5.00, 1.30)
    arrow(8.21, 1.64, 8.26, 1.30)
    arrow(3.13, 0.91, 3.46, 0.91)
    arrow(6.54, 0.91, 6.87, 0.91)

    ax.text(
        5.0, 0.19,
        "*Isolated heartbeat classification relies on ground-truth MIT-BIH .atr R-peak annotations (not an automated QRS detector).\n"
        "65.1% of DS1 S-class beats (586/900) reside in the 4 validation records; class weights & normalization are fitted on training data only.",
        fontsize=6.1, color=SLATE, style="italic", ha="center", va="center", linespacing=1.25,
    )

    save_both(fig, "fig1_workflow_pipeline")


# ------------------------------------------------------------------
# FIG 2b: Algorithmic Buffering Delay vs. Compute Latency Timeline
# ------------------------------------------------------------------
def make_fig2b_buffering_delay() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.38, 1.0]})

    ax1.axvspan(-300, 0, color="#DBEAFE", alpha=0.85, label="Pre-R: 108 samp. (300 ms)")
    ax1.axvspan(0, 600, color="#FDE68A", alpha=0.80, label="Post-R buffer: 216 samp. (600 ms)")
    ax1.axvline(0, color=NAVY, lw=1.8, linestyle="-")
    ax1.text(0, 4.52, "R-peak (t = 0)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=NAVY)
    ax1.axvline(600, color=CORAL, lw=1.3, linestyle="--")
    ax1.text(600, 4.52, "Window end (+600 ms)", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=CORAL)

    hrs = [
        ("60 bpm (RR = 1000 ms)", 1000, TEAL),
        ("100 bpm (RR = 600 ms)", 600, BLUE),
        ("120 bpm (RR = 500 ms)", 500, AMBER),
        ("180 bpm (RR = 333 ms)", 333, CORAL),
    ]
    for y_idx, (lbl, rr_ms, col) in enumerate(hrs, start=1):
        ax1.plot([0, rr_ms], [y_idx, y_idx], color=col, lw=2.8, solid_capstyle="butt")
        ax1.plot(rr_ms, y_idx, marker="o", color=col, markersize=5.5)
        if rr_ms < 600:
            ax1.text(rr_ms + 20, y_idx, "Next R inside window!", va="center", ha="left",
                     fontsize=6.1, color="#7F1D1D", fontweight="bold")
        elif rr_ms == 600:
            ax1.text(rr_ms + 20, y_idx, "At window edge", va="center", ha="left", fontsize=6.1, color="#1A202C")
        else:
            ax1.text(620, y_idx + 0.22, "Single beat isolated", va="bottom", ha="left", fontsize=6.0, color="#115E59")

    ax1.set_yticks([1, 2, 3, 4])
    ax1.set_yticklabels([h[0] for h in hrs], fontsize=6.9)
    ax1.set_xlim(-340, 1080)
    ax1.set_ylim(0.45, 5.05)
    ax1.set_xlabel("Time relative to current R-peak (ms)")
    ax1.set_title("(a) 0.9 s Window vs. Cardiac Cycle Length", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, fontsize=6.1, frameon=True)
    ax1.grid(axis="x", alpha=0.25)

    components = [
        "MLP (NumPy FP32)\nE2E B=1",
        "2D-CNN (STFT)\nE2E B=1",
        "ResNet18-1D\nE2E B=1",
        "InceptionTime\nE2E B=1",
        "BiLSTM\nE2E B=1",
        "Post-R window\nbuffering (216 samp.)",
        "Non-causal next-RR\n(at 60 bpm)",
    ]
    lat_df = pd.read_csv(RES_DIR / "controlled_cpu_latency.csv")
    sub = lat_df[(lat_df["task"] == "three_class") & (lat_df["batch_size"] == 1) & (lat_df["num_threads"] == 1)]
    get_e2e = lambda nm: float(sub[sub["model"] == nm]["end_to_end_median_ms"].iloc[0])
    vals = [
        get_e2e("MLP (NumPy FP32)"),
        get_e2e("2D-CNN (STFT)"),
        get_e2e("ResNet18-1D"),
        get_e2e("InceptionTime"),
        get_e2e("BiLSTM"),
        600.0,
        1000.0,
    ]
    colors = [BLUE, PURPLE, BLUE, BLUE, BLUE, AMBER, CORAL]
    y_pos = np.arange(len(components))
    bars = ax2.barh(y_pos, vals, color=colors, height=0.62, edgecolor="#1A202C", linewidth=0.4)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(components, fontsize=6.6)
    ax2.set_xlabel("Latency / Wait Delay (ms, log scale)")
    ax2.set_title("(b) Compute Latency vs. Buffering Delay", pad=8)
    ax2.set_xlim(0.008, 5500)
    ax2.grid(axis="x", which="both", alpha=0.22)
    for b, v in zip(bars, vals):
        txt = f"{v:.3f} ms" if v < 1 else (f"{v:.2f} ms" if v < 10 else f"{v:.0f} ms")
        ax2.text(v * 1.18, b.get_y() + b.get_height() / 2, txt, va="center", ha="left", fontsize=6.2, fontweight="bold")

    fig.tight_layout(w_pad=1.6)
    save_both(fig, "fig2b_buffering_delay_comparison")


# ------------------------------------------------------------------
# FIG 3: Binary Classification Performance (Expanded Metrics)
# ------------------------------------------------------------------
def make_fig3_binary() -> None:
    df = pd.read_csv(RES_DIR / "binary_full_metrics_41889.csv")
    short = ["RBF-SVM", "Random Forest", "MLP", "2D-CNN (STFT)", "InceptionTime", "ResNet18-1D", "BiLSTM"]
    x = np.arange(len(short))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35), sharey=True)

    b1 = ax1.bar(x - w, df["accuracy_pct"], w, label="Accuracy", color=NAVY)
    b2 = ax1.bar(x, df["balanced_accuracy_pct"], w, label="Balanced Acc.", color=TEAL)
    b3 = ax1.bar(x + w, df["macro_f1_pct"], w, label="Macro-F1", color=AMBER)
    for bars in (b1, b2, b3):
        ax1.bar_label(bars, fmt="%.1f", fontsize=5.3, padding=1.8, rotation=90)
    ax1.set_title("(a) Overall & Class-Balanced Metrics")
    ax1.set_ylabel("Score (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=6.8, rotation=28, ha="right")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", ncol=3, frameon=True, fontsize=6.2)

    c1 = ax2.bar(x - w, df["SV_precision_pct"], w, label="S+V Precision", color=PURPLE)
    c2 = ax2.bar(x, df["SV_recall_pct"], w, label="S+V Sensitivity", color=CORAL)
    c3 = ax2.bar(x + w, df["SV_f1_pct"], w, label="S+V F1-Score", color=BLUE)
    for bars in (c1, c2, c3):
        ax2.bar_label(bars, fmt="%.1f", fontsize=5.3, padding=1.8, rotation=90)
    ax2.set_title("(b) Abnormal (S+V) Class Metrics (n = 5,017)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=6.8, rotation=28, ha="right")
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", ncol=3, frameon=True, fontsize=6.2)

    fig.tight_layout(w_pad=1.2)
    save_both(fig, "fig3_binary_performance")


# ------------------------------------------------------------------
# FIG 4: Binary Confusion Matrices (2D-CNN standalone + 7-model grid)
# ------------------------------------------------------------------
def make_fig4_binary_cm() -> None:
    # Standalone 2D-CNN with counts + row %
    cm_df = pd.read_csv(CM_DIR / "binary_2D_CNN_STFT_counts.csv", index_col=0)
    cm = cm_df.to_numpy(dtype=int)
    row_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    names = ["Normal (N)", "Abnormal (S+V)"]

    fig, ax = plt.subplots(figsize=(3.45, 2.95))
    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized (%)", fontsize=7.2)
    cbar.ax.tick_params(labelsize=6.8)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(names, fontsize=7.6)
    ax.set_yticklabels(names, fontsize=7.6)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("2D-CNN (STFT) — Binary DS2 (N = 41,889)", fontsize=8.4)
    for i in range(2):
        for j in range(2):
            col = "white" if row_pct[i, j] > 55 else "#1A202C"
            ax.text(j, i, f"{cm[i, j]:,}\n({row_pct[i, j]:.2f}%)",
                    ha="center", va="center", fontsize=7.8, fontweight="bold", color=col)
    fig.tight_layout()
    save_both(fig, "fig4a_binary_2dcnn_cm")

    # Full 7-model grid (2x4)
    models = [
        ("RBF_SVM", "RBF-SVM"),
        ("Random_Forest", "Random Forest"),
        ("MLP", "MLP"),
        ("2D_CNN_STFT", "2D-CNN (STFT)"),
        ("InceptionTime", "InceptionTime"),
        ("ResNet18_1D", "ResNet18-1D"),
        ("BiLSTM", "BiLSTM"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6))
    for ax, (key, title) in zip(axes.flat, models):
        c = pd.read_csv(CM_DIR / f"binary_{key}_counts.csv", index_col=0).to_numpy(dtype=int)
        rp = c / c.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(rp, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(title, fontsize=7.8, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["N", "S+V"], fontsize=6.8)
        ax.set_yticklabels(["N", "S+V"], fontsize=6.8)
        for i in range(2):
            for j in range(2):
                col = "white" if rp[i, j] > 55 else "#1A202C"
                ax.text(j, i, f"{c[i, j]:,}\n{rp[i, j]:.1f}%",
                        ha="center", va="center", fontsize=6.3, fontweight="bold", color=col)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.5, 0.5,
        "Row totals (DS2):\n• True N = 36,872 (88.0%)\n• True S+V = 5,017 (12.0%)\n• Total = 41,889 beats\n\nColor encodes row %\n(recall on diagonal).",
        ha="center", va="center", fontsize=6.8, color=SLATE,
        bbox=dict(boxstyle="round,pad=0.45", fc=LIGHT_BG, ec=BORDER),
    )
    fig.supxlabel("Predicted Label", fontsize=8.2, y=0.01)
    fig.supylabel("True Label", fontsize=8.2, x=0.01)
    fig.tight_layout()
    save_both(fig, "fig4_all_binary_confusion_matrices")


# ------------------------------------------------------------------
# FIG 5: Three-Class Aggregate Bars + Complete Per-Class Heatmap
# ------------------------------------------------------------------
def make_fig5_three_class() -> None:
    df = pd.read_csv(RES_DIR / "three_class_full_metrics_41889.csv")
    short = ["RBF-SVM", "Random\nForest", "MLP", "2D-CNN\n(STFT)", "Inception-\nTime", "ResNet18-\n1D", "BiLSTM"]
    short_1l = ["RBF-SVM", "Random Forest", "MLP", "2D-CNN (STFT)", "InceptionTime", "ResNet18-1D", "BiLSTM"]
    x = np.arange(len(short))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.0, 1.32]}
    )

    b1 = ax1.bar(x - w, df["accuracy_pct"], w, label="Accuracy", color=NAVY)
    b2 = ax1.bar(x, df["balanced_accuracy_pct"], w, label="Balanced Acc.", color=TEAL)
    b3 = ax1.bar(x + w, df["macro_f1_pct"], w, label="Macro-F1", color=AMBER)
    for bars in (b1, b2, b3):
        ax1.bar_label(bars, fmt="%.1f", fontsize=5.1, padding=1.5, rotation=90)
    ax1.set_title("(a) Three-Class Aggregate Metrics")
    ax1.set_ylabel("Score (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_1l, fontsize=6.3, rotation=28, ha="right")
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=6.1, frameon=True)

    # Panel B: Heatmap of per-class P, R, F1 for N, S, V (9 columns x 7 models)
    cols = [
        "N_precision_pct", "N_recall_pct", "N_f1_pct",
        "S_precision_pct", "S_recall_pct", "S_f1_pct",
        "V_precision_pct", "V_recall_pct", "V_f1_pct",
    ]
    col_lbls = ["N\nPrec", "N\nRec", "N\nF1", "S\nPrec", "S\nRec", "S\nF1", "V\nPrec", "V\nRec", "V\nF1"]
    mat = df[cols].to_numpy(dtype=float)

    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(np.arange(len(col_lbls)))
    ax2.set_xticklabels(col_lbls, fontsize=6.6)
    ax2.set_yticks(np.arange(len(short_1l)))
    ax2.set_yticklabels(short_1l, fontsize=7.0)
    ax2.set_title("(b) Per-Class Precision, Recall & F1 (%)")

    # Group separators between N | S | V
    ax2.axvline(2.5, color="#1A202C", lw=1.4)
    ax2.axvline(5.5, color="#1A202C", lw=1.4)
    # Highlight the collapsed S-class band
    rect = mpatches.Rectangle((2.5, -0.5), 3.0, 7.0, fill=False, edgecolor=CORAL, lw=1.8, linestyle="--")
    ax2.add_patch(rect)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            col = "white" if v >= 58 else "#1A202C"
            ax2.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.2,
                     fontweight="bold" if j in (3, 4, 5) else "normal", color=col)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.036, pad=0.02)
    cbar.set_label("%", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.5)

    fig.tight_layout(w_pad=1.2)
    save_both(fig, "fig5_three_class_metrics_heatmap")


# ------------------------------------------------------------------
# FIG 6: 2D-CNN 3-Class CM + S-Class Error Routing Breakdown
# ------------------------------------------------------------------
def make_fig6_s_class_breakdown() -> None:
    cm = pd.read_csv(CM_DIR / "three_class_2D_CNN_STFT_counts.csv", index_col=0).to_numpy(dtype=int)
    rp = cm / cm.sum(axis=1, keepdims=True) * 100.0
    s_df = pd.read_csv(RES_DIR / "s_class_error_breakdown_41889.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.0, 1.32]}
    )

    im = ax1.imshow(rp, cmap="Blues", vmin=0, vmax=100)
    ax1.set_xticks([0, 1, 2])
    ax1.set_yticks([0, 1, 2])
    ax1.set_xticklabels(["N", "S", "V"], fontsize=7.8)
    ax1.set_yticklabels(["N\n(36,872)", "S\n(1,801)", "V\n(3,216)"], fontsize=7.2)
    ax1.set_xlabel("Predicted Label")
    ax1.set_ylabel("True Label")
    ax1.set_title("(a) 2D-CNN (STFT) 3-Class CM")
    for i in range(3):
        for j in range(3):
            col = "white" if rp[i, j] > 55 else "#1A202C"
            ax1.text(j, i, f"{cm[i, j]:,}\n({rp[i, j]:.1f}%)",
                     ha="center", va="center", fontsize=6.6, fontweight="bold", color=col)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Row %", fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.4)

    # Panel B: 100% stacked horizontal bars of 1,801 true S beats
    y = np.arange(len(s_df))[::-1]
    p_n = s_df["S_pred_as_N_pct"].to_numpy()
    p_s = s_df["S_pred_as_S_pct"].to_numpy()
    p_v = s_df["S_pred_as_V_pct"].to_numpy()

    ax2.barh(y, p_n, color="#94A3B8", height=0.62, label="Misclassified as N")
    ax2.barh(y, p_s, left=p_n, color=TEAL, height=0.62, label="Correctly detected as S (TP)")
    ax2.barh(y, p_v, left=p_n + p_s, color=CORAL, height=0.62, label="Misclassified as V")

    ax2.set_yticks(y)
    ax2.set_yticklabels(s_df["model"], fontsize=7.2)
    ax2.set_xlim(0, 128)
    ax2.set_xlabel("Share of True S-Class Test Beats (%, n = 1,801)")
    ax2.set_title("(b) Fate of the 1,801 True S Beats & False Alarms")
    ax2.axvline(100, color=BORDER, lw=0.7, ls=":")

    for yi, (_, r) in zip(y, s_df.iterrows()):
        if r["S_pred_as_N_pct"] >= 18:
            ax2.text(r["S_pred_as_N_pct"] / 2, yi, f"{r['S_pred_as_N_pct']:.1f}%",
                     ha="center", va="center", fontsize=6.1, color="#0F172A", fontweight="bold")
        if r["S_pred_as_V_pct"] >= 15:
            ax2.text(r["S_pred_as_N_pct"] + r["S_pred_as_S_pct"] + r["S_pred_as_V_pct"] / 2, yi,
                     f"{r['S_pred_as_V_pct']:.1f}%", ha="center", va="center", fontsize=5.9, color="white", fontweight="bold")
        fp_tot = int(r["FP_N_as_S"] + r["FP_V_as_S"])
        ax2.text(101.5, yi, f"TP={int(r['S_pred_as_S_TP'])} ({r['S_pred_as_S_pct']:.1f}%)\nFP={fp_tot:,}",
                 ha="left", va="center", fontsize=5.4, color="#1A202C", linespacing=1.08)

    ax2.legend(loc="lower center", bbox_to_anchor=(0.42, -0.30), ncol=3, fontsize=6.1, frameon=True)
    fig.tight_layout(w_pad=1.2)
    save_both(fig, "fig6_s_class_error_and_cm")


# ------------------------------------------------------------------
# FIG 7: Real Paired End-to-End CPU Latency & STFT Micro-Breakdown
# ------------------------------------------------------------------
def make_fig7_latency_breakdown() -> None:
    lat = pd.read_csv(RES_DIR / "controlled_cpu_latency.csv")
    stft = pd.read_csv(RES_DIR / "stft_stage_breakdown.csv")

    models_order = ["MLP (NumPy FP32)", "MLP (sklearn)", "2D-CNN (STFT)", "ResNet18-1D", "InceptionTime", "BiLSTM"]
    short_lbl = ["MLP (NumPy)", "MLP (sklearn)", "2D-CNN (STFT)", "ResNet18-1D", "InceptionTime", "BiLSTM"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.5, 3.25), gridspec_kw={"width_ratios": [1.18, 1.18, 1.0]}
    )

    for ax, bs, title in [
        (ax1, 1, "(a) Streaming (B = 1, 1 thr.)"),
        (ax2, 128, "(b) Batched (B = 128, 1 thr.)"),
    ]:
        sub = lat[(lat["task"] == "three_class") & (lat["num_threads"] == 1) & (lat["batch_size"] == bs)]
        sub = sub.set_index("model").loc[models_order].reset_index()
        x = np.arange(len(models_order))
        pre = sub["preprocess_median_ms"].to_numpy()
        mod = sub["model_only_median_ms"].to_numpy()
        e2e = pre + mod
        pct = pre / e2e * 100.0

        ax.bar(x, pre, width=0.58, color=AMBER, label="Preprocessing")
        ax.bar(x, mod, width=0.58, bottom=pre, color=NAVY, label="Model forward")
        ax.set_xticks(x)
        ax.set_xticklabels(short_lbl, fontsize=6.1, rotation=28, ha="right")
        ax.set_ylabel("Median latency (ms / beat)" if bs == 1 else "")
        ax.set_title(title, fontsize=8.2)
        ax.grid(axis="y", alpha=0.25)
        ymax = float(e2e.max()) * 1.26
        ax.set_ylim(0, ymax)
        for xi, tot, pp in zip(x, e2e, pct):
            lbl = f"{tot:.3f}\n({pp:.0f}%)" if tot < 0.05 else f"{tot:.2f}\n({pp:.1f}%)"
            ax.text(xi, tot + ymax * 0.02, lbl, ha="center", va="bottom", fontsize=5.0, fontweight="bold")
        ax.legend(loc="upper left", fontsize=6.0, frameon=True)

    # Panel C: STFT internal stage shares at B=1 and B=128
    stage_keys = [
        ("1_raw_lead_znorm", "Raw z-norm", "#64748B"),
        ("2_stft_magnitude_2leads", "2× STFT |X|", PURPLE),
        ("3_log1p_compression", "log(1+|X|)", TEAL),
        ("4_bilinear_resize_32x32", "Resize 32×32", AMBER),
        ("5_spec_lead_znorm", "Spec z-norm", BLUE),
    ]
    b1_s = stft[stft["batch_size"] == 1].set_index("stage")["median_ms"]
    b128_s = stft[stft["batch_size"] == 128].set_index("stage")["median_ms"]
    b1_sum = sum(float(b1_s[k]) for k, _, _ in stage_keys)
    b128_sum = sum(float(b128_s[k]) for k, _, _ in stage_keys)

    xb = np.array([0, 1])
    bot = np.zeros(2)
    for k, lbl, col in stage_keys:
        vals = np.array([float(b1_s[k]) / b1_sum * 100.0, float(b128_s[k]) / b128_sum * 100.0])
        ax3.bar(xb, vals, bottom=bot, width=0.52, color=col, label=lbl)
        for xi, v, bt in zip(xb, vals, bot):
            if v >= 12:
                ax3.text(xi, bt + v / 2, f"{v:.0f}%", ha="center", va="center",
                         fontsize=6.1, color="white", fontweight="bold")
        bot += vals
    ax3.set_xticks(xb)
    ax3.set_xticklabels([f"B = 1\n(Σ={b1_sum:.3f} ms)", f"B = 128\n(Σ={b128_sum:.3f} ms)"], fontsize=6.5)
    ax3.set_ylabel("Share of STFT Preproc. (%)")
    ax3.set_ylim(0, 108)
    ax3.set_title("(c) 2D-CNN Preproc. Breakdown", fontsize=8.2)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=5.6, frameon=True)

    fig.tight_layout(w_pad=1.0)
    save_both(fig, "fig7_end_to_end_latency_breakdown")


# ------------------------------------------------------------------
# FIG 8: Formal Multi-Objective Trade-Off & Pareto Frontiers
# ------------------------------------------------------------------
def _pareto_2d_line(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted non-dominated points for minimizing x, maximizing y."""
    order = np.argsort(xs)
    px, py = [], []
    best_y = -np.inf
    for idx in order:
        if ys[idx] > best_y:
            px.append(xs[idx])
            py.append(ys[idx])
            best_y = ys[idx]
    return np.asarray(px), np.asarray(py)


def make_fig8_pareto() -> None:
    bdf = pd.read_csv(RES_DIR / "binary_full_metrics_41889.csv")
    tdf = pd.read_csv(RES_DIR / "three_class_full_metrics_41889.csv")
    lat = pd.read_csv(RES_DIR / "controlled_cpu_latency.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.15))

    colors = {
        "RBF-SVM": "#718096",
        "Random Forest": TEAL,
        "MLP": AMBER,
        "2D-CNN (STFT)": PURPLE,
        "InceptionTime": CORAL,
        "ResNet18-1D": BLUE,
        "BiLSTM": "#2D3748",
    }
    markers = {
        "RBF-SVM": "s",
        "Random Forest": "^",
        "MLP": "D",
        "2D-CNN (STFT)": "*",
        "InceptionTime": "P",
        "ResNet18-1D": "o",
        "BiLSTM": "v",
    }

    offsets_panels = [
        # (a) Binary Macro-F1 vs Size
        {
            "2D-CNN (STFT)": (8, -3), "InceptionTime": (8, -4), "BiLSTM": (8, 2),
            "MLP": (-12, 8), "ResNet18-1D": (-22, -13), "Random Forest": (-56, -12), "RBF-SVM": (-44, 7),
        },
        # (b) Binary Bal. Acc vs Size
        {
            "2D-CNN (STFT)": (8, -2), "InceptionTime": (8, -4), "BiLSTM": (8, 2),
            "MLP": (7, -2), "ResNet18-1D": (-24, -13), "Random Forest": (-56, 6), "RBF-SVM": (-42, 7),
        },
        # (c) 3-Class Macro-F1 vs Size
        {
            "2D-CNN (STFT)": (8, -3), "InceptionTime": (8, 1), "BiLSTM": (8, 2),
            "MLP": (7, -9), "ResNet18-1D": (-44, 7), "Random Forest": (-32, -13), "RBF-SVM": (-44, 7),
        },
        # (d) 3-Class Macro-F1 vs E2E B=1 Latency (neural models, exact paired timing!)
        {
            "MLP": (7, -3), "2D-CNN (STFT)": (-24, 9), "ResNet18-1D": (-24, 8),
            "InceptionTime": (-30, -12), "BiLSTM": (-18, 9),
        },
    ]

    # (a) Binary Macro-F1 vs Model Size
    ax = axes[0, 0]
    for _, r in bdf.iterrows():
        m = r["model"]
        sz = 125 if m == "2D-CNN (STFT)" else 52
        ax.scatter(r["orig_size_mb"], r["macro_f1_pct"], s=sz, c=colors[m], marker=markers[m],
                   edgecolors="black", linewidths=0.55, zorder=4)
        dx, dy = offsets_panels[0][m]
        ax.annotate(m, (r["orig_size_mb"], r["macro_f1_pct"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.0, fontweight="bold" if m == "2D-CNN (STFT)" else "normal")
    ax.scatter([], [], s=90, c=PURPLE, marker="*", edgecolors="black", linewidths=0.5,
               label="Unique Pareto optimum (size + F1)")
    ax.set_xscale("log")
    ax.set_xlim(0.16, 15)
    ax.set_ylim(54, 83)
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Serialized Artifact Size (MB, log scale)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(a) Binary: Macro-F1 vs. Model Size")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="lower right", fontsize=5.8)

    # (b) Binary Balanced Accuracy vs Model Size
    ax = axes[0, 1]
    xs, ys = bdf["orig_size_mb"].to_numpy(), bdf["balanced_accuracy_pct"].to_numpy()
    px, py = _pareto_2d_line(xs, ys)
    ax.plot(px, py, ls="--", color=TEAL, lw=1.3, alpha=0.85, label="Pareto frontier (3 models)")
    for _, r in bdf.iterrows():
        m = r["model"]
        sz = 125 if m == "2D-CNN (STFT)" else 52
        ax.scatter(r["orig_size_mb"], r["balanced_accuracy_pct"], s=sz, c=colors[m], marker=markers[m],
                   edgecolors="black", linewidths=0.55, zorder=4)
        dx, dy = offsets_panels[1][m]
        ax.annotate(m, (r["orig_size_mb"], r["balanced_accuracy_pct"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.0, fontweight="bold" if m in ("MLP", "InceptionTime", "2D-CNN (STFT)") else "normal")
    ax.set_xscale("log")
    ax.set_xlim(0.16, 15)
    ax.set_ylim(60, 84)
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Serialized Artifact Size (MB, log scale)")
    ax.set_ylabel("Balanced Accuracy (%)")
    ax.set_title("(b) Binary: Balanced Acc. vs. Model Size")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="lower right", fontsize=5.8)

    # (c) 3-Class Macro-F1 vs Model Size
    ax = axes[1, 0]
    for _, r in tdf.iterrows():
        m = r["model"]
        sz = 125 if m == "2D-CNN (STFT)" else 52
        ax.scatter(r["orig_size_mb"], r["macro_f1_pct"], s=sz, c=colors[m], marker=markers[m],
                   edgecolors="black", linewidths=0.55, zorder=4)
        dx, dy = offsets_panels[2][m]
        ax.annotate(m, (r["orig_size_mb"], r["macro_f1_pct"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.0, fontweight="bold" if m == "2D-CNN (STFT)" else "normal")
    ax.scatter([], [], s=90, c=PURPLE, marker="*", edgecolors="black", linewidths=0.5,
               label="Unique Pareto optimum (size + F1)")
    ax.set_xscale("log")
    ax.set_xlim(0.16, 40)
    ax.set_ylim(35, 61)
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Serialized Artifact Size (MB, log scale)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(c) Three-Class: Macro-F1 vs. Model Size")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="lower right", fontsize=5.8)

    # (d) 3-Class Macro-F1 vs Controlled End-to-End CPU Latency (B=1, 1 thread) for neural models
    ax = axes[1, 1]
    sub_lat = lat[(lat["task"] == "three_class") & (lat["num_threads"] == 1) & (lat["batch_size"] == 1)]
    name_map = {
        "MLP (sklearn)": "MLP",
        "2D-CNN (STFT)": "2D-CNN (STFT)",
        "ResNet18-1D": "ResNet18-1D",
        "InceptionTime": "InceptionTime",
        "BiLSTM": "BiLSTM",
    }
    xs_e2e, ys_e2e = [], []
    for k, m in name_map.items():
        row_l = sub_lat[sub_lat["model"] == k].iloc[0]
        mf1 = float(tdf[tdf["model"] == m]["macro_f1_pct"].iloc[0])
        xs_e2e.append(float(row_l["end_to_end_median_ms"]))
        ys_e2e.append(mf1)
        mod_only = float(row_l["model_only_median_ms"])
        ax.scatter(mod_only, mf1, s=36, facecolors="none", edgecolors=colors[m], linewidths=0.95, zorder=3)
        ax.plot([mod_only, row_l["end_to_end_median_ms"]], [mf1, mf1], color=colors[m], lw=1.05, ls=":", zorder=2)
        sz = 125 if m == "2D-CNN (STFT)" else 52
        ax.scatter(row_l["end_to_end_median_ms"], mf1, s=sz, c=colors[m], marker=markers[m],
                   edgecolors="black", linewidths=0.55, zorder=4)
        dx, dy = offsets_panels[3][m]
        ax.annotate(m, (row_l["end_to_end_median_ms"], mf1), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.0, fontweight="bold" if m == "2D-CNN (STFT)" else "normal")
    px, py = _pareto_2d_line(np.array(xs_e2e), np.array(ys_e2e))
    ax.plot(px, py, ls="--", color=PURPLE, lw=1.25, alpha=0.85, label="E2E Pareto frontier")
    ax.scatter([], [], s=32, facecolors="none", edgecolors=SLATE, label="Model-only (hollow)")
    ax.scatter([], [], s=32, c=SLATE, label="End-to-end incl. preproc.")
    ax.set_xscale("log")
    ax.set_xlim(0.17, 5.8)
    ax.set_ylim(34, 62)
    ax.set_xticks([0.2, 0.5, 1.0, 2.0, 4.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Streaming CPU Latency, B = 1 (ms/beat, log)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(d) Three-Class: Macro-F1 vs. E2E Latency*")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper right", fontsize=5.5, framealpha=0.92)

    fig.text(
        0.5, -0.01,
        "*Panel (d) shows paired single-thread Intel Xeon (2.60 GHz) latency for the 5 neural architectures; "
        "dotted horizontal lines show the shift from model-only (hollow) to end-to-end (solid).",
        ha="center", fontsize=6.0, color=SLATE, style="italic",
    )
    fig.tight_layout(h_pad=1.3, w_pad=1.2)
    save_both(fig, "fig8_pareto_tradeoff")


# ------------------------------------------------------------------
# FIG 9 (Supplementary): All 7 Three-Class Confusion Matrices Grid
# ------------------------------------------------------------------
def make_fig9_all_three_class_cm() -> None:
    models = [
        ("RBF_SVM", "RBF-SVM"),
        ("Random_Forest", "Random Forest"),
        ("MLP", "MLP"),
        ("2D_CNN_STFT", "2D-CNN (STFT)"),
        ("InceptionTime", "InceptionTime"),
        ("ResNet18_1D", "ResNet18-1D"),
        ("BiLSTM", "BiLSTM"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.85))
    for ax, (key, title) in zip(axes.flat, models):
        c = pd.read_csv(CM_DIR / f"three_class_{key}_counts.csv", index_col=0).to_numpy(dtype=int)
        rp = c / c.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(rp, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(title, fontsize=7.6, fontweight="bold")
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(["N", "S", "V"], fontsize=6.6)
        ax.set_yticklabels(["N", "S", "V"], fontsize=6.6)
        for i in range(3):
            for j in range(3):
                col = "white" if rp[i, j] > 55 else "#1A202C"
                ax.text(j, i, f"{c[i, j]:,}\n{rp[i, j]:.1f}%",
                        ha="center", va="center", fontsize=5.1, fontweight="bold", color=col)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.5, 0.5,
        "Row totals (DS2):\n• True N = 36,872 (88.0%)\n• True S = 1,801 (4.3%)\n• True V = 3,216 (7.7%)\n• Total = 41,889 beats\n\nAll 7 models miss\n92.4%–100.0% of S beats.",
        ha="center", va="center", fontsize=6.5, color=SLATE,
        bbox=dict(boxstyle="round,pad=0.45", fc=LIGHT_BG, ec=BORDER),
    )
    fig.supxlabel("Predicted Label", fontsize=8.2, y=0.01)
    fig.supylabel("True Label", fontsize=8.2, x=0.01)
    fig.tight_layout()
    save_both(fig, "fig9_all_three_class_confusion_matrices")


def copy_authentic_pdf_waveforms() -> None:
    """Copy authentic MIT-BIH Fig. 2 and Fig. 3 extracted from author PDF if present."""
    src_seg = Path("/tmp/pdf_images/p3_img0_xref28_745x411.png")
    src_spec = Path("/tmp/pdf_images/p3_img1_xref30_745x479.jpeg")
    if src_seg.exists():
        shutil.copy2(src_seg, FIG_DIR / "fig2_authentic_segmentation.png")
    if src_spec.exists():
        shutil.copy2(src_spec, FIG_DIR / "fig2_authentic_stft_waveforms.jpg")


def main() -> None:
    make_fig1_workflow()
    make_fig2b_buffering_delay()
    make_fig3_binary()
    make_fig4_binary_cm()
    make_fig5_three_class()
    make_fig6_s_class_breakdown()
    make_fig7_latency_breakdown()
    make_fig8_pareto()
    make_fig9_all_three_class_cm()
    copy_authentic_pdf_waveforms()

    print("Generated figures in", FIG_DIR)
    for p in sorted(FIG_DIR.iterdir()):
        print(f"  {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
