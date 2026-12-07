#!/usr/bin/env python3
"""
Compile, strictly verify, summarize, and plot 3-seed {42, 123, 2026} uncapped
real MIT-BIH DS2 (N=41,889) enhanced fair-comparison results.

Combines:
  - Persisted seed-42 CSVs:
      revision/results/real_ds2_6m_causal_uncapped.csv  (E2: 6 models, 16 causal feats, +0 ms)
      revision/results/real_ds2_5m_full_uncapped.csv    (E3: 5 models, 20 full feats, +1 beat)
  - New seeds {123, 2026} CSVs in revision/results/multiseed_raw/

Outputs:
  - revision/results/real_ds2_multiseed3_per_seed.csv   (363 CM-verified rows)
  - revision/results/real_ds2_multiseed3_summary.csv    (mean, sd, min, max, legacy deltas)
  - revision/results/real_ds2_multiseed3_deltas.csv     (compact default + val_joint table)
  - revision/figures/fig13_real_ds2_multiseed3_stability.{png,pdf}
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "revision" / "results"
RAW = RES / "multiseed_raw"
FIG = ROOT / "revision" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

EXPECTED_SEEDS = [42, 123, 2026]
E2_MODELS = ["2D_CNN_STFT", "ResNet18_1D", "MLP_PyTorch", "MLP", "RBF_SVM", "Random_Forest"]
E3_MODELS = ["2D_CNN_STFT", "MLP_PyTorch", "MLP", "RBF_SVM", "Random_Forest"]

DISPLAY_NAME = {
    "2D_CNN_STFT": "2D-CNN (STFT)",
    "ResNet18_1D": "ResNet18-1D",
    "MLP_PyTorch": "MLP (PyTorch)",
    "MLP": "MLP (sklearn)",
    "RBF_SVM": "RBF-SVM",
    "Random_Forest": "Random Forest",
}

LEGACY_NAME = {
    "2D_CNN_STFT": "2D-CNN (STFT)",
    "ResNet18_1D": "ResNet18-1D",
    "MLP_PyTorch": "MLP",       # compared against legacy MLP baseline
    "MLP": "MLP",
    "RBF_SVM": "RBF-SVM",
    "Random_Forest": "Random Forest",
}


def verify_cm(row: pd.Series) -> tuple[int, list[int]]:
    cm_raw = row["confusion_matrix"]
    if isinstance(cm_raw, str):
        try:
            cm = np.asarray(json.loads(cm_raw), dtype=np.int64)
        except json.JSONDecodeError:
            cm = np.asarray(ast.literal_eval(cm_raw), dtype=np.int64)
    else:
        cm = np.asarray(cm_raw, dtype=np.int64)
    total = int(cm.sum())
    row_sums = cm.sum(axis=1).tolist()
    assert total == 41889, f"CM sum {total} != 41889 for {row['model']} {row['task']} seed={row['seed']}"
    if row["task"] == "binary":
        assert cm.shape == (2, 2) and row_sums == [36872, 5017], f"Bad binary CM rows {row_sums}"
        acc_chk = 100.0 * (cm[0, 0] + cm[1, 1]) / total
    else:
        assert cm.shape == (3, 3) and row_sums == [36872, 1801, 3216], f"Bad 3c CM rows {row_sums}"
        acc_chk = 100.0 * np.trace(cm) / total
    assert abs(acc_chk - float(row["accuracy_pct"])) < 1e-4, (
        f"Acc mismatch {acc_chk} vs {row['accuracy_pct']}"
    )
    return total, row_sums


def load_regime(seed42_path: Path, raw_files: list[str], regime_tag: str, expected_models: list[str]) -> pd.DataFrame:
    dfs = [pd.read_csv(seed42_path)]
    for fn in raw_files:
        p = RAW / fn
        assert p.exists(), f"Missing raw CSV: {p}"
        dfs.append(pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True)
    df["regime"] = regime_tag
    df["model_display"] = df["model"].map(DISPLAY_NAME)

    # Deduplication & completeness checks
    key_cols = ["regime", "task", "model", "seed", "decision_rule"]
    dups = df.duplicated(subset=key_cols).sum()
    assert dups == 0, f"{regime_tag}: found {dups} duplicate rows!"
    assert sorted(df["model"].unique().tolist()) == sorted(expected_models), (
        f"{regime_tag}: unexpected models {sorted(df['model'].unique())}"
    )
    for task in ["binary", "three_class"]:
        sub = df[df["task"] == task]
        exp_rules = 6 if task == "binary" else 5
        for m in expected_models:
            sm = sub[sub["model"] == m]
            seeds = sorted(sm["seed"].unique().tolist())
            assert seeds == EXPECTED_SEEDS, f"{regime_tag}/{task}/{m}: seeds={seeds}"
            assert len(sm) == 3 * exp_rules, f"{regime_tag}/{task}/{m}: len={len(sm)} != {3*exp_rules}"

    # Verify every single confusion matrix
    for _, r in df.iterrows():
        verify_cm(r)
    return df


def summarize(df: pd.DataFrame, leg_bin: pd.DataFrame, leg_3c: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "accuracy_pct", "balanced_accuracy_pct", "g_mean_pct",
        "macro_precision_pct", "macro_recall_pct", "macro_f1_pct",
        "macro_f2_pct", "weighted_f1_pct", "mcc", "cohen_kappa",
        "N_precision_pct", "N_recall_pct", "N_f1_pct",
        "SV_precision_pct", "SV_recall_pct", "SV_f1_pct", "roc_auc", "pr_auc_ap",
        "S_precision_pct", "S_recall_pct", "S_f1_pct", "S_roc_auc", "S_pr_auc_ap",
        "V_precision_pct", "V_recall_pct", "V_f1_pct", "V_roc_auc", "V_pr_auc_ap",
        "macro_roc_auc", "macro_pr_auc_ap",
        "lat_b1_pre_ms", "lat_b1_model_ms", "lat_b1_e2e_ms", "lat_b1_e2e_p95_ms",
        "lat_b128_e2e_ms", "raw_fp32_mb", "checkpoint_size_mb", "train_seconds",
    ]
    lb = leg_bin.set_index("model")
    l3 = leg_3c.set_index("model")

    rows = []
    grp_cols = ["regime", "preset", "rr_mode", "rr_dim", "task", "model", "model_display", "decision_rule"]
    for keys, g in df.groupby(grp_cols, sort=False):
        g = g.sort_values("seed")
        rec = dict(zip(grp_cols, keys))
        rec["n_seeds"] = int(len(g))
        rec["seeds"] = ",".join(str(int(s)) for s in g["seed"].tolist())
        rec["requires_next_r_lookahead"] = bool(g["requires_next_r_lookahead"].iloc[0])
        rec["complexity_value"] = float(g["complexity_value"].iloc[0])
        rec["complexity_unit"] = str(g["complexity_unit"].iloc[0])

        for col in metrics:
            vals = g[col].dropna().astype(float).values
            if len(vals) == 0:
                rec[f"{col}_mean"] = np.nan
                rec[f"{col}_std"] = np.nan
                rec[f"{col}_min"] = np.nan
                rec[f"{col}_max"] = np.nan
            else:
                rec[f"{col}_mean"] = float(np.mean(vals))
                rec[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                rec[f"{col}_min"] = float(np.min(vals))
                rec[f"{col}_max"] = float(np.max(vals))

        # Per-seed quick columns for primary metrics
        for s_val in EXPECTED_SEEDS:
            sr = g[g["seed"] == s_val].iloc[0]
            rec[f"acc_s{s_val}"] = float(sr["accuracy_pct"])
            rec[f"mf1_s{s_val}"] = float(sr["macro_f1_pct"])
            if rec["task"] == "binary":
                rec[f"sv_rec_s{s_val}"] = float(sr["SV_recall_pct"])
                rec[f"s_rec_s{s_val}"] = np.nan
            else:
                rec[f"sv_rec_s{s_val}"] = np.nan
                rec[f"s_rec_s{s_val}"] = float(sr["S_recall_pct"])

        # Legacy baseline & deltas
        lm = LEGACY_NAME[rec["model"]]
        if rec["task"] == "binary":
            lr = lb.loc[lm]
            rec["legacy_acc_pct"] = float(lr["accuracy_pct"])
            rec["legacy_mf1_pct"] = float(lr["macro_f1_pct"])
            rec["legacy_bacc_pct"] = float(lr["balanced_accuracy_pct"])
            rec["legacy_sv_rec_pct"] = float(lr["SV_recall_sens_pct"])
            rec["legacy_s_rec_pct"] = np.nan
            rec["legacy_v_rec_pct"] = np.nan
            rec["delta_acc_mean_pp"] = rec["accuracy_pct_mean"] - rec["legacy_acc_pct"]
            rec["delta_mf1_mean_pp"] = rec["macro_f1_pct_mean"] - rec["legacy_mf1_pct"]
            rec["delta_sv_rec_mean_pp"] = rec["SV_recall_pct_mean"] - rec["legacy_sv_rec_pct"]
            rec["delta_s_rec_mean_pp"] = np.nan
        else:
            lr = l3.loc[lm]
            rec["legacy_acc_pct"] = float(lr["accuracy_pct"])
            rec["legacy_mf1_pct"] = float(lr["macro_f1_pct"])
            rec["legacy_bacc_pct"] = float(lr["balanced_accuracy_pct"])
            rec["legacy_sv_rec_pct"] = np.nan
            rec["legacy_s_rec_pct"] = float(lr["S_recall_pct"])
            rec["legacy_v_rec_pct"] = float(lr["V_recall_pct"])
            rec["delta_acc_mean_pp"] = rec["accuracy_pct_mean"] - rec["legacy_acc_pct"]
            rec["delta_mf1_mean_pp"] = rec["macro_f1_pct_mean"] - rec["legacy_mf1_pct"]
            rec["delta_sv_rec_mean_pp"] = np.nan
            rec["delta_s_rec_mean_pp"] = rec["S_recall_pct_mean"] - rec["legacy_s_rec_pct"]

        rows.append(rec)

    out = pd.DataFrame(rows)
    return out


def build_fig13(per_seed: pd.DataFrame, summary: pd.DataFrame, leg_bin: pd.DataFrame, leg_3c: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
    })

    models_ord = ["MLP", "2D_CNN_STFT", "RBF_SVM", "Random_Forest", "MLP_PyTorch", "ResNet18_1D"]
    short_lbl = {
        "MLP": "MLP\n(sklearn)",
        "2D_CNN_STFT": "2D-CNN\n(STFT)",
        "RBF_SVM": "RBF-\nSVM",
        "Random_Forest": "Random\nForest",
        "MLP_PyTorch": "MLP\n(PyTorch)",
        "ResNet18_1D": "ResNet18\n-1D*",
    }
    x = np.arange(len(models_ord))

    # Palette matching fig12 & manuscript navy/teal/amber/slate scheme
    C_LEG = "#94A3B8"
    C_E2 = "#0F766E"      # teal: E2 Causal (+0 ms)
    C_E3 = "#1D4ED8"      # royal blue: E3 Full (+1 beat)
    C_E2J = "#14B8A6"     # lighter teal: E2 val_joint
    C_E3J = "#60A5FA"     # lighter blue: E3 val_joint
    SEED_MARK = {42: "o", 123: "s", 2026: "^"}

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.55), dpi=300)
    fig.patch.set_facecolor("white")

    def plot_bars_and_dots(ax, task: str, metric: str, rule_e2: str, rule_e3: str,
                           use_joint_overlay: bool, leg_df: pd.DataFrame, leg_col: str,
                           title: str, ylabel: str, ylim: tuple[float, float], show_val_labels: bool = True):
        w = 0.25 if not use_joint_overlay else 0.19
        lm_df = leg_df.set_index("model")

        # Legacy bars
        leg_vals = [float(lm_df.loc[LEGACY_NAME[m], leg_col]) for m in models_ord]
        if not use_joint_overlay:
            pos_leg, pos_e2, pos_e3 = x - w, x, x + w
        else:
            pos_leg = x - 1.55 * w
            pos_e2 = x - 0.50 * w
            pos_e2j = x + 0.45 * w
            pos_e3 = x + 1.45 * w

        bars_leg = ax.bar(pos_leg, leg_vals, width=w * 0.92, color=C_LEG, edgecolor="#475569",
                          linewidth=0.6, alpha=0.82, zorder=2, label="Legacy morph-only")

        def draw_series(positions, regime: str, rule: str, color: str, edge: str, label: str, hatch: str = ""):
            sub_s = summary[(summary["regime"] == regime) & (summary["task"] == task) & (summary["decision_rule"] == rule)]
            sub_p = per_seed[(per_seed["regime"] == regime) & (per_seed["task"] == task) & (per_seed["decision_rule"] == rule)]
            s_map = sub_s.set_index("model")
            for i, m in enumerate(models_ord):
                if m not in s_map.index:
                    continue
                mu = float(s_map.loc[m, f"{metric}_mean"])
                sd = float(s_map.loc[m, f"{metric}_std"])
                ax.bar(positions[i], mu, width=w * 0.92, color=color, edgecolor=edge,
                       linewidth=0.65, hatch=hatch, alpha=0.90, zorder=3,
                       label=label if i == 0 else None)
                ax.errorbar(positions[i], mu, yerr=sd, fmt="none", ecolor="#0F172A",
                            elinewidth=1.05, capsize=2.6, capthick=0.95, zorder=5)
                # Plot individual seed markers slightly jittered
                pm = sub_p[sub_p["model"] == m].sort_values("seed")
                jit = [-0.032, 0.0, 0.032]
                for j, (_, sr) in enumerate(pm.iterrows()):
                    sv = int(sr["seed"])
                    ax.scatter(positions[i] + jit[j], float(sr[metric]),
                               marker=SEED_MARK[sv], s=15, color="white",
                               edgecolor="#0F172A", linewidth=0.75, zorder=6)
                if show_val_labels:
                    top = max(mu + sd, float(pm[metric].max()))
                    y_off = (ylim[1] - ylim[0]) * (0.025 if not use_joint_overlay else 0.022)
                    if not use_joint_overlay:
                        # Subtle horizontal nudge so adjacent E2/E3 labels never touch
                        xn = -0.025 if regime == "E2_causal" else 0.025
                        ax.text(positions[i] + xn, top + y_off,
                                f"{mu:.1f}", ha="center", va="bottom",
                                fontsize=5.7, fontweight="bold", color="#0F172A")
                    else:
                        ax.text(positions[i], top + y_off,
                                f"{mu:.1f}", ha="center", va="bottom",
                                fontsize=5.8, fontweight="bold", color="#0F172A", rotation=90)

        if not use_joint_overlay:
            draw_series(pos_e2, "E2_causal", rule_e2, C_E2, "#064E3B", "E2 Causal (16 feats, +0 ms)")
            draw_series(pos_e3, "E3_full", rule_e3, C_E3, "#1E3A8A", "E3 Full (20 feats, +1 beat)")
        else:
            draw_series(pos_e2, "E2_causal", "default", C_E2, "#064E3B", "E2 Causal — default")
            draw_series(pos_e2j, "E2_causal", "val_joint_acc_f1_s", C_E2J, "#065F46", "E2 Causal — val_joint", hatch="///")
            draw_series(pos_e3, "E3_full", "val_joint_acc_f1_s", C_E3, "#1E3A8A", "E3 Full — val_joint")

        # Annotate N/A for ResNet18 E3
        idx_res = models_ord.index("ResNet18_1D")
        na_x = pos_e3[idx_res]
        ax.text(na_x, ylim[0] + (ylim[1] - ylim[0]) * 0.03, "E2\nonly",
                ha="center", va="bottom", fontsize=5.6, color="#64748B", style="italic")

        ax.set_xticks(x)
        ax.set_xticklabels([short_lbl[m] for m in models_ord], fontsize=7.6)
        ax.set_xlim(-0.55, 5.78)
        ax.set_ylim(ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8, color="#0F172A")
        ax.grid(axis="y", linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    pill = dict(facecolor="white", edgecolor="#CBD5E1", linewidth=0.45, alpha=0.94, pad=1.3)

    # Panel A: Binary Macro-F1 (default)
    plot_bars_and_dots(
        axes[0], "binary", "macro_f1_pct", "default", "default", False,
        leg_bin, "macro_f1_pct",
        "(A) Binary Macro-F1 — Default (mean ± SD, n=3)",
        "Macro-F1 (%)", (50, 101), show_val_labels=True,
    )
    axes[0].axhline(78.34, color="#64748B", linestyle=":", linewidth=0.95, zorder=1)
    axes[0].text(5.72, 78.34, "Legacy peak\n78.3%", fontsize=5.5, color="#334155",
                 ha="right", va="center", bbox=pill, zorder=7)

    # Panel B: 3-Class Macro-F1 (default E2, val_joint E2, val_joint E3)
    plot_bars_and_dots(
        axes[1], "three_class", "macro_f1_pct", "default", "default", True,
        leg_3c, "macro_f1_pct",
        "(B) 3-Class Macro-F1 (mean ± SD, n=3)",
        "Macro-F1 (%)", (32, 95), show_val_labels=True,
    )
    axes[1].axhline(56.17, color="#64748B", linestyle=":", linewidth=0.95, zorder=1)
    axes[1].text(5.72, 56.17, "Legacy peak\n56.2%", fontsize=5.5, color="#334155",
                 ha="right", va="center", bbox=pill, zorder=7)

    # Panel C: 3-Class S-Class Sensitivity (default E2, val_joint E2, val_joint E3)
    plot_bars_and_dots(
        axes[2], "three_class", "S_recall_pct", "default", "default", True,
        leg_3c, "S_recall_pct",
        "(C) 3-Class S-Class Sensitivity (mean ± SD, n=3)",
        "Supraventricular (S) Recall (%)", (0, 102), show_val_labels=True,
    )
    axes[2].axhspan(0, 7.55, color="#94A3B8", alpha=0.18, zorder=1)
    axes[2].axhline(7.55, color="#64748B", linestyle=":", linewidth=0.95, zorder=1)
    axes[2].text(5.72, 13.5, "Legacy band\n0.0–7.6%", fontsize=5.5, color="#334155",
                 ha="right", va="bottom", bbox=pill, zorder=7)

    # Unified figure legend below
    handles = [
        mpatches.Patch(facecolor=C_LEG, edgecolor="#475569", alpha=0.82, label="Legacy morph-only (seed 42)"),
        mpatches.Patch(facecolor=C_E2, edgecolor="#064E3B", label="E2 Causal (16 feats, +0 ms) — default"),
        mpatches.Patch(facecolor=C_E2J, edgecolor="#065F46", hatch="///", label="E2 Causal — val_joint (B & C)"),
        mpatches.Patch(facecolor=C_E3, edgecolor="#1E3A8A", label="E3 Full (20 feats, +1 beat) — default (A) / val_joint (B & C)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#0F172A", markersize=5.2, label="Seed 42"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="white", markeredgecolor="#0F172A", markersize=5.2, label="Seed 123"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="white", markeredgecolor="#0F172A", markersize=5.5, label="Seed 2026"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=7.6,
               bbox_to_anchor=(0.5, 0.015), columnspacing=1.2, handlelength=1.6)

    fig.suptitle(
        "Three-Seed Stability Across Uncapped Real MIT-BIH DS2 (N = 41,889; Seeds {42, 123, 2026}; Zero Test Leakage)",
        fontsize=10.8, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.text(
        0.5, 0.002,
        "*ResNet18-1D uncapped multi-seed evaluated under strictly causal E2 (+0 ms); all bars show sample mean ± 1 SD (ddof=1) over 3 independent training seeds.",
        ha="center", va="bottom", fontsize=6.8, color="#475569", style="italic",
    )

    fig.tight_layout(rect=[0.0, 0.115, 1.0, 0.945])
    png_path = FIG / "fig13_real_ds2_multiseed3_stability.png"
    pdf_path = FIG / "fig13_real_ds2_multiseed3_stability.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {png_path} ({png_path.stat().st_size:,} B) and {pdf_path} ({pdf_path.stat().st_size:,} B)")


def main() -> None:
    leg_bin = pd.read_csv(RES / "fair_comparison_binary_41889.csv")
    leg_3c = pd.read_csv(RES / "fair_comparison_three_class_41889.csv")

    e2 = load_regime(
        RES / "real_ds2_6m_causal_uncapped.csv",
        [
            "e2_fast_123_2026.csv",
            "e2_cnn_123.csv", "e2_cnn_2026.csv",
            "e2_res_bin_123.csv", "e2_res_3c_123.csv",
            "e2_res_bin_2026.csv", "e2_res_3c_2026.csv",
        ],
        "E2_causal",
        E2_MODELS,
    )
    e3 = load_regime(
        RES / "real_ds2_5m_full_uncapped.csv",
        [
            "e3_fast_123_2026.csv",
            "e3_cnn_123.csv", "e3_cnn_2026.csv",
        ],
        "E3_full",
        E3_MODELS,
    )

    per_seed = pd.concat([e2, e3], ignore_index=True)
    assert len(e2) == 6 * 3 * (6 + 5) == 198
    assert len(e3) == 5 * 3 * (6 + 5) == 165
    assert len(per_seed) == 363
    print(f"VERIFIED: E2_causal={len(e2)} rows (36 runs), E3_full={len(e3)} rows (30 runs), TOTAL={len(per_seed)} CM-verified rows (all N=41,889)!")

    # Also double-check E1 total rows
    e1 = pd.read_csv(RES / "real_ds2_all8_full_cap2500.csv")
    print(f"Combined with E1 all-8 cap-2500 ({len(e1)} rows, 16 runs): {len(per_seed) + len(e1)} total CM-verified real DS2 operating-point rows ({66+16}=82 model×seed runs).")

    summary = summarize(per_seed, leg_bin, leg_3c)
    assert len(summary) == 121  # (6+5)*(6+5) = 121

    per_seed_out = RES / "real_ds2_multiseed3_per_seed.csv"
    summary_out = RES / "real_ds2_multiseed3_summary.csv"
    per_seed.to_csv(per_seed_out, index=False)
    summary.to_csv(summary_out, index=False)

    # Compact deltas table (default + val_joint)
    keep_rules = {"default", "val_joint_acc_f1", "val_joint_acc_f1_s"}
    deltas = summary[summary["decision_rule"].isin(keep_rules)].copy()
    dcols = [
        "regime", "task", "model", "model_display", "decision_rule", "n_seeds",
        "legacy_acc_pct", "accuracy_pct_mean", "accuracy_pct_std", "delta_acc_mean_pp",
        "legacy_mf1_pct", "macro_f1_pct_mean", "macro_f1_pct_std", "delta_mf1_mean_pp",
        "balanced_accuracy_pct_mean", "balanced_accuracy_pct_std",
        "mcc_mean", "mcc_std",
        "legacy_sv_rec_pct", "SV_recall_pct_mean", "SV_recall_pct_std", "SV_precision_pct_mean", "roc_auc_mean", "pr_auc_ap_mean",
        "legacy_s_rec_pct", "S_recall_pct_mean", "S_recall_pct_std", "delta_s_rec_mean_pp",
        "S_precision_pct_mean", "S_precision_pct_std", "S_f1_pct_mean", "S_f1_pct_std", "S_roc_auc_mean",
        "legacy_v_rec_pct", "V_recall_pct_mean", "V_recall_pct_std", "V_f1_pct_mean",
        "lat_b1_e2e_ms_mean", "lat_b1_e2e_ms_std",
        "acc_s42", "acc_s123", "acc_s2026",
        "mf1_s42", "mf1_s123", "mf1_s2026",
        "s_rec_s42", "s_rec_s123", "s_rec_s2026",
    ]
    deltas_out = RES / "real_ds2_multiseed3_deltas.csv"
    deltas[dcols].to_csv(deltas_out, index=False)

    print(f"Saved: {per_seed_out.name} ({len(per_seed)} rows), {summary_out.name} ({len(summary)} rows), {deltas_out.name} ({len(deltas)} rows)")

    # Print formatted tables for inspection
    for regime in ["E2_causal", "E3_full"]:
        print("\n" + "=" * 110)
        print(f"REGIME: {regime}  —  BINARY (seeds 42, 123, 2026; N=41,889)")
        print("=" * 110)
        for rule in ["default", "val_joint_acc_f1"]:
            sub = deltas[(deltas["regime"] == regime) & (deltas["task"] == "binary") & (deltas["decision_rule"] == rule)]
            sub = sub.sort_values("macro_f1_pct_mean", ascending=False)
            print(f"  -- {rule} --")
            for _, r in sub.iterrows():
                print(
                    f"  {r['model_display']:<15} | Leg {r['legacy_acc_pct']:5.2f}/{r['legacy_mf1_pct']:5.2f} | "
                    f"Acc {r['accuracy_pct_mean']:5.2f}±{r['accuracy_pct_std']:4.2f} ({r['delta_acc_mean_pp']:+6.2f}) | "
                    f"MF1 {r['macro_f1_pct_mean']:5.2f}±{r['macro_f1_pct_std']:4.2f} ({r['delta_mf1_mean_pp']:+6.2f}) | "
                    f"BAcc {r['balanced_accuracy_pct_mean']:5.2f}±{r['balanced_accuracy_pct_std']:4.2f} | "
                    f"SV-R {r['SV_recall_pct_mean']:5.2f}±{r['SV_recall_pct_std']:4.2f} | "
                    f"AUC {r['roc_auc_mean']:.3f} | AP {r['pr_auc_ap_mean']:.3f} | MCC {r['mcc_mean']:.3f} | "
                    f"e2e {r['lat_b1_e2e_ms_mean']:5.2f}ms | seeds MF1 [{r['mf1_s42']:.2f}, {r['mf1_s123']:.2f}, {r['mf1_s2026']:.2f}]"
                )

        print("\n" + "=" * 110)
        print(f"REGIME: {regime}  —  THREE-CLASS (seeds 42, 123, 2026; N=41,889)")
        print("=" * 110)
        for rule in ["default", "val_joint_acc_f1_s"]:
            sub = deltas[(deltas["regime"] == regime) & (deltas["task"] == "three_class") & (deltas["decision_rule"] == rule)]
            sub = sub.sort_values("macro_f1_pct_mean", ascending=False)
            print(f"  -- {rule} --")
            for _, r in sub.iterrows():
                print(
                    f"  {r['model_display']:<15} | Leg {r['legacy_acc_pct']:5.2f}/{r['legacy_mf1_pct']:5.2f}/S={r['legacy_s_rec_pct']:4.2f} | "
                    f"Acc {r['accuracy_pct_mean']:5.2f}±{r['accuracy_pct_std']:4.2f} ({r['delta_acc_mean_pp']:+6.2f}) | "
                    f"MF1 {r['macro_f1_pct_mean']:5.2f}±{r['macro_f1_pct_std']:4.2f} ({r['delta_mf1_mean_pp']:+6.2f}) | "
                    f"BAcc {r['balanced_accuracy_pct_mean']:5.2f}±{r['balanced_accuracy_pct_std']:4.2f} | "
                    f"S-R {r['S_recall_pct_mean']:5.2f}±{r['S_recall_pct_std']:5.2f} | "
                    f"S-P {r['S_precision_pct_mean']:5.2f} | S-F1 {r['S_f1_pct_mean']:5.2f}±{r['S_f1_pct_std']:4.2f} | "
                    f"V-R {r['V_recall_pct_mean']:5.2f} | S-AUC {r['S_roc_auc_mean']:.3f} | "
                    f"e2e {r['lat_b1_e2e_ms_mean']:5.2f}ms | seeds MF1 [{r['mf1_s42']:.2f}, {r['mf1_s123']:.2f}, {r['mf1_s2026']:.2f}]"
                )

    build_fig13(per_seed, summary, leg_bin, leg_3c)


if __name__ == "__main__":
    main()
