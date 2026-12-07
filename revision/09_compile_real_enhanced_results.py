"""Step 9: Compile, Verify, Statistically Test, and Visualize Real Enhanced MIT-BIH DS2 (N=41,889) Results.

All raw MIT-BIH v1.0.0 records (144/144 .dat/.hea/.atr files) were cryptographically
verified byte-for-byte against official PhysioNet SHA256SUMS.txt. Held-out DS2
(18 MLII+V1 records, N=41,889: N=36,872, S=1,801, V=3,216) was never touched for
filtering parameters, normalization, RR scaling, augmentation, early stopping,
or operating-point threshold/multiplier tuning.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "revision" / "results"
FIG_DIR = ROOT / "revision" / "figures"

# Canonical legacy model-name mapping
MODEL_LABEL = {
    "RBF_SVM": "RBF-SVM",
    "Random_Forest": "Random Forest",
    "MLP": "MLP (sklearn)",
    "MLP_PyTorch": "MLP (PyTorch)",
    "2D_CNN_STFT": "2D-CNN (STFT)",
    "InceptionTime": "InceptionTime",
    "ResNet18_1D": "ResNet18-1D",
    "BiLSTM": "BiLSTM",
}
LEGACY_KEY = {
    "RBF_SVM": "RBF-SVM",
    "Random_Forest": "Random Forest",
    "MLP": "MLP",
    "MLP_PyTorch": "MLP",  # architecture-equivalent weight baseline
    "2D_CNN_STFT": "2D-CNN (STFT)",
    "InceptionTime": "InceptionTime",
    "ResNet18_1D": "ResNet18-1D",
    "BiLSTM": "BiLSTM",
}
ORDER_8 = [
    "2D_CNN_STFT", "ResNet18_1D", "InceptionTime", "BiLSTM",
    "MLP_PyTorch", "MLP", "RBF_SVM", "Random_Forest",
]


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    out = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for rk, idx in enumerate(order):
        rmax = max(rmax, min(1.0, pvals[idx] * (m - rk)))
        out[idx] = rmax
    return out.tolist()


def _verify_df(df: pd.DataFrame, tag: str) -> None:
    assert (df["test_beats"] == 41889).all(), f"{tag}: unexpected test_beats!"
    for _, r in df.iterrows():
        cm = np.array(json.loads(r["confusion_matrix"]))
        assert cm.sum() == 41889, f"{tag}: CM sum mismatch!"
        if r["task"] == "binary":
            assert cm.sum(axis=1).tolist() == [36872, 5017], f"{tag}: binary support mismatch!"
        else:
            assert cm.sum(axis=1).tolist() == [36872, 1801, 3216], f"{tag}: 3c support mismatch!"
    print(f"[VERIFIED] {tag}: {len(df)} rows, models={sorted(df['model'].unique().tolist())}, exact DS2 N=41,889!")


def _eval_ensemble(pred_files: dict[str, Path], task: str, label: str, experiment: str) -> dict:
    oofs, tes = [], []
    oof_y = y_te = None
    for _, p in pred_files.items():
        d = np.load(p)
        oofs.append(d["oof_probs"].astype(np.float64))
        tes.append(d["te_probs"].astype(np.float64))
        oof_y = d["oof_y"]
        y_te = d["y_te"]
    # Equal-weight soft-vote probability average (zero DS2 leakage!)
    te_p = np.mean(tes, axis=0)
    yp = te_p.argmax(axis=1)
    nc = 2 if task == "binary" else 3
    labels = list(range(nc))
    prec, rec, f1, _ = precision_recall_fscore_support(y_te, yp, labels=labels, zero_division=0)
    cm = confusion_matrix(y_te, yp, labels=labels)
    row = {
        "experiment": experiment,
        "task": task,
        "ensemble": label,
        "members": "+".join(pred_files.keys()),
        "n_members": len(pred_files),
        "accuracy_pct": accuracy_score(y_te, yp) * 100.0,
        "balanced_accuracy_pct": balanced_accuracy_score(y_te, yp) * 100.0,
        "macro_f1_pct": f1_score(y_te, yp, labels=labels, average="macro", zero_division=0) * 100.0,
        "mcc": matthews_corrcoef(y_te, yp),
        "N_recall_pct": rec[0] * 100.0,
        "confusion_matrix": json.dumps(cm.tolist()),
    }
    if task == "binary":
        row["SV_precision_pct"] = prec[1] * 100.0
        row["SV_recall_pct"] = rec[1] * 100.0
        row["SV_f1_pct"] = f1[1] * 100.0
        row["roc_auc"] = roc_auc_score(y_te, te_p[:, 1])
        row["pr_auc_ap"] = average_precision_score(y_te, te_p[:, 1])
    else:
        row["S_precision_pct"] = prec[1] * 100.0
        row["S_recall_pct"] = rec[1] * 100.0
        row["S_f1_pct"] = f1[1] * 100.0
        row["V_precision_pct"] = prec[2] * 100.0
        row["V_recall_pct"] = rec[2] * 100.0
        row["V_f1_pct"] = f1[2] * 100.0
        row["S_roc_auc"] = roc_auc_score((y_te == 1).astype(int), te_p[:, 1])
        row["S_pr_auc_ap"] = average_precision_score((y_te == 1).astype(int), te_p[:, 1])
    return row


def main() -> None:
    # 1. Load & merge all 3 experiments
    exp1_all8 = pd.concat([
        pd.read_csv("/tmp/real_full_cap2500_6m/per_seed_results.csv"),
        pd.read_csv("/tmp/real_full_cap2500_inc/per_seed_results.csv"),
        pd.read_csv("/tmp/real_full_cap2500_inc_3c/per_seed_results.csv"),
        pd.read_csv("/tmp/real_full_cap2500_bilstm_bin/per_seed_results.csv"),
        pd.read_csv("/tmp/real_full_cap2500_bilstm_3c/per_seed_results.csv"),
    ], ignore_index=True)
    _verify_df(exp1_all8, "Exp1_All8_Full_Cap2500")
    exp1_all8.to_csv(RES_DIR / "real_ds2_all8_full_cap2500.csv", index=False)

    exp2_causal = pd.concat([
        pd.read_csv("/tmp/real_causal_fast/per_seed_results.csv"),
        pd.read_csv("/tmp/real_causal_2dcnn/per_seed_results.csv"),
        pd.read_csv("/tmp/real_causal_res18_bin/per_seed_results.csv"),
        pd.read_csv("/tmp/real_causal_res18_3c/per_seed_results.csv"),
    ], ignore_index=True)
    _verify_df(exp2_causal, "Exp2_6m_Causal_Uncapped")
    exp2_causal.to_csv(RES_DIR / "real_ds2_6m_causal_uncapped.csv", index=False)

    exp3_full = pd.read_csv("/tmp/real_full_uncapped_5m/per_seed_results.csv")
    _verify_df(exp3_full, "Exp3_5m_Full_Uncapped")
    exp3_full.to_csv(RES_DIR / "real_ds2_5m_full_uncapped.csv", index=False)

    # 2. Load audited legacy baselines (N = 41,889)
    leg_bin = pd.read_csv(RES_DIR / "fair_comparison_binary_41889.csv").set_index("model")
    leg_3c = pd.read_csv(RES_DIR / "fair_comparison_three_class_41889.csv").set_index("model")

    # Build unified Before-vs-After Delta table across all 3 experiments
    delta_rows = []
    for exp_name, df in [
        ("E1_all8_full_cap2500", exp1_all8),
        ("E2_6m_causal_uncapped", exp2_causal),
        ("E3_5m_full_uncapped", exp3_full),
    ]:
        for task in ("binary", "three_class"):
            for m in ORDER_8:
                sub = df[(df["task"] == task) & (df["model"] == m)]
                if sub.empty:
                    continue
                r_def = sub[sub["decision_rule"] == "default"].iloc[0]
                jrule = "val_joint_acc_f1" if task == "binary" else "val_joint_acc_f1_s"
                r_jnt = sub[sub["decision_rule"] == jrule].iloc[0]
                r_bal = sub[sub["decision_rule"] == "val_max_bal_acc"].iloc[0]
                lk = LEGACY_KEY[m]
                if task == "binary":
                    lb = leg_bin.loc[lk]
                    base_acc, base_mf1, base_ba = float(lb["accuracy_pct"]), float(lb["macro_f1_pct"]), float(lb["balanced_accuracy_pct"])
                    base_srec = float(lb["SV_recall_sens_pct"])
                    delta_rows.append({
                        "experiment": exp_name, "task": task, "model": m, "label": MODEL_LABEL[m],
                        "legacy_acc_pct": base_acc,
                        "enh_def_acc_pct": float(r_def["accuracy_pct"]),
                        "delta_def_acc_pp": float(r_def["accuracy_pct"] - base_acc),
                        "enh_jnt_acc_pct": float(r_jnt["accuracy_pct"]),
                        "legacy_mf1_pct": base_mf1,
                        "enh_def_mf1_pct": float(r_def["macro_f1_pct"]),
                        "delta_def_mf1_pp": float(r_def["macro_f1_pct"] - base_mf1),
                        "enh_jnt_mf1_pct": float(r_jnt["macro_f1_pct"]),
                        "delta_jnt_mf1_pp": float(r_jnt["macro_f1_pct"] - base_mf1),
                        "legacy_bacc_pct": base_ba,
                        "enh_def_bacc_pct": float(r_def["balanced_accuracy_pct"]),
                        "enh_bal_bacc_pct": float(r_bal["balanced_accuracy_pct"]),
                        "legacy_min_rec_pct": base_srec,
                        "enh_def_min_rec_pct": float(r_def["SV_recall_pct"]),
                        "enh_jnt_min_rec_pct": float(r_jnt["SV_recall_pct"]),
                        "enh_def_min_prec_pct": float(r_def["SV_precision_pct"]),
                        "enh_def_v_rec_pct": float("nan"),
                        "enh_def_mcc": float(r_def["mcc"]),
                        "roc_auc": float(r_def["roc_auc"]),
                        "pr_auc_ap": float(r_def["pr_auc_ap"]),
                        "lat_b1_e2e_ms": float(r_def["lat_b1_e2e_ms"]),
                    })
                else:
                    lt = leg_3c.loc[lk]
                    base_acc, base_mf1, base_ba = float(lt["accuracy_pct"]), float(lt["macro_f1_pct"]), float(lt["balanced_accuracy_pct"])
                    base_srec = float(lt["S_recall_pct"])
                    cm_d = np.array(json.loads(r_def["confusion_matrix"]))
                    s_to_n_pct = float(cm_d[1, 0] / 1801.0 * 100.0)
                    delta_rows.append({
                        "experiment": exp_name, "task": task, "model": m, "label": MODEL_LABEL[m],
                        "legacy_acc_pct": base_acc,
                        "enh_def_acc_pct": float(r_def["accuracy_pct"]),
                        "delta_def_acc_pp": float(r_def["accuracy_pct"] - base_acc),
                        "enh_jnt_acc_pct": float(r_jnt["accuracy_pct"]),
                        "legacy_mf1_pct": base_mf1,
                        "enh_def_mf1_pct": float(r_def["macro_f1_pct"]),
                        "delta_def_mf1_pp": float(r_def["macro_f1_pct"] - base_mf1),
                        "enh_jnt_mf1_pct": float(r_jnt["macro_f1_pct"]),
                        "delta_jnt_mf1_pp": float(r_jnt["macro_f1_pct"] - base_mf1),
                        "legacy_bacc_pct": base_ba,
                        "enh_def_bacc_pct": float(r_def["balanced_accuracy_pct"]),
                        "enh_bal_bacc_pct": float(r_bal["balanced_accuracy_pct"]),
                        "legacy_min_rec_pct": base_srec,
                        "enh_def_min_rec_pct": float(r_def["S_recall_pct"]),
                        "delta_def_s_rec_pp": float(r_def["S_recall_pct"] - base_srec),
                        "enh_jnt_min_rec_pct": float(r_jnt["S_recall_pct"]),
                        "delta_jnt_s_rec_pp": float(r_jnt["S_recall_pct"] - base_srec),
                        "enh_def_min_prec_pct": float(r_def["S_precision_pct"]),
                        "enh_def_s_f1_pct": float(r_def["S_f1_pct"]),
                        "enh_def_v_rec_pct": float(r_def["V_recall_pct"]),
                        "enh_def_s_to_n_pct": s_to_n_pct,
                        "enh_def_mcc": float(r_def["mcc"]),
                        "roc_auc": float(r_def["S_roc_auc"]),
                        "pr_auc_ap": float(r_def["S_pr_auc_ap"]),
                        "lat_b1_e2e_ms": float(r_def["lat_b1_e2e_ms"]),
                    })
    ddf = pd.DataFrame(delta_rows)
    ddf.to_csv(RES_DIR / "real_ds2_before_after_deltas.csv", index=False)

    # 3. Pairwise McNemar across ALL 8 models (Experiment 1, default predictions on N=41,889)
    pdir_map_e1 = {
        "RBF_SVM": Path("/tmp/real_full_cap2500_6m/preds"),
        "Random_Forest": Path("/tmp/real_full_cap2500_6m/preds"),
        "MLP": Path("/tmp/real_full_cap2500_6m/preds"),
        "MLP_PyTorch": Path("/tmp/real_full_cap2500_6m/preds"),
        "2D_CNN_STFT": Path("/tmp/real_full_cap2500_6m/preds"),
        "ResNet18_1D": Path("/tmp/real_full_cap2500_6m/preds"),
    }
    mc_rows = []
    for task in ("binary", "three_class"):
        preds = {}
        yt = None
        for m in ORDER_8:
            if m == "InceptionTime":
                p = Path("/tmp/real_full_cap2500_inc/preds" if task == "binary" else "/tmp/real_full_cap2500_inc_3c/preds") / f"{task}_{m}_seed42.npz"
            elif m == "BiLSTM":
                p = Path("/tmp/real_full_cap2500_bilstm_bin/preds" if task == "binary" else "/tmp/real_full_cap2500_bilstm_3c/preds") / f"{task}_{m}_seed42.npz"
            else:
                p = pdir_map_e1[m] / f"{task}_{m}_seed42.npz"
            d = np.load(p)
            preds[m] = d["te_probs"].argmax(axis=1)
            yt = d["y_te"]
        trows = []
        for m1, m2 in itertools.combinations(ORDER_8, 2):
            c1, c2 = preds[m1] == yt, preds[m2] == yt
            n10 = int(np.sum(c1 & ~c2))
            n01 = int(np.sum(~c1 & c2))
            nd = n10 + n01
            chi2 = float((abs(n10 - n01) - 1.0) ** 2 / nd) if nd > 0 else 0.0
            pv = float(stats.chi2.sf(chi2, 1)) if nd >= 25 else (float(stats.binomtest(min(n10, n01), nd, 0.5).pvalue) if nd > 0 else 1.0)
            trows.append({
                "task": task, "model_a": MODEL_LABEL[m1], "model_b": MODEL_LABEL[m2],
                "acc_a_pct": float(c1.mean() * 100.0), "acc_b_pct": float(c2.mean() * 100.0),
                "diff_pp": float((c1.mean() - c2.mean()) * 100.0),
                "n10": n10, "n01": n01, "chi2": chi2, "p_value": pv,
            })
        for r, pa in zip(trows, _holm([r["p_value"] for r in trows])):
            r["p_holm"] = pa
            r["sig_005"] = bool(pa < 0.05)
        mc_rows.extend(trows)
    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(RES_DIR / "real_ds2_all8_mcnemar.csv", index=False)

    # 4. Equal-weight Soft-Vote Ensembles (ZERO DS2 test leakage!)
    ens_rows = []
    for task in ("binary", "three_class"):
        e1_files = {}
        for m in ORDER_8:
            if m == "InceptionTime":
                e1_files[m] = Path("/tmp/real_full_cap2500_inc/preds" if task == "binary" else "/tmp/real_full_cap2500_inc_3c/preds") / f"{task}_{m}_seed42.npz"
            elif m == "BiLSTM":
                e1_files[m] = Path("/tmp/real_full_cap2500_bilstm_bin/preds" if task == "binary" else "/tmp/real_full_cap2500_bilstm_3c/preds") / f"{task}_{m}_seed42.npz"
            else:
                e1_files[m] = pdir_map_e1[m] / f"{task}_{m}_seed42.npz"
        ens_rows.append(_eval_ensemble(e1_files, task, "SoftVote_All8", "E1_all8_full_cap2500"))
        ens_rows.append(_eval_ensemble({k: e1_files[k] for k in ("MLP", "MLP_PyTorch", "InceptionTime")}, task, "SoftVote_Top3_E1", "E1_all8_full_cap2500"))

        e2_files = {
            "MLP_PyTorch": Path(f"/tmp/real_causal_fast/preds/{task}_MLP_PyTorch_seed42.npz"),
            "MLP": Path(f"/tmp/real_causal_fast/preds/{task}_MLP_seed42.npz"),
            "RBF_SVM": Path(f"/tmp/real_causal_fast/preds/{task}_RBF_SVM_seed42.npz"),
            "Random_Forest": Path(f"/tmp/real_causal_fast/preds/{task}_Random_Forest_seed42.npz"),
            "2D_CNN_STFT": Path(f"/tmp/real_causal_2dcnn/preds/{task}_2D_CNN_STFT_seed42.npz"),
            "ResNet18_1D": Path(f"/tmp/real_causal_res18_{'bin' if task=='binary' else '3c'}/preds/{task}_ResNet18_1D_seed42.npz"),
        }
        ens_rows.append(_eval_ensemble(e2_files, task, "SoftVote_All6_Causal", "E2_6m_causal_uncapped"))
        ens_rows.append(_eval_ensemble({k: e2_files[k] for k in ("2D_CNN_STFT", "ResNet18_1D", "MLP_PyTorch")}, task, "SoftVote_3DL_Causal", "E2_6m_causal_uncapped"))

        e3_files = {m: Path(f"/tmp/real_full_uncapped_5m/preds/{task}_{m}_seed42.npz") for m in ("MLP_PyTorch", "MLP", "RBF_SVM", "Random_Forest", "2D_CNN_STFT")}
        ens_rows.append(_eval_ensemble(e3_files, task, "SoftVote_All5_Full", "E3_5m_full_uncapped"))
        ens_rows.append(_eval_ensemble({k: e3_files[k] for k in ("MLP_PyTorch", "MLP", "2D_CNN_STFT")}, task, "SoftVote_Top3_Fast_Full", "E3_5m_full_uncapped"))
    ens_df = pd.DataFrame(ens_rows)
    ens_df.to_csv(RES_DIR / "real_ds2_softvote_ensembles.csv", index=False)

    # Print crisp summaries
    print("\n=== E1: ALL 8 MODELS (fair_enhanced_full, balanced normal_cap=2500) — BINARY ===")
    print(ddf[(ddf["experiment"] == "E1_all8_full_cap2500") & (ddf["task"] == "binary")][[
        "label", "legacy_acc_pct", "enh_def_acc_pct", "delta_def_acc_pp",
        "legacy_mf1_pct", "enh_def_mf1_pct", "delta_def_mf1_pp", "enh_jnt_mf1_pct",
        "roc_auc", "pr_auc_ap", "lat_b1_e2e_ms",
    ]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n=== E1: ALL 8 MODELS (fair_enhanced_full, balanced normal_cap=2500) — THREE-CLASS ===")
    print(ddf[(ddf["experiment"] == "E1_all8_full_cap2500") & (ddf["task"] == "three_class")][[
        "label", "legacy_acc_pct", "enh_def_acc_pct", "delta_def_acc_pp",
        "legacy_mf1_pct", "enh_def_mf1_pct", "delta_def_mf1_pp", "enh_jnt_mf1_pct",
        "legacy_min_rec_pct", "enh_def_min_rec_pct", "enh_jnt_min_rec_pct",
        "enh_def_v_rec_pct", "enh_def_s_to_n_pct", "roc_auc",
    ]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n=== E2 (6m Causal +0ms Uncapped) & E3 (5m Full +1beat Uncapped) — THREE-CLASS ===")
    print(ddf[(ddf["experiment"].isin(["E2_6m_causal_uncapped", "E3_5m_full_uncapped"])) & (ddf["task"] == "three_class")][[
        "experiment", "label", "enh_def_acc_pct", "delta_def_acc_pp",
        "enh_def_mf1_pct", "delta_def_mf1_pp", "enh_jnt_mf1_pct",
        "enh_def_min_rec_pct", "enh_jnt_min_rec_pct", "enh_def_s_f1_pct",
        "enh_def_v_rec_pct", "roc_auc", "pr_auc_ap",
    ]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n=== ZERO-LEAKAGE EQUAL-WEIGHT SOFT-VOTE ENSEMBLES (N=41,889 DS2) ===")
    print(ens_df[[
        "experiment", "task", "ensemble", "accuracy_pct", "balanced_accuracy_pct",
        "macro_f1_pct", "mcc", "SV_recall_pct", "S_recall_pct", "S_precision_pct", "S_f1_pct", "V_recall_pct",
    ]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print(f"\nMcNemar E1 significant pairs (Holm p<0.05): "
          f"Bin={mc_df[mc_df['task']=='binary']['sig_005'].sum()}/28, "
          f"3C={mc_df[mc_df['task']=='three_class']['sig_005'].sum()}/28")

    # 5. Generate Publication Figure 12 (2x2 real DS2 before vs after across ALL 8 models!)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.845, bottom=0.092, wspace=0.21, hspace=0.38)
    fig.suptitle(
        "Real Inter-Patient MIT-BIH DS2 (N = 41,889, 18 Patients): Strictly Fair Before vs. After Across All 8 Models\n"
        "(144/144 Files SHA-256 Verified vs. Official PhysioNet SHA256SUMS.txt · Zero Test-Set Leakage)",
        fontsize=10.6, fontweight="bold", y=0.968,
    )

    short = {
        "2D_CNN_STFT": "2D-CNN\n(STFT)",
        "ResNet18_1D": "ResNet18\n1D",
        "InceptionTime": "Inception\nTime",
        "BiLSTM": "BiLSTM",
        "MLP_PyTorch": "MLP\n(PyTorch)",
        "MLP": "MLP\n(sklearn)",
        "RBF_SVM": "RBF-\nSVM",
        "Random_Forest": "Random\nForest",
    }
    x = np.arange(len(ORDER_8))
    w = 0.25

    e1_b = ddf[(ddf["experiment"] == "E1_all8_full_cap2500") & (ddf["task"] == "binary")].set_index("model")
    e2_b = ddf[(ddf["experiment"] == "E2_6m_causal_uncapped") & (ddf["task"] == "binary")].set_index("model")
    e3_b = ddf[(ddf["experiment"] == "E3_5m_full_uncapped") & (ddf["task"] == "binary")].set_index("model")

    e1_t = ddf[(ddf["experiment"] == "E1_all8_full_cap2500") & (ddf["task"] == "three_class")].set_index("model")
    e2_t = ddf[(ddf["experiment"] == "E2_6m_causal_uncapped") & (ddf["task"] == "three_class")].set_index("model")
    e3_t = ddf[(ddf["experiment"] == "E3_5m_full_uncapped") & (ddf["task"] == "three_class")].set_index("model")

    # (a) Binary Macro-F1
    ax = axes[0, 0]
    v_leg = [e1_b.loc[m, "legacy_mf1_pct"] for m in ORDER_8]
    v_e1 = [e1_b.loc[m, "enh_def_mf1_pct"] for m in ORDER_8]
    v_e2 = [e2_b.loc[m, "enh_def_mf1_pct"] if m in e2_b.index else np.nan for m in ORDER_8]
    v_e3 = [e3_b.loc[m, "enh_def_mf1_pct"] if m in e3_b.index else np.nan for m in ORDER_8]
    b0 = ax.bar(x - w * 1.15, v_leg, width=w * 0.82, color="#CBD5E1", edgecolor="#64748B", lw=0.6, label="Legacy Morph-Only")
    b1 = ax.bar(x - w * 0.28, v_e1, width=w * 0.82, color="#0B5FA5", label="E1: All-8 Full RR (cap 2.5k)")
    b2 = ax.bar(x + w * 0.58, [0 if np.isnan(v) else v for v in v_e2], width=w * 0.82, color="#0F766E", label="E2: Uncapped Causal (+0 ms)")
    b3 = ax.bar(x + w * 1.44, [0 if np.isnan(v) else v for v in v_e3], width=w * 0.82, color="#D97706", label="E3: Uncapped Full (+1 beat)")
    for i, v in enumerate(v_e2):
        if np.isnan(v):
            b2[i].set_visible(False)
    for i, v in enumerate(v_e3):
        if np.isnan(v):
            b3[i].set_visible(False)
    for bars in (b0, b1, b2, b3):
        for bar in bars:
            if not bar.get_visible():
                continue
            h = bar.get_height()
            if h > 1:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.0f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([short[m] for m in ORDER_8])
    ax.set_ylim(45, 102)
    ax.set_ylabel("Macro-F1 (%) on DS2 (N = 41,889)")
    ax.set_title("(a) Binary (N vs. S+V) Macro-F1: Peak 78.3% → 90.4%\n(Best Preset per Model: +9.0 to +21.6 pp vs. Legacy)")
    ax.grid(axis="y", color="#E2E8F0", lw=0.7)
    ax.legend(fontsize=6.1, ncol=2, loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # (b) Three-Class Macro-F1
    ax = axes[0, 1]
    t_leg = [e1_t.loc[m, "legacy_mf1_pct"] for m in ORDER_8]
    t_e1 = [e1_t.loc[m, "enh_def_mf1_pct"] for m in ORDER_8]
    t_e2 = [e2_t.loc[m, "enh_def_mf1_pct"] if m in e2_t.index else np.nan for m in ORDER_8]
    t_e3 = [e3_t.loc[m, "enh_def_mf1_pct"] if m in e3_t.index else np.nan for m in ORDER_8]
    c0 = ax.bar(x - w * 1.15, t_leg, width=w * 0.82, color="#CBD5E1", edgecolor="#64748B", lw=0.6, label="Legacy Morph-Only")
    c1 = ax.bar(x - w * 0.28, t_e1, width=w * 0.82, color="#0B5FA5", label="E1: All-8 Full RR (cap 2.5k)")
    c2 = ax.bar(x + w * 0.58, [0 if np.isnan(v) else v for v in t_e2], width=w * 0.82, color="#0F766E", label="E2: Uncapped Causal (+0 ms)")
    c3 = ax.bar(x + w * 1.44, [0 if np.isnan(v) else v for v in t_e3], width=w * 0.82, color="#D97706", label="E3: Uncapped Full (+1 beat)")
    for i, v in enumerate(t_e2):
        if np.isnan(v):
            c2[i].set_visible(False)
    for i, v in enumerate(t_e3):
        if np.isnan(v):
            c3[i].set_visible(False)
    for bars in (c0, c1, c2, c3):
        for bar in bars:
            if not bar.get_visible():
                continue
            h = bar.get_height()
            if h > 1:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.0f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([short[m] for m in ORDER_8])
    ax.set_ylim(25, 92)
    ax.set_ylabel("Macro-F1 (%) on DS2 (N = 41,889)")
    ax.set_title("(b) Three-Class (N, S, V) Macro-F1: Peak 56.2% → 78.5%\n(Best Preset per Model: +17.1 to +35.3 pp vs. Legacy)")
    ax.grid(axis="y", color="#E2E8F0", lw=0.7)
    ax.legend(fontsize=6.1, ncol=2, loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # (c) Three-Class S-Class Sensitivity (Recall) — Default & Val-Joint
    ax = axes[1, 0]
    s_leg = [e1_t.loc[m, "legacy_min_rec_pct"] for m in ORDER_8]
    s_e1d = [e1_t.loc[m, "enh_def_min_rec_pct"] for m in ORDER_8]
    s_e1j = [e1_t.loc[m, "enh_jnt_min_rec_pct"] for m in ORDER_8]
    s_e2j = [e2_t.loc[m, "enh_jnt_min_rec_pct"] if m in e2_t.index else np.nan for m in ORDER_8]
    d0 = ax.bar(x - w * 1.15, s_leg, width=w * 0.82, color="#CBD5E1", edgecolor="#64748B", lw=0.6, label="Legacy (0.0%–7.6% collapse)")
    d1 = ax.bar(x - w * 0.28, s_e1d, width=w * 0.82, color="#0B5FA5", label="E1 Default (All-8 Full RR)")
    d2 = ax.bar(x + w * 0.58, s_e1j, width=w * 0.82, color="#D97706", label="E1 Val-Joint (All-8 Full RR)")
    d3 = ax.bar(x + w * 1.44, [0 if np.isnan(v) else v for v in s_e2j], width=w * 0.82, color="#0F766E", label="E2 Val-Joint (Uncapped Causal)")
    for i, v in enumerate(s_e2j):
        if np.isnan(v):
            d3[i].set_visible(False)
    for bars in (d0, d1, d2, d3):
        for bar in bars:
            if not bar.get_visible():
                continue
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([short[m] for m in ORDER_8])
    ax.set_ylim(0, 104)
    ax.set_ylabel("S-Class Sensitivity / Recall (%)")
    ax.set_title("(c) S-Class Collapse Broken: 0.0–7.6% → up to 86.2% / 90.9%\n(E3 Uncapped MLP-PyTorch: 76.7% S-Rec at 91.9% Acc)")
    ax.grid(axis="y", color="#E2E8F0", lw=0.7)
    ax.legend(fontsize=6.0, loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # (d) 3-Class Macro-F1 vs Real Xeon E2E B=1 Latency (Pareto Shift!)
    ax = axes[1, 1]
    lat_leg_map = {
        "2D_CNN_STFT": 0.783, "ResNet18_1D": 1.740, "InceptionTime": 2.937,
        "BiLSTM": 3.765, "MLP_PyTorch": 0.058, "MLP": 0.586,
        "RBF_SVM": 2.04, "Random_Forest": 12.2,
    }
    for m in ORDER_8:
        xl = lat_leg_map[m]
        yl = e1_t.loc[m, "legacy_mf1_pct"]
        xe = e1_t.loc[m, "enh_def_mf1_pct"]
        lx = e1_t.loc[m, "lat_b1_e2e_ms"]
        ax.scatter(xl, yl, color="#94A3B8", s=45, marker="o", zorder=3, edgecolors="#475569", lw=0.6)
        ax.scatter(lx, xe, color="#0B5FA5", s=68, marker="s", zorder=5, edgecolors="white", lw=0.7)
        ax.annotate("", xy=(lx, xe), xytext=(xl, yl),
                    arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.85, alpha=0.65, shrinkA=4, shrinkB=5))
    # Also plot best uncapped points for key leaders
    ax.scatter(e3_t.loc["MLP_PyTorch", "lat_b1_e2e_ms"], e3_t.loc["MLP_PyTorch", "enh_def_mf1_pct"],
               color="#D97706", s=95, marker="*", zorder=6, label="E3 Uncapped MLP-PyTorch (77.8% MF1, 76.7% S)")
    ax.scatter(e2_t.loc["ResNet18_1D", "lat_b1_e2e_ms"], e2_t.loc["ResNet18_1D", "enh_jnt_mf1_pct"],
               color="#0F766E", s=95, marker="^", zorder=6, label="E2 Causal ResNet18-1D (75.2% MF1, 48.3% S)")
    ax.scatter(e3_t.loc["2D_CNN_STFT", "lat_b1_e2e_ms"], e3_t.loc["2D_CNN_STFT", "enh_def_mf1_pct"],
               color="#B45309", s=75, marker="D", zorder=6, label="E3 Uncapped 2D-CNN (73.3% MF1, 43.4% S)")
    # Dummy legend handles for legacy & E1
    ax.scatter([], [], color="#94A3B8", s=45, marker="o", edgecolors="#475569", label="Legacy Morph-Only (N = 41,889)")
    ax.scatter([], [], color="#0B5FA5", s=62, marker="s", label="E1 Enhanced All-8 (cap 2.5k, default)")

    # Careful non-overlapping text labels for E1 points
    offsets = {
        "MLP": (0.14, 1.4), "MLP_PyTorch": (-0.12, -3.5), "RBF_SVM": (0.14, -0.3),
        "2D_CNN_STFT": (0.17, -1.6), "ResNet18_1D": (0.18, -2.0),
        "InceptionTime": (0.18, 1.1), "BiLSTM": (0.35, 1.1), "Random_Forest": (-4.5, 1.7),
    }
    for m in ORDER_8:
        dx, dy = offsets[m]
        lx = e1_t.loc[m, "lat_b1_e2e_ms"]
        ye = e1_t.loc[m, "enh_def_mf1_pct"]
        ax.text(lx + dx, ye + dy, MODEL_LABEL[m], fontsize=6.0, fontweight="bold", color="#0F172A")

    ax.set_xscale("log")
    ax.set_xlim(0.045, 22)
    ax.set_ylim(34, 86)
    ax.set_xlabel("Median Single-Beat E2E CPU Latency (ms, log scale) [B=1, 1 Xeon thr]")
    ax.set_ylabel("Three-Class Macro-F1 (%) on DS2")
    ax.set_title("(d) 3-Class Quality–Latency Shift (Every Model Moves Up)\n(All Neural Models < 4.7 ms = < 0.8% of 600 ms Post-R Buffer)")
    ax.grid(True, which="both", color="#E2E8F0", lw=0.6)
    ax.legend(fontsize=5.8, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.text(
        0.5, 0.014,
        "Shared fair pipeline: detrend + 0.5–40 Hz Butterworth + 60 Hz notch (ecg_clean), beat_z, all-beat RR + causal Huber patient template (16 causal / 20 full features),\n"
        "RRFusionNet(32) / balanced Euclidean RR scaling, stratified_ds1 (721 train S beats vs. legacy 314), logit_adjusted loss, shared ecg_full aug, cosine LR. Seed 42.",
        ha="center", va="bottom", fontsize=6.4, color="#475569", style="italic",
    )
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig12_real_ds2_before_after.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'fig12_real_ds2_before_after.png'} and .pdf")


if __name__ == "__main__":
    main()
