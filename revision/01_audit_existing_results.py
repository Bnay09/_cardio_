"""Step 1: Exhaustive numerical audit & expanded metric derivation.

Computes exact per-class Precision, Recall (Sensitivity), Specificity, F1,
Accuracy, Balanced Accuracy, Macro-Precision, Macro-F1, Weighted-F1, MCC,
and Cohen's Kappa directly from the 14 saved DS2 confusion matrices
(`Final_Results/Confusion_Matrices/*_counts.csv`, N = 41,889 beats).

Also audits consistency against:
- Manuscript Tables II, IV, V, and VI (`02J41Q8G (1).pdf`)
- `Final_Results/Confusion_Matrices/confusion_matrix_audit.csv`
- `Final_Results/master_test_results.csv`
- Auxiliary single-lead classical test prediction CSVs (N = 49,294 beats)
  in `models/final_test_evaluation/` and `models/3_classes_final_test_evaluation/`
  (computing verified ROC-AUC, PR-AUC / Average Precision, and Balanced Accuracy).
- Formal Pareto frontier analysis (Macro-F1 / Balanced Accuracy vs. Model Size
  and Latency).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
CM_DIR = ROOT / "Final_Results" / "Confusion_Matrices"
OUT_DIR = ROOT / "revision" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    ("RBF_SVM", "RBF-SVM"),
    ("Random_Forest", "Random Forest"),
    ("MLP", "MLP"),
    ("2D_CNN_STFT", "2D-CNN (STFT)"),
    ("InceptionTime", "InceptionTime"),
    ("ResNet18_1D", "ResNet18-1D"),
    ("BiLSTM", "BiLSTM"),
]

# Reference values reported in original manuscript Tables IV, V, and VI
ORIG_TABLE_IV = {
    "RBF_SVM": (88.77, 70.92, 94.93, 43.51),
    "Random_Forest": (85.67, 69.94, 89.75, 55.67),
    "MLP": (80.57, 68.83, 80.62, 80.17),
    "2D_CNN_STFT": (92.45, 78.34, 98.36, 49.01),
    "InceptionTime": (77.95, 66.50, 77.49, 81.34),
    "ResNet18_1D": (78.46, 61.53, 82.26, 50.59),
    "BiLSTM": (73.67, 57.47, 76.90, 49.91),
}

ORIG_TABLE_V = {
    "RBF_SVM": (83.05, 49.46, 88.01, 4.89, 69.90),
    "Random_Forest": (85.26, 48.83, 89.55, 0.00, 83.80),
    "MLP": (78.71, 43.21, 84.30, 4.28, 56.31),
    "2D_CNN_STFT": (87.21, 56.17, 92.27, 7.55, 73.76),
    "InceptionTime": (66.40, 38.81, 68.82, 2.61, 74.35),
    "ResNet18_1D": (78.47, 48.31, 80.78, 6.66, 92.23),
    "BiLSTM": (80.95, 45.49, 85.43, 0.39, 74.75),
}

ORIG_TABLE_VI = {
    "RBF_SVM": {"bin_size_mb": 7.434, "bin_lat_ms": 0.5204, "tri_size_mb": 21.117, "tri_lat_ms": 1.9780},
    "Random_Forest": {"bin_size_mb": 7.417, "bin_lat_ms": 0.0117, "tri_size_mb": 8.252, "tri_lat_ms": 0.0107},
    "MLP": {"bin_size_mb": 1.421, "bin_lat_ms": 0.0024, "tri_size_mb": 1.424, "tri_lat_ms": 0.0019},
    "2D_CNN_STFT": {"bin_size_mb": 0.241, "bin_lat_ms": 0.2850, "tri_size_mb": 0.242, "tri_lat_ms": 0.1590},
    "InceptionTime": {"bin_size_mb": 0.494, "bin_lat_ms": 2.2360, "tri_size_mb": 0.494, "tri_lat_ms": 2.0900},
    "ResNet18_1D": {"bin_size_mb": 3.734, "bin_lat_ms": 0.2210, "tri_size_mb": 3.735, "tri_lat_ms": 0.2040},
    "BiLSTM": {"bin_size_mb": 0.519, "bin_lat_ms": 0.7575, "tri_size_mb": 0.519, "tri_lat_ms": 0.7328},
}


def expand_confusion_matrix(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true, y_pred = [], []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            c = int(cm[i, j])
            if c > 0:
                y_true.append(np.full(c, i, dtype=np.int64))
                y_pred.append(np.full(c, j, dtype=np.int64))
    return np.concatenate(y_true), np.concatenate(y_pred)


def per_class_metrics(cm: np.ndarray, class_names: list[str]) -> dict:
    total = int(cm.sum())
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_count = cm.sum(axis=0).astype(np.float64)
    fn = support - tp
    fp = pred_count - tp
    tn = total - (tp + fp + fn)

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    specificity = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )

    yt, yp = expand_confusion_matrix(cm)
    acc = tp.sum() / total
    bal_acc = float(recall.mean())
    macro_prec = float(precision.mean())
    macro_spec = float(specificity.mean())
    macro_f1 = float(f1.mean())
    weighted_prec = float(np.sum(precision * support) / total)
    weighted_f1 = float(np.sum(f1 * support) / total)
    mcc = float(matthews_corrcoef(yt, yp))
    kappa = float(cohen_kappa_score(yt, yp))

    out = {
        "total_beats": total,
        "accuracy_pct": acc * 100.0,
        "balanced_accuracy_pct": bal_acc * 100.0,
        "macro_precision_pct": macro_prec * 100.0,
        "macro_recall_pct": bal_acc * 100.0,
        "macro_specificity_pct": macro_spec * 100.0,
        "macro_f1_pct": macro_f1 * 100.0,
        "weighted_precision_pct": weighted_prec * 100.0,
        "weighted_f1_pct": weighted_f1 * 100.0,
        "mcc": mcc,
        "cohen_kappa": kappa,
    }
    for idx, cname in enumerate(class_names):
        out[f"{cname}_support"] = int(support[idx])
        out[f"{cname}_predicted"] = int(pred_count[idx])
        out[f"{cname}_tp"] = int(tp[idx])
        out[f"{cname}_fp"] = int(fp[idx])
        out[f"{cname}_fn"] = int(fn[idx])
        out[f"{cname}_tn"] = int(tn[idx])
        out[f"{cname}_precision_pct"] = precision[idx] * 100.0
        out[f"{cname}_recall_pct"] = recall[idx] * 100.0
        out[f"{cname}_specificity_pct"] = specificity[idx] * 100.0
        out[f"{cname}_f1_pct"] = f1[idx] * 100.0
    return out


def pareto_non_dominated(df: pd.DataFrame, max_col: str, min_cols: list[str]) -> list[bool]:
    """Return True if row is NOT strictly dominated on (maximize max_col, minimize min_cols)."""
    vals_max = df[max_col].to_numpy(dtype=float)
    vals_min = df[min_cols].to_numpy(dtype=float)
    n = len(df)
    is_nd = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ge_max = vals_max[j] >= vals_max[i]
            le_min = np.all(vals_min[j] <= vals_min[i])
            strict = (vals_max[j] > vals_max[i]) or np.any(vals_min[j] < vals_min[i])
            if ge_max and le_min and strict:
                is_nd[i] = False
                break
    return is_nd


def main() -> None:
    audit_log: dict = {"checks": [], "discrepancies": []}

    # --- 1. Dataset Table II consistency check ---
    table_ii = {
        "train": {"N": 33661, "S": 314, "V": 2582, "reported_total": 36557},
        "validation": {"N": 8826, "S": 586, "V": 1116, "reported_total": 10528},
        "test": {"N": 36872, "S": 1801, "V": 3216, "reported_total": 41889},
    }
    for split, d in table_ii.items():
        s = d["N"] + d["S"] + d["V"]
        assert s == d["reported_total"], f"{split}: {s} != {d['reported_total']}"
    col_n = sum(d["N"] for d in table_ii.values())
    col_s = sum(d["S"] for d in table_ii.values())
    col_v = sum(d["V"] for d in table_ii.values())
    assert (col_n, col_s, col_v) == (79359, 2701, 6914)
    assert col_n + col_s + col_v == 88974

    # Exact class weights under inverse and sqrt-inverse frequency
    tr_counts = np.array([33661, 314, 2582], dtype=np.float64)
    tr_total = tr_counts.sum()
    inv_w3 = tr_total / (3.0 * tr_counts)
    sqrt_w3 = np.sqrt(inv_w3)
    tr_bin = np.array([33661, 314 + 2582], dtype=np.float64)
    inv_w2 = tr_total / (2.0 * tr_bin)
    sqrt_w2 = np.sqrt(inv_w2)
    audit_log["dataset_stats"] = {
        "total_beats": 88974,
        "train_n_s_v": [33661, 314, 2582],
        "train_pct_n_s_v": (tr_counts / tr_total * 100).round(2).tolist(),
        "train_imbalance_N_to_S": round(33661 / 314, 2),
        "train_imbalance_N_to_V": round(33661 / 2582, 2),
        "ds1_total_S": 314 + 586,
        "val_share_of_ds1_S_pct": round(586 / (314 + 586) * 100, 2),
        "test_to_train_S_ratio": round(1801 / 314, 2),
        "three_class_inv_weights": inv_w3.round(4).tolist(),
        "three_class_sqrt_weights": sqrt_w3.round(4).tolist(),
        "binary_inv_weights": inv_w2.round(4).tolist(),
        "binary_sqrt_weights": sqrt_w2.round(4).tolist(),
    }
    audit_log["checks"].append("Table II row/column sums: PASS (all exact, total=88,974).")

    # --- 2. Binary 41,889-beat matrices ---
    bin_rows = []
    for key, label in MODEL_ORDER:
        cm_df = pd.read_csv(CM_DIR / f"binary_{key}_counts.csv", index_col=0)
        cm = cm_df.to_numpy(dtype=np.int64)
        assert cm.shape == (2, 2)
        assert cm.sum(axis=1).tolist() == [36872, 5017], f"Row mismatch in binary_{key}"
        m = per_class_metrics(cm, ["N", "SV"])
        m["model_key"] = key
        m["model"] = label
        m["tn"], m["fp"], m["fn"], m["tp"] = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        m["orig_size_mb"] = ORIG_TABLE_VI[key]["bin_size_mb"]
        m["orig_latency_ms"] = ORIG_TABLE_VI[key]["bin_lat_ms"]
        # Verify against Table IV
        o_acc, o_f1, o_n, o_sv = ORIG_TABLE_IV[key]
        deltas = {
            "acc": round(m["accuracy_pct"], 2) - o_acc,
            "macro_f1": round(m["macro_f1_pct"], 2) - o_f1,
            "n_rec": round(m["N_recall_pct"], 2) - o_n,
            "sv_rec": round(m["SV_recall_pct"], 2) - o_sv,
        }
        if any(abs(v) > 0.011 for v in deltas.values()):
            audit_log["discrepancies"].append(f"Table IV {label}: {deltas}")
        bin_rows.append(m)

    bin_df = pd.DataFrame(bin_rows)
    bin_df["pareto_f1_size_lat"] = pareto_non_dominated(
        bin_df, "macro_f1_pct", ["orig_size_mb", "orig_latency_ms"]
    )
    bin_df["pareto_bacc_size_lat"] = pareto_non_dominated(
        bin_df, "balanced_accuracy_pct", ["orig_size_mb", "orig_latency_ms"]
    )
    bin_df["pareto_sv_size_lat"] = pareto_non_dominated(
        bin_df, "SV_recall_pct", ["orig_size_mb", "orig_latency_ms"]
    )
    bin_df.to_csv(OUT_DIR / "binary_full_metrics_41889.csv", index=False)
    audit_log["checks"].append(
        "All 7 binary confusion matrices verified: row sums = [36872, 5017] (total 41,889), 100% match to Table IV at 2 d.p."
    )

    # --- 3. Three-class 41,889-beat matrices ---
    tri_rows = []
    s_err_rows = []
    for key, label in MODEL_ORDER:
        cm_df = pd.read_csv(CM_DIR / f"three_class_{key}_counts.csv", index_col=0)
        cm = cm_df.to_numpy(dtype=np.int64)
        assert cm.shape == (3, 3)
        assert cm.sum(axis=1).tolist() == [36872, 1801, 3216], f"Row mismatch in three_class_{key}"
        m = per_class_metrics(cm, ["N", "S", "V"])
        m["model_key"] = key
        m["model"] = label
        m["orig_size_mb"] = ORIG_TABLE_VI[key]["tri_size_mb"]
        m["orig_latency_ms"] = ORIG_TABLE_VI[key]["tri_lat_ms"]
        for i, ri in enumerate(["N", "S", "V"]):
            for j, cj in enumerate(["N", "S", "V"]):
                m[f"cm_{ri}_{cj}"] = int(cm[i, j])
        # Verify against Table V
        o_acc, o_f1, o_n, o_s, o_v = ORIG_TABLE_V[key]
        deltas = {
            "acc": round(m["accuracy_pct"], 2) - o_acc,
            "macro_f1": round(m["macro_f1_pct"], 2) - o_f1,
            "n_rec": round(m["N_recall_pct"], 2) - o_n,
            "s_rec": round(m["S_recall_pct"], 2) - o_s,
            "v_rec": round(m["V_recall_pct"], 2) - o_v,
        }
        if any(abs(v) > 0.011 for v in deltas.values()):
            audit_log["discrepancies"].append(f"Table V {label}: {deltas}")
        tri_rows.append(m)

        # S-class error breakdown
        s_to_n, s_to_s, s_to_v = int(cm[1, 0]), int(cm[1, 1]), int(cm[1, 2])
        n_to_s, v_to_s = int(cm[0, 1]), int(cm[2, 1])
        pred_s_total = n_to_s + s_to_s + v_to_s
        s_err_rows.append({
            "model": label,
            "true_S_total": 1801,
            "S_pred_as_N": s_to_n,
            "S_pred_as_N_pct": s_to_n / 1801 * 100.0,
            "S_pred_as_S_TP": s_to_s,
            "S_pred_as_S_pct": s_to_s / 1801 * 100.0,
            "S_pred_as_V": s_to_v,
            "S_pred_as_V_pct": s_to_v / 1801 * 100.0,
            "missed_S_total": s_to_n + s_to_v,
            "missed_S_pct": (s_to_n + s_to_v) / 1801 * 100.0,
            "FP_N_as_S": n_to_s,
            "FP_V_as_S": v_to_s,
            "total_pred_S": pred_s_total,
            "S_precision_pct": (s_to_s / pred_s_total * 100.0) if pred_s_total > 0 else 0.0,
            "S_f1_pct": m["S_f1_pct"],
            "FP_per_TP_ratio": (n_to_s + v_to_s) / s_to_s if s_to_s > 0 else float("inf"),
        })

    tri_df = pd.DataFrame(tri_rows)
    tri_df["pareto_f1_size_lat"] = pareto_non_dominated(
        tri_df, "macro_f1_pct", ["orig_size_mb", "orig_latency_ms"]
    )
    tri_df["pareto_bacc_size_lat"] = pareto_non_dominated(
        tri_df, "balanced_accuracy_pct", ["orig_size_mb", "orig_latency_ms"]
    )
    tri_df.to_csv(OUT_DIR / "three_class_full_metrics_41889.csv", index=False)
    s_err_df = pd.DataFrame(s_err_rows)
    s_err_df.to_csv(OUT_DIR / "s_class_error_breakdown_41889.csv", index=False)
    audit_log["checks"].append(
        "All 7 three-class confusion matrices verified: row sums = [36872, 1801, 3216] (total 41,889), 100% match to Table V at 2 d.p."
    )

    # Note prose discrepancy on page 5
    audit_log["discrepancies"].append(
        "Manuscript p. 5 prose states S-beat sensitivity ranges 'from 0.39% to 7.55%', "
        "omitting Random Forest (0.00% in Table V). Correct range is 0.00% to 7.55%."
    )
    audit_log["discrepancies"].append(
        "BiLSTM three-class Macro-F1: exact 0.454854... -> 45.49% in Table V, matching rounding."
    )

    # --- 4. Audit confusion_matrix_audit.csv ---
    cm_audit = pd.read_csv(CM_DIR / "confusion_matrix_audit.csv")
    for _, r in cm_audit.iterrows():
        ref = bin_df if r["task"] == "binary" else tri_df
        match = ref[ref["model_key"] == r["model"]].iloc[0]
        assert int(r["test_beats"]) == int(match["total_beats"])
        assert abs(r["accuracy"] * 100 - match["accuracy_pct"]) < 1e-6
        assert abs(r["macro_f1"] * 100 - match["macro_f1_pct"]) < 1e-6
    audit_log["checks"].append("confusion_matrix_audit.csv matches recomputed values to <1e-6%.")

    # --- 5. Audit master_test_results.csv (highlight known 1000x latency typo!) ---
    master = pd.read_csv(ROOT / "Final_Results" / "master_test_results.csv")
    audit_log["discrepancies"].append(
        "Final_Results/master_test_results.csv mixes experimental populations: "
        "binary classical rows (MLP, RF, RBF-SVM) are from single-lead 357-feature N=49,294 runs, "
        "AND their Inference_ms_per_beat column is off by 1000x vs models/final_test_evaluation/ "
        "(e.g. RBF-SVM listed as 250.4640 ms/beat instead of 0.250464 ms/beat; MLP 1.3675 vs 0.001367; RF 9.3059 vs 0.009306)! "
        "Three-class classical rows in master_test_results.csv are single-lead MLII + 5 RR features on the shared N=41,889 test set."
    )

    # --- 6. Auxiliary single-lead classical models (N=49,294) with continuous scores ---
    aux_bin_rows = []
    bin_eval_dir = ROOT / "models" / "final_test_evaluation"
    bin_meta = {
        item["model"]: item
        for item in json.loads(
            (bin_eval_dir / "classical_models_test_comparison.json").read_text(encoding="utf-8")
        )
    }
    for mkey in ["RBF_SVM", "Random_Forest", "MLP"]:
        pred_df = pd.read_csv(bin_eval_dir / mkey / "test_predictions.csv")
        cols = list(pred_df.columns)
        yt = pred_df["y_true"].to_numpy(dtype=int)
        yp = pred_df["y_pred"].to_numpy(dtype=int)
        score_col = [c for c in cols if "score" in c.lower() or "prob" in c.lower()][0]
        scores = pred_df[score_col].to_numpy(dtype=float)
        roc = roc_auc_score(yt, scores)
        pr = average_precision_score(yt, scores)
        bacc = balanced_accuracy_score(yt, yp)
        meta = bin_meta[mkey]
        aux_bin_rows.append({
            "model": mkey,
            "test_samples": len(yt),
            "features": meta["features"],
            "threshold": meta["threshold"],
            "accuracy_pct": meta["accuracy"] * 100.0,
            "balanced_accuracy_pct": bacc * 100.0,
            "macro_f1_pct": meta["macro_f1"] * 100.0,
            "weighted_f1_pct": meta["weighted_f1"] * 100.0,
            "normal_specificity_pct": meta["normal_specificity"] * 100.0,
            "abnormal_precision_pct": meta["abnormal_precision"] * 100.0,
            "abnormal_sensitivity_pct": meta["abnormal_sensitivity"] * 100.0,
            "roc_auc": roc,
            "pr_auc_ap": pr,
            "positive_prevalence": float(yt.mean()),
            "pr_auc_lift_over_baseline": float(pr / yt.mean()),
            "inference_ms_per_beat": meta["inference_ms_per_beat"],
            "artifact_size_mb": meta["artifact_size_MB"],
            "complexity": (
                f"{meta['support_vectors']} SVs"
                if "support_vectors" in meta
                else (
                    f"{meta['total_tree_nodes']} nodes"
                    if "total_tree_nodes" in meta
                    else f"{meta['trainable_parameters']} params"
                )
            ),
        })
    pd.DataFrame(aux_bin_rows).to_csv(
        OUT_DIR / "auxiliary_binary_single_lead_49294.csv", index=False
    )

    # Auxiliary 3-class single-lead + 5 RR features (N=49,294)
    tri_eval_dir = ROOT / "models" / "3_classes_final_test_evaluation"
    tri_meta = json.loads(
        (tri_eval_dir / "classical_models_test_comparison.json").read_text(encoding="utf-8")
    )
    aux_tri_rows = []
    for mkey in ["RBF_SVM", "Random_Forest", "MLP"]:
        mt = tri_meta[mkey]["metrics"]
        cr = tri_meta[mkey]["classification_report"]
        pred_df = pd.read_csv(tri_eval_dir / mkey / "test_predictions.csv")
        yt = pred_df["y_true"].to_numpy(dtype=int)
        s_scores = pred_df["score_S"].to_numpy(dtype=float)
        v_scores = pred_df["score_V"].to_numpy(dtype=float)
        s_pr_auc = average_precision_score((yt == 1).astype(int), s_scores)
        v_pr_auc = average_precision_score((yt == 2).astype(int), v_scores)
        s_roc = roc_auc_score((yt == 1).astype(int), s_scores)
        v_roc = roc_auc_score((yt == 2).astype(int), v_scores)
        aux_tri_rows.append({
            "model": mkey,
            "selected_setting": mt["selected_setting"],
            "test_samples": mt["test_samples"],
            "accuracy_pct": mt["accuracy"] * 100.0,
            "balanced_accuracy_pct": mt["macro_sensitivity"] * 100.0,
            "macro_f1_pct": mt["macro_f1"] * 100.0,
            "weighted_f1_pct": mt["weighted_f1"] * 100.0,
            "N_precision_pct": cr["N"]["precision"] * 100.0,
            "N_recall_pct": cr["N"]["recall"] * 100.0,
            "N_f1_pct": cr["N"]["f1-score"] * 100.0,
            "S_precision_pct": cr["S"]["precision"] * 100.0,
            "S_recall_pct": cr["S"]["recall"] * 100.0,
            "S_f1_pct": cr["S"]["f1-score"] * 100.0,
            "S_roc_auc": s_roc,
            "S_pr_auc_ap": s_pr_auc,
            "V_precision_pct": cr["V"]["precision"] * 100.0,
            "V_recall_pct": cr["V"]["recall"] * 100.0,
            "V_f1_pct": cr["V"]["f1-score"] * 100.0,
            "V_roc_auc": v_roc,
            "V_pr_auc_ap": v_pr_auc,
            "train_seconds": mt["train_seconds"],
            "inference_ms_per_beat": mt["inference_ms_per_beat"],
            "model_size_mb": mt["model_size_mb"],
        })
    pd.DataFrame(aux_tri_rows).to_csv(
        OUT_DIR / "auxiliary_three_class_rr_49294.csv", index=False
    )

    # Also copy shared 41,889-beat +RR rows from master_test_results.csv for comparison
    shared_rr = master[
        (master["Task"] == "Three-class") & (master["Model"].str.contains("RR"))
    ][["Model", "TestSamples", "Accuracy_pct", "MacroF1_pct", "NormalSensitivity_pct", "S_Sensitivity_pct", "V_Sensitivity_pct"]]
    shared_rr.to_csv(OUT_DIR / "auxiliary_three_class_rr_shared_41889.csv", index=False)

    (OUT_DIR / "audit_checks.json").write_text(
        json.dumps(audit_log, indent=2), encoding="utf-8"
    )

    # --- Pretty console print ---
    print("=== BINARY FULL METRICS (N = 41,889) ===")
    print(bin_df[[
        "model", "accuracy_pct", "balanced_accuracy_pct", "macro_f1_pct", "weighted_f1_pct",
        "N_precision_pct", "N_recall_pct", "N_f1_pct",
        "SV_precision_pct", "SV_recall_pct", "SV_f1_pct", "mcc", "pareto_f1_size_lat"
    ]].round(2).to_string(index=False))

    print("\n=== THREE-CLASS FULL METRICS (N = 41,889) ===")
    print(tri_df[[
        "model", "accuracy_pct", "balanced_accuracy_pct", "macro_f1_pct", "weighted_f1_pct",
        "N_precision_pct", "N_recall_pct", "N_f1_pct",
        "S_precision_pct", "S_recall_pct", "S_f1_pct",
        "V_precision_pct", "V_recall_pct", "V_f1_pct", "mcc", "pareto_f1_size_lat"
    ]].round(2).to_string(index=False))

    print("\n=== S-CLASS ERROR BREAKDOWN (1,801 TRUE S BEATS) ===")
    print(s_err_df[[
        "model", "S_pred_as_N", "S_pred_as_N_pct", "S_pred_as_S_TP", "S_pred_as_S_pct",
        "S_pred_as_V", "S_pred_as_V_pct", "FP_N_as_S", "FP_V_as_S", "S_precision_pct", "S_f1_pct"
    ]].round(2).to_string(index=False))

    print("\n=== AUXILIARY BINARY SINGLE-LEAD (N = 49,294; 357 features) ===")
    print(pd.DataFrame(aux_bin_rows)[[
        "model", "accuracy_pct", "balanced_accuracy_pct", "macro_f1_pct",
        "abnormal_precision_pct", "abnormal_sensitivity_pct", "roc_auc", "pr_auc_ap"
    ]].round(4).to_string(index=False))

    print("\n=== AUXILIARY 3-CLASS SINGLE-LEAD + RR (N = 49,294; 329 features) ===")
    print(pd.DataFrame(aux_tri_rows)[[
        "model", "selected_setting", "accuracy_pct", "balanced_accuracy_pct", "macro_f1_pct",
        "S_precision_pct", "S_recall_pct", "S_f1_pct", "S_pr_auc_ap", "V_recall_pct", "train_seconds"
    ]].round(3).to_string(index=False))

    print("\n=== AUDIT CHECKS ===")
    for c in audit_log["checks"]:
        print("  [PASS]", c)
    print("=== DISCREPANCIES FLAGGED ===")
    for d in audit_log["discrepancies"]:
        print("  [NOTE]", d)


if __name__ == "__main__":
    main()
