#!/usr/bin/env python3
"""Compute metrics from the host firmware-kernel evaluation and render figures.

Inputs (produced by run pipeline):
  esp32_deploy/exports/<task>/eval/per_beat_predictions.csv
  esp32_deploy/exports/<task>/eval/logits_<mode>.bin
  esp32_deploy/exports/<task>/logs/embedded_beats_selection.csv
  esp32_deploy/artifacts/<task>/train_summary.json
  esp32_deploy/artifacts/test_data/test_meta.json

Outputs:
  esp32_deploy/results/results.json
  esp32_deploy/results/figures/*.png (+ .pdf)
  esp32_deploy/results/summary_tables/*.csv
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)

DEPLOY = Path(__file__).resolve().parent
TASKS = ["three_class", "binary"]
TASK_LABEL = {"three_class": "3-class (N/S/V)", "binary": "Binary (N vs S+V)"}
CLASS_NAMES = {"three_class": ["N", "S", "V"], "binary": ["N", "ABNORMAL"]}
MODES = ["mlp_fp32", "mlp_int8", "cnn_fp32", "cnn_int8"]
MODE_LABEL = {
    "mlp_fp32": "MLP FP32",
    "mlp_int8": "MLP INT8",
    "cnn_fp32": "2D-CNN FP32",
    "cnn_int8": "2D-CNN INT8",
}


def binary_truth(y3: np.ndarray) -> np.ndarray:
    return (y3 > 0).astype(int)


def safe_auc(y, p):
    try:
        if len(np.unique(y)) < 2:
            return float("nan")
        if p.shape[1] == 2:
            return float(roc_auc_score(y, p[:, 1]))
        return float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    except Exception:
        return float("nan")


def safe_prauc(y, p):
    try:
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(average_precision_score(y, p, average="macro"))
    except Exception:
        return float("nan")


def metrics(y: np.ndarray, pred: np.ndarray, prob: np.ndarray, classes: list[str]) -> dict:
    nc = len(classes)
    cm = confusion_matrix(y, pred, labels=list(range(nc)))
    pr, rc, f1, sup = precision_recall_fscore_support(
        y, pred, labels=list(range(nc)), zero_division=0
    )
    per_class = {}
    for i, name in enumerate(classes):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        per_class[name] = {
            "support": int(sup[i]),
            "precision_pct": 100.0 * prec,
            "sensitivity_recall_pct": 100.0 * sens,
            "specificity_pct": 100.0 * spec,
            "f1_pct": 100.0 * float(f1[i]),
        }
    return {
        "n": int(len(y)),
        "accuracy_pct": 100.0 * float(accuracy_score(y, pred)),
        "macro_f1_pct": 100.0 * float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1_pct": 100.0 * float(f1_score(y, pred, average="weighted", zero_division=0)),
        "balanced_accuracy_pct": 100.0 * float(balanced_accuracy_score(y, pred)),
        "cohen_kappa": float(cohen_kappa_score(y, pred)),
        "roc_auc_ovr_macro": safe_auc(y, prob),
        "pr_auc_macro": safe_prauc(y, prob),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized_pct": (
            100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ).tolist(),
    }


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_eval(task: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    ev = DEPLOY / "exports" / task / "eval"
    df = pd.read_csv(ev / "per_beat_predictions.csv")
    logits = {}
    for m in MODES:
        nc = 3 if task == "three_class" else 2
        arr = np.fromfile(ev / f"logits_{m}.bin", dtype=np.float32)
        logits[m] = arr.reshape(-1, nc)
    return df, logits


def footprint(task: str) -> dict:
    nc = 3 if task == "three_class" else 2
    mlp_int8 = (128 * 648 + 128 * 4 + 64 * 128 + 64 * 4 + nc * 64 + nc * 4
                + 128 * 4 + 64 * 4 + nc * 4 + 3 * 648 * 4)
    cnn_int8 = (16 * 2 * 9 + 16 * 4 + 32 * 16 * 9 + 32 * 4
                + 64 * 32 * 9 + 64 * 4 + 64 * 64 * 9 + 64 * 4
                + nc * 64 + nc * 4 + 16 * 4 + 32 * 4 + 64 * 4 + 64 * 4
                + 2 * 4 * 4)
    mlp_macs = 648 * 128 + 128 * 64 + 64 * nc
    cnn_macs = 16 * 2 * 9 * 32 * 32 + 32 * 16 * 9 * 16 * 16 + \
        64 * 32 * 9 * 8 * 8 + 64 * 64 * 9 * 4 * 4 + 64 * nc
    return {
        "mlp_int8_payload_bytes": int(mlp_int8),
        "cnn_int8_payload_bytes": int(cnn_int8),
        "mlp_macs_per_beat": int(mlp_macs),
        "cnn_macs_per_beat": int(cnn_macs),
    }


def make_figures(results: dict, figdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "figure.dpi": 200, "savefig.bbox": "tight",
    })
    # Colorblind-friendly
    c_mlp = "#4C72B0"
    c_cnn = "#DD8452"
    c_fp32 = "#9ecae1"
    c_int8 = "#08519c"

    def save(fig, name):
        fig.savefig(figdir / f"{name}.png", dpi=200)
        fig.savefig(figdir / f"{name}.pdf")
        plt.close(fig)

    # ---- Figure 1: accuracy & macro-F1, full DS2 ----
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2))
    for ti, task in enumerate(TASKS):
        for mi, metric in enumerate(["accuracy_pct", "macro_f1_pct"]):
            ax = axes[mi, ti]
            labels, values, colors = [], [], []
            for mode, color in [("mlp_fp32", c_fp32), ("mlp_int8", c_mlp),
                                ("cnn_fp32", "#fdd0a2"), ("cnn_int8", c_cnn)]:
                v = results["tasks"][task]["models"][mode]["full_ds2"][metric]
                labels.append(MODE_LABEL[mode].replace("2D-CNN", "CNN"))
                values.append(v)
                colors.append(color)
            bars = ax.bar(range(4), values, color=colors, width=0.72)
            ax.set_ylim(0, 100)
            ax.set_xticks(range(4))
            ax.set_xticklabels(labels, rotation=20, ha="right")
            ax.set_title(f"{TASK_LABEL[task]} — {'Accuracy' if mi == 0 else 'Macro-F1'}")
            ax.set_ylabel("%")
            ax.grid(axis="y", alpha=0.25)
            for b, v in zip(bars, values):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=8)
    fig.suptitle("Full DS2 test (N=41,889) through firmware kernels on host", fontsize=11)
    fig.tight_layout()
    save(fig, "fig1_full_ds2_accuracy_macro_f1")

    # ---- Figure 2: INT8 confusion matrices ----
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 8.0))
    for ti, task in enumerate(TASKS):
        names = CLASS_NAMES[task]
        for mi, model in enumerate(["mlp_int8", "cnn_int8"]):
            ax = axes[ti, mi]
            m = results["tasks"][task]["models"][model]["full_ds2"]
            cm = np.asarray(m["confusion_matrix"], dtype=float)
            cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
            im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
            ax.set_xticks(range(len(names)))
            ax.set_yticks(range(len(names)))
            ax.set_xticklabels(names)
            ax.set_yticklabels(names)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"{TASK_LABEL[task]}\n{MODE_LABEL[model]} (Acc {m['accuracy_pct']:.1f}%)")
            for i in range(len(names)):
                for j in range(len(names)):
                    ax.text(j, i, f"{int(cm[i, j])}\n({cmn[i, j]:.1f}%)",
                            ha="center", va="center", fontsize=8,
                            color="white" if cmn[i, j] > 55 else "black")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% of true class")
    fig.suptitle("INT8 confusion matrices — firmware arithmetic, full DS2", fontsize=11)
    fig.tight_layout()
    save(fig, "fig2_int8_confusion_matrices")

    # ---- Figure 3: per-class sensitivity (INT8) ----
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    for ax, task in zip(axes, TASKS):
        names = CLASS_NAMES[task]
        x = np.arange(len(names))
        w = 0.36
        for k, (model, color) in enumerate([("mlp_int8", c_mlp), ("cnn_int8", c_cnn)]):
            vals = [results["tasks"][task]["models"][model]["full_ds2"]["per_class"][n]
                    ["sensitivity_recall_pct"] for n in names]
            b = ax.bar(x + (k - 0.5) * w, vals, w, label=MODE_LABEL[model], color=color)
            for bb, v in zip(b, vals):
                ax.text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.0f}",
                        ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Sensitivity / recall (%)")
        ax.set_title(TASK_LABEL[task])
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Per-class sensitivity — INT8 on full DS2", fontsize=11)
    fig.tight_layout()
    save(fig, "fig3_int8_per_class_sensitivity")

    # ---- Figure 4: INT8 vs FP32 agreement + subset accuracy ----
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    for ax, key, title in [
        (axes[0], "agreement_with_fp32_pct", "INT8 vs FP32 pred. agreement (full DS2)"),
        (axes[1], "embedded_subset_60_accuracy_pct", "Embedded 60-beat subset accuracy (INT8)"),
    ]:
        labels, vals, colors = [], [], []
        for task in TASKS:
            for model, color in [("mlp_int8", c_mlp), ("cnn_int8", c_cnn)]:
                m = results["tasks"][task]["models"][model]
                if key == "agreement_with_fp32_pct":
                    v = m[key]
                else:
                    v = m["embedded_subset_60"]["accuracy_pct"]
                labels.append(f"{'3C' if task=='three_class' else 'BIN'}\n{MODE_LABEL[model]}")
                vals.append(v)
                colors.append(color)
        bars = ax.bar(range(len(vals)), vals, color=colors)
        ax.set_ylim(0, 105)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel("%")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig4_agreement_and_subset")

    # ---- Figure 5: footprint + MACs ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    fp = results["footprint"]
    labels = ["MLP INT8\npayload", "2D-CNN INT8\npayload"]
    vals = [fp["mlp_int8_payload_bytes"] / 1024, fp["cnn_int8_payload_bytes"] / 1024]
    b = axes[0].bar(labels, vals, color=[c_mlp, c_cnn])
    axes[0].set_ylabel("KiB")
    axes[0].set_title("INT8 model payload (weights + scales + biases + preprocessing)")
    axes[0].grid(axis="y", alpha=0.25)
    for bb, v in zip(b, vals):
        axes[0].text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.1f} KiB", ha="center", fontsize=8)
    vals2 = [fp["mlp_macs_per_beat"] / 1e3, fp["cnn_macs_per_beat"] / 1e6]
    labels2 = ["MLP\n(kMAC)", "2D-CNN\n(MMAC)"]
    b = axes[1].bar(labels2, vals2, color=[c_mlp, c_cnn])
    axes[1].set_ylabel("MACs per beat (mixed units)")
    axes[1].set_title("Compute per beat")
    axes[1].grid(axis="y", alpha=0.25)
    for bb, v in zip(b, vals2):
        axes[1].text(bb.get_x() + bb.get_width() / 2, v * 1.02, f"{v:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    save(fig, "fig5_int8_footprint")

    # ---- Figure 6: ROC curves (INT8, one-vs-rest) ----
    from sklearn.metrics import roc_curve, auc
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    for ax, task in zip(axes, TASKS):
        names = CLASS_NAMES[task]
        df, logits = load_eval(task)
        ytrue3 = df["true"].to_numpy()
        ytrue = ytrue3 if task == "three_class" else binary_truth(ytrue3)
        colors = ["#1b9e77", "#d95f02", "#7570b3"]
        for model, ls in [("mlp_int8", "--"), ("cnn_int8", "-")]:
            prob = softmax(logits[model])
            for ci, name in enumerate(names):
                ybin = (ytrue == ci).astype(int)
                fpr, tpr, _ = roc_curve(ybin, prob[:, ci])
                ax.plot(fpr, tpr, ls=ls, color=colors[ci], lw=1.4,
                        label=f"{MODE_LABEL[model]} {name} (AUC {auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], color="gray", lw=0.6, ls=":")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(f"{TASK_LABEL[task]} — INT8 ROC (OvR)")
        ax.legend(fontsize=6.2, frameon=False, loc="lower right")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    save(fig, "fig6_int8_roc_curves")

    # ---- Figure 7: dashboard ----
    fig = plt.figure(figsize=(12.0, 7.2))
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(2)
    for k, (mode, lab, col) in enumerate([("mlp_int8", "MLP INT8", c_mlp),
                                         ("cnn_int8", "2D-CNN INT8", c_cnn)]):
        vals = [results["tasks"][t]["models"][mode]["full_ds2"]["accuracy_pct"] for t in TASKS]
        ax.bar(x + (k - 0.5) * 0.35, vals, 0.35, label=lab, color=col)
    ax.set_xticks(x); ax.set_xticklabels(["3-class", "Binary"])
    ax.set_ylim(0, 100); ax.set_title("Accuracy (full DS2)"); ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax = fig.add_subplot(gs[0, 1])
    for k, (mode, lab, col) in enumerate([("mlp_int8", "MLP INT8", c_mlp),
                                         ("cnn_int8", "2D-CNN INT8", c_cnn)]):
        vals = [results["tasks"][t]["models"][mode]["full_ds2"]["macro_f1_pct"] for t in TASKS]
        ax.bar(x + (k - 0.5) * 0.35, vals, 0.35, label=lab, color=col)
    ax.set_xticks(x); ax.set_xticklabels(["3-class", "Binary"])
    ax.set_ylim(0, 100); ax.set_title("Macro-F1 (full DS2)"); ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax = fig.add_subplot(gs[0, 2])
    for k, (mode, lab, col) in enumerate([("mlp_int8", "MLP INT8", c_mlp),
                                         ("cnn_int8", "2D-CNN INT8", c_cnn)]):
        vals = [results["tasks"][t]["models"][mode]["agreement_with_fp32_pct"] for t in TASKS]
        ax.bar(x + (k - 0.5) * 0.35, vals, 0.35, label=lab, color=col)
    ax.set_xticks(x); ax.set_xticklabels(["3-class", "Binary"])
    ax.set_ylim(0, 100); ax.set_title("INT8 vs FP32 agreement"); ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    for ti, task in enumerate(TASKS):
        ax = fig.add_subplot(gs[1, ti])
        names = CLASS_NAMES[task]
        m = results["tasks"][task]["models"]["cnn_int8"]["full_ds2"]
        cm = np.asarray(m["confusion_matrix"], float)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names); ax.set_yticklabels(names)
        ax.set_title(f"2D-CNN INT8 CM — {TASK_LABEL[task]}", fontsize=9)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{cmn[i,j]:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 55 else "black")
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    fp = results["footprint"]
    txt = (
        "ESP32-S3-N16R8 target\n"
        "16 MB flash / 8 MB PSRAM / 240 MHz\n\n"
        f"MLP INT8 payload: {fp['mlp_int8_payload_bytes']/1024:.1f} KiB\n"
        f"2D-CNN INT8 payload: {fp['cnn_int8_payload_bytes']/1024:.1f} KiB\n"
        f"MLP MACs/beat: {fp['mlp_macs_per_beat']:,}\n"
        f"2D-CNN MACs/beat: {fp['cnn_macs_per_beat']:,}\n\n"
        "Evidence: host execution of the exact\n"
        "firmware C kernels on full DS2.\n"
        "On-device latency/memory: see\n"
        "device_capture section (requires COM)."
    )
    ax.text(0.02, 0.98, txt, va="top", fontsize=8, family="monospace")
    fig.suptitle("CARDIO ESP32-S3 INT8 deployment — result dashboard", fontsize=13)
    save(fig, "fig7_dashboard")


def main() -> int:
    global TASKS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=None,
                    help="Tasks to analyze (default: those with an eval CSV)")
    ap.add_argument("--device-json", type=Path, default=None,
                    help="Optional JSON with real device capture results")
    args = ap.parse_args()

    available = [t for t in TASKS
                 if (DEPLOY / "exports" / t / "eval" / "per_beat_predictions.csv").exists()]
    if args.tasks:
        TASKS = args.tasks
    else:
        TASKS = available
        if not TASKS:
            raise SystemExit("No task evaluation found; run run_all.py first.")
    print("Analyzing tasks:", TASKS)

    resdir = DEPLOY / "results"
    figdir = resdir / "figures"
    tabdir = resdir / "summary_tables"
    figdir.mkdir(parents=True, exist_ok=True)
    tabdir.mkdir(parents=True, exist_ok=True)

    testmeta = json.loads((DEPLOY / "artifacts" / "test_data" / "test_meta.json").read_text())
    results = {
        "project": "CARDIO — ECG arrhythmia classification on ESP32-S3",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repository": "https://github.com/janakisingh-bme/CARDIO",
        "device_target": {
            "board": "ESP32-S3-N16R8",
            "cpu_mhz": 240,
            "flash_mb": 16,
            "psram_mb": 8,
            "framework": "Arduino (PlatformIO), -O3",
        },
        "dataset": {
            "name": "MIT-BIH Arrhythmia Database",
            "protocol": "record-wise DS1 train/val, DS2 test",
            "leads": ["MLII", "V1"],
            "window_samples": 324,
            "sampling_rate_hz": 360,
            **testmeta,
        },
        "evaluation_levels": {
            "full_ds2_host_kernels": (
                "All 41,889 DS2 beats executed on the host x86 CPU through the EXACT "
                "firmware C kernels (ecg_kernels.h + exported INT8/FP32 headers). "
                "This verifies model+quantization arithmetic, not ESP32 timing."
            ),
            "embedded_subset_60": (
                "The exact 60-beat stratified DS2 subset embedded in the firmware "
                "(20/class), evaluated through the same host kernels. When the board "
                "is flashed, its SUMMARY subset_correct/agree_pc should match these."
            ),
            "device_capture": (
                "Real ESP32-S3 serial log (META/SUMMARY/t_pre_us/t_inf_us). "
                "Null until a board is attached and capture_com6.py is run."
            ),
        },
        "models": {},
        "tasks": {},
        "footprint": {},
        "device_capture": None,
        "notes": [
            "INT8 uses per-output-channel symmetric weight quantization and "
            "training-only calibrated activation scales (max_abs/127).",
            "The 2D-CNN input is a 2x32x32 log-magnitude STFT (n_fft=64, hop=16).",
            "Accuracy on the small 60-beat embedded subset is only a sanity check; "
            "the full-DS2 result is the meaningful performance number.",
            "Metrics come from exact firmware kernels on host; ESP32 latency, heap, "
            "and power require physical capture (device_capture is null here).",
        ],
    }
    results["footprint"] = footprint("three_class")

    summary_rows = []
    for task in TASKS:
        names = CLASS_NAMES[task]
        df, logits = load_eval(task)
        y3 = df["true"].to_numpy()
        ytrue = y3 if task == "three_class" else binary_truth(y3)
        ts = json.loads((DEPLOY / "artifacts" / task / "train_summary.json").read_text())
        sel = pd.read_csv(DEPLOY / "exports" / task / "logs" / "embedded_beats_selection.csv")
        sub_idx = sel["ds2_index"].to_numpy()

        taskres = {
            "classes": names,
            "training": ts,
            "models": {},
        }
        for mode in MODES:
            pred = df[mode].to_numpy()
            prob = softmax(logits[mode])
            mfull = metrics(ytrue, pred, prob, names)
            msub = metrics(ytrue[sub_idx], pred[sub_idx], prob[sub_idx], names)
            other = "cnn_fp32" if mode.startswith("cnn") else "mlp_fp32"
            agree = float((pred == df[other].to_numpy()).mean() * 100.0)
            taskres["models"][mode] = {
                "precision": "INT8" if mode.endswith("int8") else "FP32",
                "full_ds2": mfull,
                "embedded_subset_60": msub,
                "embedded_subset_60_accuracy_pct": msub["accuracy_pct"],
                "agreement_with_fp32_pct": agree,
                "macs_per_beat": footprint(task)["mlp_macs_per_beat"]
                if mode.startswith("mlp") else footprint(task)["cnn_macs_per_beat"],
                "int8_payload_bytes": footprint(task)["mlp_int8_payload_bytes"]
                if mode.startswith("mlp") else footprint(task)["cnn_int8_payload_bytes"],
            }
            summary_rows.append({
                "task": task, "mode": mode,
                "accuracy_pct": mfull["accuracy_pct"],
                "macro_f1_pct": mfull["macro_f1_pct"],
                "balanced_accuracy_pct": mfull["balanced_accuracy_pct"],
                "roc_auc_ovr_macro": mfull["roc_auc_ovr_macro"],
                **{f"recall_{c}_pct": mfull["per_class"][c]["sensitivity_recall_pct"]
                   for c in names},
                "subset60_accuracy_pct": msub["accuracy_pct"],
                "agreement_with_fp32_pct": agree,
            })
        results["tasks"][task] = taskres

    results["models"] = {
        "mlp": {"architecture": "648 -> 128 -> 64 -> C, ReLU",
                "int8_payload_bytes": results["footprint"]["mlp_int8_payload_bytes"],
                "macs_per_beat": results["footprint"]["mlp_macs_per_beat"]},
        "cnn2d_stft": {"architecture": "2x32x32 -> Conv16/32/64/64 (3x3, BN folded) -> GAP -> C",
                       "int8_payload_bytes": results["footprint"]["cnn_int8_payload_bytes"],
                       "macs_per_beat": results["footprint"]["cnn_macs_per_beat"]},
    }

    if args.device_json and args.device_json.exists():
        device = json.loads(args.device_json.read_text())
        results["device_capture"] = device
        results["notes"].append("Device capture merged from real serial log analysis.")
    else:
        results["device_capture"] = {
            "status": "PENDING",
            "reason": "No ESP32-S3 serial port was available in this session.",
            "how_to": [
                "Connect the ESP32-S3-N16R8 over USB.",
                "Build/flash: see esp32_deploy/README_DEPLOY.md.",
                "Capture: python esp32_com6_kit/capture_com6.py --port COMx "
                "--out esp32_deploy/device_logs/<model>_run1.csv (x3)",
                "Analyze: python esp32_com6_kit/analysis/analyze_logs.py "
                "--logs esp32_deploy/device_logs --out esp32_deploy/results/device_summary",
            ],
            "firmware_binaries": [],
        }

    (resdir / "results.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(summary_rows).to_csv(tabdir / "full_results.csv", index=False)

    # Per-class long table
    rows = []
    for task in TASKS:
        for mode in MODES:
            for cls, mm in results["tasks"][task]["models"][mode]["full_ds2"]["per_class"].items():
                rows.append(dict(task=task, mode=mode, cls=cls, **mm))
    pd.DataFrame(rows).to_csv(tabdir / "per_class_metrics.csv", index=False)

    make_figures(results, figdir)
    print(f"Wrote {resdir/'results.json'}")
    print(f"Wrote {len(list(figdir.glob('*.png')))} PNG figures to {figdir}")
    for task in TASKS:
        for mode in MODES:
            m = results["tasks"][task]["models"][mode]["full_ds2"]
            print(f"  {task:12s} {mode:9s} acc={m['accuracy_pct']:6.2f}% "
                  f"MF1={m['macro_f1_pct']:6.2f}% AUC={m['roc_auc_ovr_macro']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
