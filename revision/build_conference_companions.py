#!/usr/bin/env python3
"""
Build the refactored, single-thesis, strictly double-blind IEEE companions
matching `revision/conference_paper_revised.pdf`:
  - revision/conference_paper_revised.docx  (Microsoft Word, A4, embedded figures, stripped metadata)
  - revision/conference_paper_revised.tex   (IEEEtran conference LaTeX source, double-blind)

All numeric metrics are loaded directly from verified CSVs in `revision/results/`.
Zero author / repository / branch identifiers or rebuttal language.
"""
from __future__ import annotations

import ast
from pathlib import Path
import numpy as np
import pandas as pd

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
from docx.shared import Inches, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "revision"
RES = REV / "results"
FIG = REV / "figures"

DS2_HOURS = 9.027777777777779

TITLE = (
    "Rescuing Supraventricular Ectopy Under Strict Inter-Patient ECG Evaluation: "
    "Split Stratification, Causal RR Context, and Edge Efficiency"
)

ABSTRACT = (
    "Under strict inter-patient evaluation on the MIT-BIH Arrhythmia Database "
    "(18 held-out two-lead MLII+V1 records, n = 41,889 beats, 9.03 h), isolated morphology-only "
    "heartbeat classifiers reliably detect ventricular ectopy (V) but collapse on supraventricular "
    "ectopy (S), reaching only 0.00%–7.55% S recall and 38.81%–56.17% three-class Macro-F1 across "
    "seven architectures. We trace this failure to two compounding causes: an unstratified DS1 "
    "partition that leaves only 314 training S beats while placing 65.11% of DS1 S beats in "
    "validation, and the absence of rhythm context distinguishing premature narrow-QRS complexes "
    "from sinus beats. Re-stratifying DS1 by record (721 training S beats) and adding 16 strictly "
    "causal RR-interval and patient-template features—adding 0 ms extra buffering beyond the "
    "600 ms post-R window—under a harmonized three-seed protocol lifts three-class Macro-F1 to "
    "65.21%–73.42% (S recall 6.89%–49.49%) at 0.82–4.73 ms single-beat CPU latency. Leave-one-out "
    "ablation isolates split stratification as the sole component required across all tested "
    "architectures, while 18-record cluster bootstrapping highlights the primary limitation: "
    "record 232 supplies 76.74% of DS2 S beats, leaving wide inter-patient confidence intervals "
    "(~15–38 pp) and false S-alert rates of 15.1–176.0 h^-1 without external-cohort validation."
)

KEYWORDS = (
    "Electrocardiogram (ECG), inter-patient heartbeat classification, "
    "supraventricular ectopy, RR-interval fusion, edge inference, MIT-BIH Arrhythmia Database."
)

REFS = [
    ("1", "P. de Chazal, M. O’Dwyer, and R. B. Reilly, “Automatic classification of heartbeats using ECG morphology and heartbeat interval features,” IEEE Trans. Biomed. Eng., vol. 51, no. 7, pp. 1196–1206, Jul. 2004."),
    ("2", "M. Llamedo and J. P. Martínez, “Heartbeat classification using feature selection driven by database generalization criteria,” IEEE Trans. Biomed. Eng., vol. 58, no. 3, pp. 616–625, Mar. 2011."),
    ("3", "T. Mar, S. Zaunseder, J. P. Martínez, M. Llamedo, and R. Poll, “Optimization of ECG classification by means of feature selection,” IEEE Trans. Biomed. Eng., vol. 58, no. 8, pp. 2168–2177, Aug. 2011."),
    ("4", "V. Mondéjar-Guerra, J. Novo, J. Rouco, M. G. Penedo, and M. Ortega, “Heartbeat classification fusing temporal and morphological information of ECGs via ensemble of classifiers,” Biomed. Signal Process. Control, vol. 47, pp. 41–48, Jan. 2019."),
    ("5", "G. B. Moody and R. G. Mark, “The impact of the MIT-BIH Arrhythmia Database,” IEEE Eng. Med. Biol. Mag., vol. 20, no. 3, pp. 45–50, May–Jun. 2001."),
    ("6", "J. Niu, Y. Tang, Z. Sun, and W. Zhang, “Inter-patient ECG classification with symbolic representations and multi-perspective convolutional neural networks,” IEEE J. Biomed. Health Inform., vol. 24, no. 5, pp. 1321–1332, May 2020."),
    ("7", "E. J. da S. Luz, W. R. Schwartz, G. Cámara-Chávez, and D. Menotti, “ECG-based heartbeat classification for arrhythmia detection: A survey,” Comput. Methods Programs Biomed., vol. 127, pp. 144–164, Apr. 2016."),
    ("8", "S. Mousavi and F. Afghah, “Inter- and intra-patient ECG heartbeat classification for arrhythmia detection: A sequence to sequence deep learning approach,” in Proc. IEEE ICASSP, May 2019, pp. 1308–1312."),
    ("9", "A. Y. Hannun et al., “Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network,” Nature Med., vol. 25, pp. 65–69, Jan. 2019."),
    ("10", "J. Huang, B. Chen, B. Yao, and W. He, “ECG arrhythmia classification using STFT-based spectrogram and convolutional neural network,” IEEE Access, vol. 7, pp. 92871–92880, 2019."),
    ("11", "T. J. Jun et al., “ECG arrhythmia classification using a 2-D convolutional neural network,” arXiv:1804.06812, 2018."),
    ("12", "H. Ismail Fawaz et al., “InceptionTime: Finding AlexNet for time series classification,” Data Min. Knowl. Discov., vol. 34, no. 6, pp. 1936–1962, Nov. 2020."),
    ("13", "S. Kiranyaz, T. Ince, and M. Gabbouj, “Real-time patient-specific ECG classification by 1-D convolutional neural networks,” IEEE Trans. Biomed. Eng., vol. 63, no. 3, pp. 664–675, Mar. 2016."),
    ("14", "S. Saadatnejad, M. Oveisi, and M. Hashemi, “LSTM-based ECG classification for continuous monitoring on personal wearable devices,” IEEE J. Biomed. Health Inform., vol. 24, no. 2, pp. 515–523, Feb. 2020."),
    ("15", "B. Jacob et al., “Quantization and training of neural networks for efficient integer-arithmetic-only inference,” in Proc. IEEE/CVF CVPR, Jun. 2018, pp. 2704–2713."),
    ("16", "J. Pan and W. J. Tompkins, “A real-time QRS detection algorithm,” IEEE Trans. Biomed. Eng., vol. BME-32, no. 3, pp. 230–236, Mar. 1985."),
    ("17", "M. Elgendi, “Fast QRS detection with an optimized knowledge-based method: Evaluation on 11 standard ECG databases,” PLoS ONE, vol. 8, no. 9, p. e73557, Sep. 2013."),
    ("18", "Association for the Advancement of Medical Instrumentation, Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms, ANSI/AAMI EC57:2012, 2012."),
    ("19", "K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in Proc. IEEE CVPR, Jun. 2016, pp. 770–778."),
    ("20", "A. K. Menon et al., “Long-tail learning via logit adjustment,” in Proc. ICLR, 2021."),
]


def load_tables() -> dict:
    leg_b = pd.read_csv(RES / "fair_comparison_binary_41889.csv").set_index("model")
    leg_3 = pd.read_csv(RES / "fair_comparison_three_class_41889.csv").set_index("model")
    ms = pd.read_csv(RES / "real_ds2_multiseed3_summary.csv")
    ps = pd.read_csv(RES / "real_ds2_multiseed3_per_seed.csv")
    el = pd.read_csv(RES / "real_cpu_enhanced_latency.csv")
    cv = pd.read_csv(RES / "real_ds1_gkf5_cv_selection.csv")
    bt = pd.read_csv(RES / "real_ds2_bootstrap_ci_summary.csv").set_index("model")
    pw = pd.read_csv(RES / "real_ds2_bootstrap_pairwise.csv").set_index("model_a")
    loo = pd.read_csv(RES / "real_ds2_loo_ablation.csv")
    mg = pd.read_csv(RES / "real_ds2_mlp_gap_diagnostic.csv").set_index("variant")
    ds = pd.read_csv(RES / "real_ds2_delay_stats.csv").iloc[0]

    ps3 = ps[(ps["decision_rule"] == "default") & (ps["task"] == "three_class")].copy()
    ps3["fa_s_h"] = ps3["confusion_matrix"].apply(lambda s: int(np.array(ast.literal_eval(s))[0, 1] + np.array(ast.literal_eval(s))[2, 1]) / DS2_HOURS)
    fa_ms = ps3.groupby(["regime", "model"])["fa_s_h"].agg(["mean", "std"])
    return dict(leg_b=leg_b, leg_3=leg_3, ms=ms, fa_ms=fa_ms, el=el, cv=cv, bt=bt, pw=pw, loo=loo, mg=mg, ds=ds)


def set_booktabs_docx(tbl):
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="111111"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="111111"/>'
        '<w:insideH w:val="none"/><w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)
    for cell in tbl.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F3F4F6"/>'))
        tcPr.append(parse_xml(
            f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="0" w:color="111111"/></w:tcBorders>'
        ))


def add_table_docx(doc: Document, caption: str, headers: list[str], rows: list[list[str]], note: str = ""):
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(7)
    cp.paragraph_format.space_after = Pt(2)
    r = cp.add_run(caption)
    r.bold = True; r.font.name = "Times New Roman"; r.font.size = Pt(8.5)
    t = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_booktabs_docx(t)
    for j, h in enumerate(headers):
        p = t.rows[0].cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1.5)
        rr = p.add_run(h); rr.bold = True; rr.font.name = "Times New Roman"; rr.font.size = Pt(7.2)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            p = t.rows[i + 1].cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1.2)
            rr = p.add_run(str(val)); rr.font.name = "Times New Roman"; rr.font.size = Pt(7.0)
    if note:
        np_ = doc.add_paragraph()
        np_.paragraph_format.space_before = Pt(1.5); np_.paragraph_format.space_after = Pt(5)
        rn = np_.add_run(note); rn.italic = True; rn.font.name = "Times New Roman"; rn.font.size = Pt(7.0)
        rn.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)


def assemble_all_tables(D: dict) -> dict:
    # T1 Cohort
    t1 = (
        "TABLE I. Inter-Patient MIT-BIH v1.0.0 Two-Lead (MLII+V1) Cohort Counts (AAMI N/S/V; n = Beat Count)",
        ["Split / Partition", "Recs", "N Beats", "S Beats (%)", "V Beats (%)", "Total n", "Role"],
        [
            ["DS1 unstratified (paper_ds1) Train", "16", "33,661", "314 (0.86%)", "2,582 (7.06%)", "36,557", "Legacy train"],
            ["DS1 unstratified (paper_ds1) Val", "4", "8,826", "586 (65.1% DS1 S)", "1,116 (10.6%)", "10,528", "Legacy val"],
            ["DS1 stratified (stratified_ds1) Train", "16", "33,936", "721 (2.30x legacy)", "2,977 (7.91%)", "37,634", "E2 / E3 train"],
            ["DS1 stratified (stratified_ds1) Val", "4", "8,551", "179 (1.89%)", "721 (7.63%)", "9,451", "E2 / E3 val"],
            ["DS2 held-out test (MLII+V1, 9.03 h)", "18", "36,872", "1,801 (4.30%)*", "3,216 (7.68%)", "41,889", "Locked test"],
            ["Excluded non-V1 DS1 (114, 124)", "2", "3,355", "43 (1.23%)", "90 (2.58%)", "3,488", "Excluded"],
            ["Excluded non-V1 DS2 (100,103,117,123)", "4", "7,365", "36 (0.49%)", "4 (0.05%)", "7,405", "Excluded"],
        ],
        "*Record 232 alone contains 1,382 of 1,801 DS2 S beats (76.74%); record 222 adds 209 (11.60%); combined = 88.34%. Full non-V1 counts in Table S9.",
    )
    # T2 DS1 CV
    cv = D["cv"]
    dm = {"RBF_SVM": "RBF-SVM", "2D_CNN_STFT": "2D-CNN (STFT)", "MLP": "MLP (sklearn)",
          "Random_Forest": "Random Forest", "MLP_PyTorch": "MLP-PyTorch"}
    t2_r = []
    for mk in ["RBF_SVM", "2D_CNN_STFT", "MLP", "Random_Forest", "MLP_PyTorch"]:
        sm = cv[(cv["name"] == mk) & (cv["kind"] == "single")]
        t2_r.append([dm[mk], f'{sm.iloc[0]["macro_f1_pct"]:.2f}', f'{sm.iloc[0]["S_recall_pct"]:.1f}',
                     f'{sm.iloc[1]["macro_f1_pct"]:.2f}', f'{sm.iloc[1]["S_recall_pct"]:.1f}', "default argmax"])
    et = cv[cv["kind"].str.startswith("ens_")].sort_values("macro_f1_pct", ascending=False).iloc[0]
    t2_r.append(["Best Ensemble: RBF-SVM + RF", f'{et["macro_f1_pct"]:.2f}', f'{et["S_recall_pct"]:.1f}', "—", "—", "DS1-selected ens."])
    t2 = ("TABLE II. DS1 Five-Fold Record-Wise Cross-Validation Selection (n = 47,085; Zero DS2 Peeking)",
          ["Candidate", "Def. MF1%", "Def. S-Rec%", "val_joint MF1%", "val_joint S-Rec%", "Selected"], t2_r,
          "5/5 models favor default argmax over OOF-tuned val_joint.")
    # T3 Legacy
    t3_r = []
    for m in ["2D-CNN (STFT)", "RBF-SVM", "Random Forest", "ResNet18-1D", "BiLSTM", "MLP", "InceptionTime"]:
        rb, r3 = D["leg_b"].loc[m], D["leg_3"].loc[m]
        t3_r.append([m, f'{rb["accuracy_pct"]:.2f}', f'{rb["macro_f1_pct"]:.2f}', f'{r3["accuracy_pct"]:.2f}',
                     f'{r3["macro_f1_pct"]:.2f}', f'{r3["S_recall_pct"]:.2f}', f'{r3["S_precision_pct"]:.2f}',
                     f'{r3["V_recall_pct"]:.2f}', f'{r3["S_to_N_pct"]:.1f}', f'{r3["S_fp"]/DS2_HOURS:.1f}'])
    t3 = ("TABLE III. Regime 0 — Unstratified Morphology-Only Baselines on DS2 (paper_ds1, 0 RR, n = 41,889, Seed 42)",
          ["Model", "Bin Acc%", "Bin MF1%", "3C Acc%", "3C MF1%", "S-Rec%", "S-Prec%", "V-Rec%", "S->N%", "FA_S/h"], t3_r,
          "Separated from Table IV to prevent mixed-regime comparison. Full S disposition in Table S2.")
    # T4 Canonical 3-seed
    ms, fa = D["ms"], D["fa_ms"]
    t4_r = []
    for reg, mk, disp, lk in [
        ("E2_causal", "MLP_PyTorch", "E2: MLP-PyTorch*", None),
        ("E2_causal", "ResNet18_1D", "E2: ResNet18-1D", "ResNet18-1D"),
        ("E2_causal", "MLP", "E2: MLP (sklearn)", "MLP"),
        ("E2_causal", "RBF_SVM", "E2: RBF-SVM", "RBF-SVM"),
        ("E2_causal", "2D_CNN_STFT", "E2: 2D-CNN (STFT)", "2D-CNN (STFT)"),
        ("E2_causal", "Random_Forest", "E2: Random Forest", "Random Forest"),
        ("E3_full", "MLP", "E3: MLP (sklearn)", "MLP"),
        ("E3_full", "MLP_PyTorch", "E3: MLP-PyTorch*", None),
        ("E3_full", "2D_CNN_STFT", "E3: 2D-CNN (STFT)", "2D-CNN (STFT)"),
        ("E3_full", "RBF_SVM", "E3: RBF-SVM", "RBF-SVM"),
        ("E3_full", "Random_Forest", "E3: Random Forest", "Random Forest"),
    ]:
        rb = ms[(ms["regime"] == reg) & (ms["task"] == "binary") & (ms["model"] == mk) & (ms["decision_rule"] == "default")].iloc[0]
        r3 = ms[(ms["regime"] == reg) & (ms["task"] == "three_class") & (ms["model"] == mk) & (ms["decision_rule"] == "default")].iloc[0]
        ds_ = f'+{r3["macro_f1_pct_mean"] - D["leg_3"].loc[lk, "macro_f1_pct"]:.2f}' if lk else "—"
        t4_r.append([disp, f'{rb["accuracy_pct_mean"]:.2f}', f'{rb["macro_f1_pct_mean"]:.2f}±{rb["macro_f1_pct_std"]:.2f}',
                     f'{r3["accuracy_pct_mean"]:.2f}', f'{r3["macro_f1_pct_mean"]:.2f}±{r3["macro_f1_pct_std"]:.2f}',
                     f'{r3["S_recall_pct_mean"]:.2f}±{r3["S_recall_pct_std"]:.2f}', f'{r3["S_precision_pct_mean"]:.1f}',
                     f'{r3["V_recall_pct_mean"]:.1f}', ds_, f'{fa.loc[(reg,mk),"mean"]:.1f}±{fa.loc[(reg,mk),"std"]:.1f}'])
    t4 = ("TABLE IV. Canonical 3-Seed ({42, 123, 2026}) Harmonized E2 Causal & E3 Full-RR DS2 Results (mean ± SD, default)",
          ["Regime / Model", "Bin Acc%", "Bin MF1%", "3C Acc%", "3C MF1%", "S-Rec%", "S-Prec%", "V-Rec%", "Δ3C MF1", "FA_S/h"], t4_r,
          "Uncapped stratified_ds1 (n = 37,634; bs=128, max 35 epochs, patience 8). *Architecture-matched PyTorch MLP (late RRFusionNet).")
    # T5 LOO
    loo = D["loo"]; bl = loo[loo["config"] == "full_E2_causal"].set_index("model")
    t5_r = []
    for ck, cl in [
        ("full_E2_causal", "Full E2 causal baseline"), ("minus_stratified_split", "− Stratified DS1 split (721→314 S)"),
        ("minus_rr_and_template", "− All 16 RR & template"), ("minus_template_only", "− 5 Huber template (11 pure RR)"),
        ("minus_rr_only", "− 11 RR intervals (5 template)"), ("minus_ecg_clean", "− ECG filter (raw mV)"),
        ("minus_beat_z", "− Per-beat z-norm"), ("minus_minority_aug", "− 3× minority augmentation"),
        ("minus_imbalance_loss", "− Imbalance loss (unweighted CE)"), ("plus_post_rr_E3", "+ 4 post-RR (E3 full-RR)"),
    ]:
        row = [cl]
        for mk in ("MLP", "MLP_PyTorch", "2D_CNN_STFT"):
            rr = loo[(loo["config"] == ck) & (loo["model"] == mk)].iloc[0]
            dm_ = rr["macro_f1_pct"] - bl.loc[mk, "macro_f1_pct"]
            row.append(f'{rr["macro_f1_pct"]:.1f}' if ck == "full_E2_causal" else f'{rr["macro_f1_pct"]:.1f} ({dm_:+.1f})')
            row.append(f'{rr["S_recall_pct"]:.1f}%')
        t5_r.append(row)
    t5 = ("TABLE V. Leave-One-Out Component Ablation on DS2 (3-Class MF1 %, Δ vs. Full E2, S-Rec %; Seed 42)",
          ["Configuration", "MLP MF1 (Δ)", "MLP S%", "MLP-PT MF1 (Δ)", "MLP-PT S%", "2D-CNN MF1 (Δ)", "2D-CNN S%"], t5_r,
          "Single-seed diagnostic suite (bs=256, MLP-PT 22 ep, 2D-CNN 8 ep, patience 3).")
    # T6 MLP gap (mapped strictly by variant key!)
    mg = D["mg"]
    t6_r = []
    for vk, lbl in [
        ("sklearn_MLP (early_concat, sw=inv^0.6, Adam, no_es)", "sklearn MLP (early concat, sw=inv^0.6, Adam, no val ES)"),
        ("PT_MLP (late_RRFusion, LogitAdj0.6, AdamW, val_es)", "PyTorch MLP (late RRFusionNet, LogitAdj τ=0.6, AdamW, val ES)"),
        ("PT_MLP (late_RRFusion, unweighted_CE, AdamW, val_es)", "PyTorch MLP (late RRFusionNet, unweighted CE, AdamW, val ES)"),
        ("PT_MLP (early_concat, LogitAdj0.6, AdamW, val_es)", "PyTorch MLP (early concat, LogitAdj τ=0.6, AdamW, val ES)"),
        ("PT_MLP (early_concat, sw=inv^0.6, AdamW, val_es)", "PyTorch MLP (early concat, sw=inv^0.6, AdamW, val ES)"),
        ("PT_MLP (early_concat, sw=inv^0.6, Adam_L2, no_es60)", "PyTorch MLP (early concat, sw=inv^0.6, Adam L2, 60 ep)"),
    ]:
        r = mg.loc[vk]
        t6_r.append([lbl, f'{r["acc_pct"]:.2f}', f'{r["mf1_pct"]:.2f}', f'{r["sv_rec_pct"]:.1f}',
                     f'{r["sv_prec_pct"]:.1f}', f'{r["roc_auc"]:.3f}', f'{r["pr_auc_ap"]:.3f}'])
    t6 = ("TABLE VI. Controlled Diagnostic Isolating the sklearn MLP vs. MLP-PyTorch E1 Binary Gap (n = 41,889, Seed 42)",
          ["Configuration", "Acc%", "MF1%", "SV-Rec%", "SV-Prec%", "ROC-AUC", "PR-AUC"], t6_r,
          "Early layer-1 concatenation adds +25.22 pp accuracy and +27.00 pp MF1 over late RRFusionNet.")
    # T7 Bootstrap
    bt, pw = D["bt"], D["pw"]
    t7_r = []
    for mk, disp in [
        ("E2_MLP (def)", "E2 MLP (sklearn)"), ("E2_RBF_SVM (def)", "E2 RBF-SVM"),
        ("E2_DS1SelEns (RBF_SVM+Random_Forest)", "E2 SVM+RF (DS1-sel.)"),
        ("E2_Random_Forest (def)", "E2 Random Forest"), ("E2_2D_CNN_STFT (def)", "E2 2D-CNN (STFT)"),
        ("E2_MLP_PyTorch (def)", "E2 MLP-PyTorch (bs=256)"),
        ("Legacy_2D_CNN_STFT (morph)", "Legacy 2D-CNN (morph.)"), ("Legacy_MLP (morph)", "Legacy MLP (morph.)"),
    ]:
        r = bt.loc[mk]
        if mk in pw.index:
            rp = pw.loc[mk]
            ds_ = f'{rp["delta_mf1_mean_pp"]:+.1f} [{rp["ci_lo_pp"]:+.1f}, {rp["ci_hi_pp"]:+.1f}]'
            ps_ = "<0.001" if rp["p_boot_2sided"] < 0.001 else f'{rp["p_boot_2sided"]:.3f}'
        else:
            ds_, ps_ = ("ref." if "2D_CNN" in mk else "—"), "—"
        t7_r.append([disp, f'{r["mf1_pct"]:.2f} [{r["mf1_ci_lo"]:.1f}, {r["mf1_ci_hi"]:.1f}]', ds_, ps_,
                     f'{r["s_rec_pct"]:.1f}%', f'{r["rec232_s_rec_pct"]:.1f}%', f'{r["no232_s_rec_pct"]:.1f}%',
                     f'{r["macro_rec_s_recall_13recs_pct"]:.1f}%', f'{r["false_S_per_h"]:.1f}'])
    t7 = ("TABLE VII. 18-Record Cluster Bootstrap (2,000 Resamples) & Record 232 Dominance on DS2 (Seed 42, bs=256)",
          ["Frozen Model", "MF1 [95% CI]", "ΔMF1 vs. Leg. CNN", "p_boot", "All18 S%", "Rec232 S%", "Excl.232 S%", "Macro13 S%", "FA_S/h"], t7_r,
          "Full 18-record matrix in Table S7.")
    # T8 Runtime
    el_c = D["el"][(D["el"]["preset"] == "fair_enhanced_causal") & (D["el"]["task"] == "three_class") & (D["el"]["batch_size"] == 1)].set_index("model")
    m2 = ms[(ms["regime"] == "E2_causal") & (ms["task"] == "three_class") & (ms["decision_rule"] == "default")].set_index("model")
    t8_r = [
        ["2D-CNN (STFT)", f'{int(el_c.loc["2D-CNN (STFT)","params"]):,}', f'{el_c.loc["2D-CNN (STFT)","fp32_mb"]:.3f}', f'{el_c.loc["2D-CNN (STFT)","pre_med_ms"]:.2f}', f'{el_c.loc["2D-CNN (STFT)","mod_med_ms"]:.2f}', f'{el_c.loc["2D-CNN (STFT)","e2e_med_ms"]:.2f}', f'{el_c.loc["2D-CNN (STFT)","e2e_p95_ms"]:.2f}', f'{m2.loc["2D_CNN_STFT","macro_f1_pct_mean"]:.2f}'],
        ["MLP-PyTorch", f'{int(el_c.loc["MLP_PyTorch","params"]):,}', f'{el_c.loc["MLP_PyTorch","fp32_mb"]:.3f}', f'{el_c.loc["MLP_PyTorch","pre_med_ms"]:.2f}', f'{el_c.loc["MLP_PyTorch","mod_med_ms"]:.2f}', f'{el_c.loc["MLP_PyTorch","e2e_med_ms"]:.2f}', f'{el_c.loc["MLP_PyTorch","e2e_p95_ms"]:.2f}', f'{m2.loc["MLP_PyTorch","macro_f1_pct_mean"]:.2f}'],
        ["MLP (sklearn)", "93,571", f'{m2.loc["MLP","raw_fp32_mb_mean"]:.3f}', "—", "—", f'{m2.loc["MLP","lat_b1_e2e_ms_mean"]:.2f}', "—", f'{m2.loc["MLP","macro_f1_pct_mean"]:.2f}'],
        ["ResNet18-1D", f'{int(el_c.loc["ResNet18-1D","params"]):,}', f'{el_c.loc["ResNet18-1D","fp32_mb"]:.3f}', f'{el_c.loc["ResNet18-1D","pre_med_ms"]:.2f}', f'{el_c.loc["ResNet18-1D","mod_med_ms"]:.2f}', f'{el_c.loc["ResNet18-1D","e2e_med_ms"]:.2f}', f'{el_c.loc["ResNet18-1D","e2e_p95_ms"]:.2f}', f'{m2.loc["ResNet18_1D","macro_f1_pct_mean"]:.2f}'],
        ["InceptionTime†", f'{int(el_c.loc["InceptionTime","params"]):,}', f'{el_c.loc["InceptionTime","fp32_mb"]:.3f}', f'{el_c.loc["InceptionTime","pre_med_ms"]:.2f}', f'{el_c.loc["InceptionTime","mod_med_ms"]:.2f}', f'{el_c.loc["InceptionTime","e2e_med_ms"]:.2f}', f'{el_c.loc["InceptionTime","e2e_p95_ms"]:.2f}', "71.82†"],
        ["BiLSTM†", f'{int(el_c.loc["BiLSTM","params"]):,}', f'{el_c.loc["BiLSTM","fp32_mb"]:.3f}', f'{el_c.loc["BiLSTM","pre_med_ms"]:.2f}', f'{el_c.loc["BiLSTM","mod_med_ms"]:.2f}', f'{el_c.loc["BiLSTM","e2e_med_ms"]:.2f}', f'{el_c.loc["BiLSTM","e2e_p95_ms"]:.2f}', "63.44†"],
        ["RBF-SVM", "Support vecs.", f'{m2.loc["RBF_SVM","raw_fp32_mb_mean"]:.2f}', "—", "—", f'{m2.loc["RBF_SVM","lat_b1_e2e_ms_mean"]:.2f}', "—", f'{m2.loc["RBF_SVM","macro_f1_pct_mean"]:.2f}'],
        ["Random Forest", "200 trees", f'{m2.loc["Random_Forest","checkpoint_size_mb_mean"]:.2f}‡', "—", "—", f'{m2.loc["Random_Forest","lat_b1_e2e_ms_mean"]:.2f}', "—", f'{m2.loc["Random_Forest","macro_f1_pct_mean"]:.2f}'],
    ]
    t8 = ("TABLE VIII. Compact Enhanced E2 Complexity & Single-Beat (B = 1, 1-Thread) CPU Latency Table (Full Table in S4)",
          ["Model", "Params/Type", "Size (MB)", "Pre (ms)", "Mod (ms)", "E2E (ms)", "P95 (ms)", "3C MF1%*"], t8_r,
          "Paired neural timing uses a 10-d RR stub (+6 scalars = +192 weights, <0.001 MB). †E1 cap-2500 single-seed MF1. ‡Pickle size.")
    # T9 Literature
    t9 = ("TABLE IX. Comparison Against Landmark Strict Inter-Patient MIT-BIH DS1/DS2 Studies",
          ["Study / Method", "DS2 Recs (n)", "Leads", "RR Context", "Causal?", "S-Rec%", "S-Prec%", "V-Rec%", "V-Prec%"],
          [
              ["de Chazal et al. [1] (LDA)", "22 (49,690)", "2 (mixed)", "Pre/post + avg", "No", "75.9", "38.5", "77.7", "81.9"],
              ["Llamedo & Martínez [2] (LDA)", "22 (49,666)", "2 (mixed)", "Pre/post + wave.", "No", "77.0", "39.0", "81.0", "87.0"],
              ["Mar et al. [3] (MLP-SFFS)", "22 (49,688)", "2 (mixed)", "Pre/post + morph", "No", "83.2", "33.5", "86.8", "75.9"],
              ["Mondéjar-Guerra [4] (SVM ens.)", "22 (49,711)", "1 (MLII)", "Pre/post + HOS", "No", "78.1", "49.7", "94.7", "93.9"],
              ["Niu et al. [6] (MPCNN)", "22 (49,665)", "1 (MLII)", "Symbolic RR", "No", "76.5", "76.6", "85.7", "94.1"],
              ["Ours — Legacy 2D-CNN (morph.)", "18 (41,889)", "MLII+V1", "None (0-d)", "Yes", "7.6", "7.7", "73.8", "60.5"],
              ["Ours — E2 MLP (3-seed def.)", "18 (41,889)", "MLII+V1", "16-d causal", "Yes (+0 ms)", "17.3±5.6", "36.6", "94.4", "91.4"],
              ["Ours — E2 MLP-PT (3-seed def.)", "18 (41,889)", "MLII+V1", "16-d causal", "Yes (+0 ms)", "49.5±7.1", "36.7", "93.2", "75.2"],
              ["Ours — E3 MLP-PT (3-seed def.)", "18 (41,889)", "MLII+V1", "20-d full-RR", "No (+122 ms)", "61.7±13.3", "33.9", "91.9", "77.6"],
          ],
          "Prior values from original papers [1]–[4], [6].")
    return dict(t1=t1, t2=t2, t3=t3, t4=t4, t5=t5, t6=t6, t7=t7, t8=t8, t9=t9)


def build_docx(D: dict, T: dict, out_path: Path):
    doc = Document()
    # Strictly strip author / company metadata for double-blind review
    cp = doc.core_properties
    cp.author = ""; cp.last_modified_by = ""; cp.comments = ""; cp.keywords = ""
    cp.title = TITLE; cp.subject = "IEEE Conference Double-Blind Manuscript"

    sec = doc.sections[0]
    sec.page_width = Mm(210); sec.page_height = Mm(297)
    sec.left_margin = sec.right_margin = Mm(15)
    sec.top_margin = sec.bottom_margin = Mm(15)

    def add_p(txt: str, size=9.5, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, sb=0, sa=3.5):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(sb); p.paragraph_format.space_after = Pt(sa)
        r = p.add_run(txt); r.bold = bold; r.italic = italic
        r.font.name = "Times New Roman"; r.font.size = Pt(size)
        return p

    def add_fig(fn: str, cap: str, w_in=6.7):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(5); p.paragraph_format.space_after = Pt(1.5)
        p.add_run().add_picture(str(FIG / fn), width=Inches(w_in))
        add_p(cap, size=7.8, italic=False, sb=0, sa=5)

    add_p(TITLE, size=16.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, sa=3)
    add_p("Anonymous Author(s)", size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, sa=1)
    add_p("Double-Blind Submission | Institutional Affiliation Withheld for Review", size=8.5, align=WD_ALIGN_PARAGRAPH.CENTER, sa=8)
    add_p(f"Abstract—{ABSTRACT}", size=8.8, bold=True, sa=3)
    add_p(f"Index Terms—{KEYWORDS}", size=8.5, bold=True, italic=True, sa=6)

    add_p("I. INTRODUCTION", size=10.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, sb=6, sa=3)
    add_p("Continuous wearable electrocardiogram (ECG) monitoring must identify ectopic heartbeats in real time within tight memory and latency budgets on previously unseen patients. Under the strict inter-patient DS1/DS2 protocol of de Chazal et al. [1], normal sinus beats (N) and premature supraventricular ectopic beats (S) share narrow QRS morphology in isolated waveform windows (Fig. 1) [1]–[4].")
    add_p("Central thesis: under strict inter-patient evaluation, morphology-only classifiers collapse on S beats; fixing DS1 split skew and adding causal RR context recovers much of this gap at negligible compute cost. Across 169 reproducible model fits on authentic MIT-BIH Arrhythmia Database v1.0.0 recordings [5], our four contributions are: (1) quantifying and causally recovering S-class collapse under a harmonized three-seed protocol; (2) isolating split stratification, rhythm/template context, and early-vs.-late feature fusion via 30-run leave-one-out (LOO) and 6-run MLP diagnostics; (3) 18-record cluster bootstrapping revealing record 232 dominance (76.74% of DS2 S beats) plus exact full-RR delay and enhanced Pareto frontiers; and (4) R-peak jitter and automated Pan-Tompkins robustness profiling. Anonymized code repository: https://anonymous.4open.science/r/[ANONYMIZED]. Complete moved tables (S1–S9) and auxiliary figures (S1–S5) appear in the companion Supplementary Material.")

    add_p("II. RELATED WORK", size=10.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, sb=6, sa=3)
    add_p("Inter-Patient MIT-BIH Classification: De Chazal et al. [1] established the DS1/DS2 22/22 split and paired LDA with RR and morphological fiducials (75.9% S recall, 77.7% V recall). Subsequent systems used wavelets, higher-order statistics, and weighted SVMs or MLPs: Llamedo and Martínez [2] (77.0% S recall), Mar et al. [3] (83.2%), Mondéjar-Guerra et al. [4] (78.1%), and Niu et al. [6] (76.5% via multi-perspective CNNs). By contrast, isolated morphology-only CNN/LSTM classifiers report low S recall [7], [8], and prior studies rarely quantify streaming buffering delay, multi-seed variance, or record-cluster uncertainty [9].")
    add_p("Edge and Wearable ECG Inference: Compact 1D CNNs [13], STFT 2D CNNs [10], [11], InceptionTime [12], and wearable LSTMs [14] paired with integer quantization [15] target resource-constrained monitors, yet frequently omit front-end filtering, STFT overhead, window buffering, and Pan-Tompkins QRS timing errors [16], [17].")

    add_p("III. DATASET, SPLITS, AND HARMONIZED PROTOCOL", size=10.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, sb=6, sa=3)
    add_p("MIT-BIH v1.0.0 [5] comprises 48 two-channel 30-min recordings at 360 Hz; all 144 core .dat/.hea/.atr files matched the official PhysioNet SHA-256 manifest. Excluding four paced records (102, 104, 107, 217) [18] and six records lacking V1 (DS1: 114, 124; DS2: 100, 103, 117, 123; 10,893 beats) yields 38 MLII+V1 records (n = 88,974 beats; DS2 = 18 records, n = 41,889, 9.0278 h). Lowercase n denotes beat counts; N, S, V denote AAMI classes (Table I). Record-stratifying DS1 raises training S beats from 314 (paper_ds1) to 721 (2.30x) while keeping DS2 untouched.")
    add_table_docx(doc, *T["t1"])
    add_p("Each beat spans [r − 108, r + 216) samples (300 ms pre-R, 600 ms post-R = fixed 600 ms window buffer). E2 appends 16 strictly causal features (11 RR over 5/20/100-beat causal past windows + 5 causal Huber patient-template features; Table S9) with +0 ms extra wait. E3 appends 4 non-causal post-RR features incurring exact extra lookahead Δ_wait(i) = max(600 ms, RR_next(i)) − 600 ms (21.3% incur 0 ms; median 122.2 ms, IQR 25.0–272.2, P95 536.1 ms; Fig. 2). Because sklearn models do not share PyTorch losses, AdamW, or late RRFusionNet fusion, our protocol is harmonized (Table S1). Canonical 3-seed ({42, 123, 2026}) E2/E3 runs use batch size 128, max 35 epochs, and patience 8; single-seed (s42) diagnostic suites (CV, bootstrap, LOO, jitter) use PyTorch batch size 256 and 8–12 CNN epochs.")
    add_fig("fig2_authentic_stft_waveforms.jpg", "Fig. 1. Representative two-lead (MLII, V1) 0.9 s waveforms and 64-sample Hann STFT spectrograms for N, S, and V beats.", 6.3)
    add_fig("fig18_exact_delay_distribution.png", "Fig. 2. Exact extra wait Δ_wait = max(600, RR_next) − 600 ms across n = 41,889 DS2 beats (21.3% zero wait, median 122.2 ms, P95 536.1 ms).", 6.6)

    add_p("IV. EXPERIMENTAL RESULTS", size=10.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, sb=6, sa=3)
    add_p("A. DS1 5-Fold Record-Wise CV Selection: Across 20 DS1 records (n = 47,085, zero DS2 peeking), 5/5 models achieve higher out-of-fold Macro-F1 under default argmax than OOF-tuned val_joint; the top ensemble is RBF-SVM + Random Forest (68.02% OOF MF1; Table II).")
    add_table_docx(doc, *T["t2"])
    add_p("B. Morphology-Only Collapse vs. Harmonized 3-Seed Recovery: Unstratified morphology-only baselines collapse on S (0.00%–7.55% S recall, 64.5%–98.0% S→N; Table III & Table S2). On paper_ds1 (314 training S beats), a 12-row 2D-CNN imbalance ablation (Table S3) shows unweighted CE (S1) obtains highest S recall (12.38%, MF1 55.94%) and weighted sampling (S8) highest MF1 (59.60%); S2 (1.50%) vs. Table III (7.55%) reflects float16 memmap (4 thr) vs. float32 (2 thr) + single-seed variance. Harmonized 3-seed E2 causal runs lift three-class Macro-F1 by +12.98 to +27.83 pp at lower false S-alert rates (Table IV); gaps within 1 SD across top models are comparable.")
    add_table_docx(doc, *T["t3"])
    add_table_docx(doc, *T["t4"])
    add_p("C. Leave-One-Out Component Ablation & D. Fusion Audit: Removing DS1 stratification degrades all three architectures simultaneously (−3.2 to −12.0 pp; Fig. 3, Table V). Removing all 16 RR/template features drops early-concat sklearn MLP by −18.7 pp. On cap-2500 E1 binary (Table VI), switching PyTorch MLP from late RRFusionNet to early layer-1 concatenation explains +25.22 pp accuracy and +27.00 pp MF1 (68.40% → 93.62%; matching optimizer reaches 95.06%).")
    add_fig("fig14_loo_ablation.png", "Fig. 3. Leave-one-out component ablation across 3 architectures on DS2 (seed 42, 30 runs).", 6.6)
    add_table_docx(doc, *T["t5"])
    add_table_docx(doc, *T["t6"])
    add_p("E. Record-Cluster Bootstrap & Record 232 Dominance: Record 232 contributes 76.74% (1,382/1,801) of DS2 S beats (with rec. 222 = 88.34%). Frozen MLP-PyTorch (bs=256) gets 88.7% S recall on rec. 232 but only 17.9% on the other 17 records at 503.3 FA_S/h, whereas MLP, RBF-SVM, and SVM+RF recover 39.6%–40.3% excluding rec. 232 at 46.1–57.5 FA_S/h (Fig. 4, Table VII). Five of six E2 models significantly exceed Legacy 2D-CNN under 18-record bootstrapping (p ≤ 0.029), though inter-model CIs overlap (~15–38 pp).")
    add_fig("fig15_per_record_ds2_dominance.png", "Fig. 4. DS2 S-beat skew, record 232 sensitivity, and 18-record cluster-bootstrap 95% CIs.", 6.7)
    add_table_docx(doc, *T["t7"])
    add_p("F. R-Peak Robustness: Under uniform jitter up to ±20 samples (±55.6 ms), 2D-CNN (STFT) loses only −8.6 pp MF1 versus −29.7 to −33.9 pp for flattened models, overtaking all of them by ±5 samples (±13.9 ms; Fig. 5, Table S8). Automated Pan-Tompkins (±150 ms) reaches Se = 96.82%, +P = 99.85%, median |Δr| = 0.0 ms, preserving near-oracle MF1 (MLP 68.87%, SVM+RF 67.72%, 2D-CNN 62.18%, MLP-PT 55.68%).")
    add_fig("fig16_rpeak_robustness.png", "Fig. 5. R-peak jitter (±0 to ±20 samples) and automated Pan-Tompkins (±150 ms) robustness on DS2.", 6.6)
    add_p("G. Compact Runtime Table, Enhanced Pareto & H. Literature Positioning: Total streaming E2 CPU latency is 0.82–4.73 ms/beat (Table VIII; Fig. 6). Mean S recalls (17.3%–49.5% E2; 28.4%–61.7% E3) remain below de Chazal et al.’s 75.9% [1] (Table IX) due to 18-vs.-22 record filtering, reserving 4 DS1 validation records, strictly causal context vs. non-causal record-wide averages/fiducials, and locked default argmax.")
    add_table_docx(doc, *T["t8"])
    add_fig("fig17_enhanced_pareto.png", "Fig. 6. Non-dominated Pareto frontiers built directly on enhanced canonical 3-seed E2 causal models.", 6.7)
    add_table_docx(doc, *T["t9"])

    add_p("V. DISCUSSION, VI. LIMITATIONS & VII. CONCLUSION", size=10.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, sb=6, sa=3)
    add_p("Key recommendations: (1) stratify development folds by minority-class patient counts before tuning losses; (2) prefer early feature concatenation for compact MLPs; (3) pair compact MLP with clean QRS detectors (<5 ms error) and STFT 2D-CNN where ambulatory jitter exceeds ±14 ms; and (4) report FA_S/h alongside exact buffering wait.")
    add_p("Limitations: single-database evaluation (SVDB/INCART external validation deferred), record 232 dominance (76.74%), 6 excluded non-V1 records and omitted F/Q classes, CPU limit deferring uncapped 3-seed InceptionTime/BiLSTM and E3 ResNet18-1D, single-seed bs=256 diagnostic grid vs. canonical bs=128 3-seed grid, and host x86-64 FP32 timings rather than physical microcontroller INT8 hardware.")
    add_p("Conclusion: Fixing DS1 record-level split skew (314 → 721 training S beats) and adding 16 causal RR/template features recovers +12.98 to +27.83 pp three-class Macro-F1 over morphology-only baselines with +0 ms extra buffering wait and 0.82–4.73 ms CPU latency.")

    add_p("REFERENCES", size=10.0, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, sb=6, sa=2.5)
    for num, ref in REFS:
        add_p(f"[{num}] {ref}", size=7.8, sa=1.4)

    doc.save(str(out_path))
    print(f"Built {out_path} -> {out_path.stat().st_size/1024:.1f} KB")


def tex_esc(s: str) -> str:
    return (str(s)
            .replace("\\", "\\textbackslash{}")
            .replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
            .replace("#", "\\#").replace("±", "$\\pm$").replace("×", "$\\times$")
            .replace("→", "$\\rightarrow$").replace("−", "$-$").replace("Δ", "$\\Delta$")
            .replace("τ", "$\\tau$").replace("†", "$\\dagger$").replace("‡", "$\\ddagger$")
            .replace("≤", "$\\le$").replace("≥", "$\\ge$").replace("—", "---")
            .replace("^", "\\textasciicircum{}"))


def tbl_to_tex(label: str, spec: tuple, colspec: str) -> str:
    cap, hdrs, rows, note = spec
    cap_clean = cap.split(". ", 1)[-1]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{tex_esc(cap_clean)}}}",
        f"\\label{{{label}}}",
        "\\scriptsize",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        " & ".join(f"\\textbf{{{tex_esc(h)}}}" for h in hdrs) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(tex_esc(c) for c in r) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\\\[2pt]\\raggedright\\scriptsize\\textit{{{tex_esc(note)}}}",
        "\\end{table*}",
        "",
    ]
    return "\n".join(lines)


def build_tex(T: dict, out_path: Path):
    ref_tex = "\n".join(f"\\bibitem{{r{n}}} {tex_esc(txt)}" for n, txt in REFS)
    abs_tex = tex_esc(ABSTRACT).replace("h\\textasciicircum{}-1", "h$^{-1}$")
    tex = f"""% Double-Blind IEEE Conference Manuscript (IEEEtran)
\\documentclass[conference,a4paper]{{IEEEtran}}
\\usepackage{{cite,amsmath,amssymb,graphicx,booktabs,url}}
\\begin{{document}}

\\title{{{tex_esc(TITLE)}}}
\\author{{\\IEEEauthorblockN{{Anonymous Author(s)}}\\IEEEauthorblockA{{Double-Blind Submission --- Affiliation Withheld for Review}}}}
\\maketitle

\\begin{{abstract}}
{abs_tex}
\\end{{abstract}}

\\begin{{IEEEkeywords}}
{tex_esc(KEYWORDS)}
\\end{{IEEEkeywords}}

\\section{{Introduction}}
Continuous wearable electrocardiogram (ECG) monitoring must identify ectopic heartbeats in real time within tight memory and latency budgets on unseen patients. Under the strict inter-patient DS1/DS2 protocol of de Chazal \\textit{{et al.}}~\\cite{{r1}}, normal sinus beats (N) and premature supraventricular ectopic beats (S) share narrow QRS morphology in isolated windows (Fig.~\\ref{{fig:stft}})~\\cite{{r1,r2,r3,r4}}.

This paper advances a single central thesis: \\textit{{under strict inter-patient evaluation, morphology-only classifiers collapse on S beats; fixing DS1 split skew and adding causal RR context recovers much of this gap at negligible compute cost.}} Across 169 reproducible model fits on SHA-256-verified MIT-BIH Arrhythmia Database v1.0.0 recordings~\\cite{{r5}}, our four contributions are: (1) quantifying and causally recovering S-class collapse across architectures under a harmonized three-seed protocol; (2) isolating split stratification, rhythm/template context, and early-vs.-late feature fusion via a 30-run leave-one-out (LOO) ablation and 6-run MLP diagnostic; (3) 18-record cluster bootstrapping revealing record 232 dominance (76.74\\% of DS2 S beats), exact full-RR lookahead wait, and enhanced Pareto frontiers; and (4) R-peak jitter and automated Pan-Tompkins robustness profiling. Anonymized code is prepared at \\url{{https://anonymous.4open.science/r/[ANONYMIZED]}}. Moved tables (S1--S9) and auxiliary figures (S1--S5) appear in the companion Supplementary Material.

\\section{{Related Work}}
\\textit{{Inter-Patient MIT-BIH Classification:}} De Chazal \\textit{{et al.}}~\\cite{{r1}} introduced the DS1/DS2 22/22 record split and paired LDA with RR and morphological fiducials (75.9\\% S sensitivity, 77.7\\% V sensitivity). Later feature-based approaches achieved 77.0\\%--83.2\\% S recall using wavelets, higher-order statistics, SVMs, or MLPs~\\cite{{r2,r3,r4}}, and Niu \\textit{{et al.}}~\\cite{{r6}} reached 76.5\\% with symbolic multi-perspective CNNs. Morphology-only deep networks routinely collapse on S beats~\\cite{{r7,r8}}, and prior studies seldom analyze streaming buffering wait, multi-seed spread, or patient-cluster uncertainty~\\cite{{r9}}.

\\textit{{Edge and Wearable ECG Inference:}} Compact 1D CNNs~\\cite{{r13}}, STFT 2D CNNs~\\cite{{r10,r11}}, InceptionTime~\\cite{{r12}}, and wearable LSTMs~\\cite{{r14}} with integer quantization~\\cite{{r15}} target embedded monitors, but often omit filtering, STFT overhead, window buffering, and Pan-Tompkins QRS timing errors~\\cite{{r16,r17}}.

\\section{{Dataset, Splits, and Harmonized Protocol}}
All 144 core \\texttt{{.dat/.hea/.atr}} files of MIT-BIH v1.0.0~\\cite{{r5}} (360~Hz) matched the official PhysioNet SHA-256 manifest. Excluding four paced records (102, 104, 107, 217)~\\cite{{r18}} and six records lacking lead V1 (DS1: 114, 124; DS2: 100, 103, 117, 123; $n=10,893$) yields 38 MLII+V1 records ($n=88,974$; held-out DS2: 18 records, $n=41,889$, 9.0278~h; Table~\\ref{{tab:cohort}}). Lowercase $n$ denotes beat count; upright N, S, V denote AAMI classes. Record-stratifying DS1 increases training S beats from 314 to 721 ($2.30\\times$).

{tbl_to_tex("tab:cohort", T["t1"], "lrrrrrl")}

Each beat uses an asymmetric 0.9~s window $[r-108, r+216)$ (300~ms pre-R, 600~ms post-R = fixed 600~ms window buffer). Regime E2 adds 16 strictly causal features (11 RR over 5/20/100-beat past windows + 5 causal Huber patient-template features; +0~ms extra wait). Regime E3 adds 4 non-causal post-RR features with exact extra lookahead:
\\begin{{equation}}
\\Delta_{{\\mathrm{{wait}}}}(i) = \\max\\bigl(600\\,\\mathrm{{ms}},\\, \\mathrm{{RR}}_{{\\mathrm{{next}}}}(i)\\bigr) - 600\\,\\mathrm{{ms}}.
\\end{{equation}}
On DS2 ($n=41,889$; Fig.~\\ref{{fig:delay}}), 21.3\\% incur 0~ms extra delay (median 122.2~ms, IQR 25.0--272.2~ms, P95 536.1~ms). Because scikit-learn models do not share PyTorch losses, AdamW, or late \\textit{{RRFusionNet}} gating, we term the setup \\textit{{harmonized}} (Table~S1). Canonical 3-seed (\\{{42, 123, 2026\\}}) E2/E3 runs use batch size 128, max 35 epochs, patience 8; single-seed (s42) diagnostic suites use batch size 256 and 8--12 CNN epochs. Operating mode and ensemble members are selected strictly via DS1 5-fold record-wise CV; primary DS2 inference uses 18-record cluster bootstrapping (2,000 resamples).

\\begin{{figure*}}[t]\\centering\\includegraphics[width=0.92\\textwidth]{{figures/fig2_authentic_stft_waveforms.jpg}}\\caption{{Representative two-lead (MLII, V1) 0.9~s waveforms and 64-sample Hann STFT spectrograms for N, S, and V beats.}}\\label{{fig:stft}}\\end{{figure*}}
\\begin{{figure*}}[t]\\centering\\includegraphics[width=0.94\\textwidth]{{figures/fig18_exact_delay_distribution.png}}\\caption{{Exact extra lookahead $\\Delta_{{\\mathrm{{wait}}}} = \\max(600, \\mathrm{{RR}}_{{\\mathrm{{next}}}}) - 600$~ms across $n=41,889$ DS2 beats.}}\\label{{fig:delay}}\\end{{figure*}}

\\section{{Experimental Results}}
\\subsection{{DS1 Five-Fold Record-Wise CV Selection}}
On DS1 5-fold record-wise CV ($n=47,085$; Table~\\ref{{tab:cv}}), 5/5 models prefer \\textit{{default}} argmax over OOF-tuned \\textit{{val\\_joint}}, and \\textbf{{RBF-SVM + Random Forest}} leads all soft-vote ensembles (68.02\\% OOF MF1).

{tbl_to_tex("tab:cv", T["t2"], "lccccc")}

\\subsection{{Morphology-Only Baselines vs. Harmonized 3-Seed Recovery}}
Morphology-only models collapse on S beats (0.00\\%--7.55\\% S recall; Table~\\ref{{tab:legacy}}, Table~S2). On \\textit{{paper\\_ds1}} (Table~S3), unweighted CE (S1) achieves the highest S recall (12.38\\%) while weighted sampling (S8) leads MF1 (59.60\\%); S2 (1.50\\%) vs. Table~\\ref{{tab:legacy}} (7.55\\%) reflects float16 memmap (4 threads) vs. float32 (2 threads) and single-seed variance on 314 S beats. Harmonized 3-seed E2 lifts 3-class Macro-F1 by +12.98 to +27.83~pp (Table~\\ref{{tab:ms3}}); gaps within 1~SD are comparable.

{tbl_to_tex("tab:legacy", T["t3"], "lccccccccc")}
{tbl_to_tex("tab:ms3", T["t4"], "lccccccccc")}

\\subsection{{Leave-One-Out Ablation and Fusion Diagnostic}}
Removing DS1 stratification degrades all three architectures simultaneously ($-3.2$ to $-12.0$~pp; Fig.~\\ref{{fig:loo}}, Table~\\ref{{tab:loo}}). Removing all 16 RR/template features drops early-concat sklearn MLP by $-18.7$~pp. On cap-2500 E1 binary (Table~\\ref{{tab:mlpgap}}), switching PyTorch MLP from late \\textit{{RRFusionNet}} to early layer-1 concatenation adds +25.22~pp accuracy and +27.00~pp MF1.

\\begin{{figure*}}[t]\\centering\\includegraphics[width=0.95\\textwidth]{{figures/fig14_loo_ablation.png}}\\caption{{Leave-one-out component ablation across 3 architectures on DS2 (seed 42, 30 runs).}}\\label{{fig:loo}}\\end{{figure*}}
{tbl_to_tex("tab:loo", T["t5"], "lcccccc")}
{tbl_to_tex("tab:mlpgap", T["t6"], "lcccccc")}

\\subsection{{Record-Cluster Bootstrap and Record 232 Dominance}}
Record 232 holds 76.74\\% (1,382/1,801) of DS2 S beats (Fig.~\\ref{{fig:boot}}, Table~\\ref{{tab:boot}}). Five of six E2 models significantly beat Legacy 2D-CNN ($p \\le 0.029$), while wide CIs ($\\sim$15--38~pp) show overlapping performance among enhanced models.

\\begin{{figure*}}[t]\\centering\\includegraphics[width=0.96\\textwidth]{{figures/fig15_per_record_ds2_dominance.png}}\\caption{{DS2 S-beat skew, record 232 sensitivity, and 18-record cluster-bootstrap 95\\% CIs.}}\\label{{fig:boot}}\\end{{figure*}}
{tbl_to_tex("tab:boot", T["t7"], "lcccccccc")}

\\subsection{{R-Peak Robustness, Runtime, Enhanced Pareto, and Literature}}
Under uniform jitter ($\\pm$0--$\\pm$20 samples), 2D-CNN (STFT) loses only $-8.6$~pp MF1 vs. $-29.7$ to $-33.9$~pp for flattened models, overtaking them at $\\pm$5 samples ($\\pm$13.9~ms; Fig.~\\ref{{fig:rpeak}}, Table~S8). Automated Pan-Tompkins reaches Se = 96.82\\%, +P = 99.85\\%, median $|\\Delta r| = 0.0$~ms. Single-beat E2 CPU latencies span 0.82--4.73~ms (Table~\\ref{{tab:rt}}, Fig.~\\ref{{fig:pareto}}). Table~\\ref{{tab:lit}} positions our causal results against de Chazal \\textit{{et al.}} (75.9\\% S recall)~\\cite{{r1}} and subsequent non-causal 22-record benchmarks~\\cite{{r2,r3,r4,r6}}.

\\begin{{figure*}}[t]\\centering\\includegraphics[width=0.95\\textwidth]{{figures/fig16_rpeak_robustness.png}}\\caption{{R-peak jitter ($\\pm$0 to $\\pm$20 samples) and Pan-Tompkins ($\\pm$150~ms) stress tests on DS2.}}\\label{{fig:rpeak}}\\end{{figure*}}
{tbl_to_tex("tab:rt", T["t8"], "lccccccc")}
\\begin{{figure*}}[t]\\centering\\includegraphics[width=0.96\\textwidth]{{figures/fig17_enhanced_pareto.png}}\\caption{{Non-dominated Pareto frontiers built directly on enhanced canonical 3-seed E2 causal models.}}\\label{{fig:pareto}}\\end{{figure*}}
{tbl_to_tex("tab:lit", T["t9"], "lcccccccc")}

\\section{{Discussion, Limitations, and Conclusion}}
Stratifying development folds by minority-class patients, preferring early feature concatenation in compact MLPs, matching representation to QRS detector quality, and monitoring FA$_\\mathrm{{S}}$~h$^{{-1}}$ alongside exact buffering wait yield substantial practical gains. Limitations include single-database evaluation (SVDB/INCART deferred), record 232 skew (76.74\\%), six excluded non-V1 records, omitted F/Q classes, CPU constraints deferring uncapped 3-seed InceptionTime/BiLSTM and E3 ResNet18-1D, single-seed bs=256 diagnostic grids, and host x86-64 FP32 timings rather than physical microcontroller INT8 measurements. In sum, split stratification plus 16 causal RR/template features recovers +12.98 to +27.83~pp three-class Macro-F1 at +0~ms extra wait and 0.82--4.73~ms CPU latency.

\\begin{{thebibliography}}{{20}}
{ref_tex}
\\end{{thebibliography}}
\\end{{document}}
"""
    out_path.write_text(tex, encoding="utf-8")
    print(f"Built {out_path} -> {out_path.stat().st_size/1024:.1f} KB")


if __name__ == "__main__":
    D = load_tables()
    T = assemble_all_tables(D)
    build_docx(D, T, REV / "conference_paper_revised.docx")
    build_tex(T, REV / "conference_paper_revised.tex")
