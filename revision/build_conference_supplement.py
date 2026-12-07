#!/usr/bin/env python3
"""
Build the strictly double-blind IEEE Supplementary Material PDF companion:
    revision/conference_paper_supplement.pdf

Contains all secondary tables (Tables S1–S9) and moved legacy/confusion-matrix
figures (Figs. S1–S5) referenced from the 8-page main manuscript.
Zero author / repository / branch identifiers or PDF metadata.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("STIX", str(_TTF_DIR / "STIXGeneral.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Bold", str(_TTF_DIR / "STIXGeneralBol.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Italic", str(_TTF_DIR / "STIXGeneralItalic.ttf")))
pdfmetrics.registerFont(TTFont("STIX-BoldItalic", str(_TTF_DIR / "STIXGeneralBolIta.ttf")))
registerFontFamily("STIX", normal="STIX", bold="STIX-Bold", italic="STIX-Italic", boldItalic="STIX-BoldItalic")
pdfmetrics.registerFont(TTFont("Mono", str(_TTF_DIR / "DejaVuSansMono.ttf")))
registerFontFamily("Mono", normal="Mono", bold="Mono", italic="Mono", boldItalic="Mono")

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "revision"
RES = REV / "results"
FIG = REV / "figures"

PW, PH = A4
ML = MR = 13.5 * mm
MT = 14.5 * mm
MB = 14.5 * mm
CW = PW - ML - MR
DS2_HOURS = 9.027777777777779

BLACK = colors.HexColor("#111111")
DARK = colors.HexColor("#1F2937")
GRAY = colors.HexColor("#4B5563")
RULE = colors.HexColor("#9CA3AF")
HL_GRAY = colors.HexColor("#E8EEF5")
HL_SOFT = colors.HexColor("#EDF7F1")
HL_WARN = colors.HexColor("#FDF1F1")

SUPP_TITLE = (
    "Supplementary Material: Rescuing Supraventricular Ectopy Under Strict "
    "Inter-Patient ECG Evaluation"
)

_UPRIGHT_SYM = re.compile(r"([→←↔∈∉√∞≥≤≠≈±×÷∧∨Δ−])")

def safe_p(text: str, style: ParagraphStyle) -> Paragraph:
    def _rep(m: re.Match) -> str:
        return "<i>" + _UPRIGHT_SYM.sub(r'<font name="STIX">\1</font>', m.group(1)) + "</i>"
    t = re.sub(r"<i>(.*?)</i>", _rep, text, flags=re.S)
    if style.fontName in ("STIX-Italic", "STIX-BoldItalic"):
        t = _UPRIGHT_SYM.sub(r'<font name="STIX">\1</font>', t)
    return Paragraph(t, style)


class BlindSuppCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved = []
        self.setAuthor("")
        self.setCreator("")
        self.setProducer("")
        self.setTitle(SUPP_TITLE)
        self.setSubject("IEEE Conference Double-Blind Supplementary Material")

    def showPage(self):
        self._saved.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        tot = len(self._saved)
        for st in self._saved:
            self.__dict__.update(st)
            self.saveState()
            self.setFont("STIX", 7.2)
            self.setFillColor(GRAY)
            self.drawCentredString(PW / 2.0, PH - MT + 4.0 * mm, "DOUBLE-BLIND SUPPLEMENTARY MATERIAL")
            self.drawCentredString(PW / 2.0, MB - 6.5 * mm, f"S-{self._pageNumber} / S-{tot}")
            self.restoreState()
            super().showPage()
        super().save()


def mk_styles():
    return {
        "title": ParagraphStyle("title", fontName="STIX-Bold", fontSize=13.5, leading=16.5, alignment=TA_CENTER, textColor=BLACK, spaceAfter=3.0),
        "sub": ParagraphStyle("sub", fontName="STIX-Italic", fontSize=8.5, leading=10.5, alignment=TA_CENTER, textColor=GRAY, spaceAfter=8.0),
        "sec": ParagraphStyle("sec", fontName="STIX-Bold", fontSize=9.2, leading=11.0, textColor=BLACK, spaceBefore=7.5, spaceAfter=2.5, keepWithNext=True),
        "txt": ParagraphStyle("txt", fontName="STIX", fontSize=7.85, leading=9.4, alignment=TA_JUSTIFY, textColor=DARK, spaceAfter=3.0),
        "tcap": ParagraphStyle("tcap", fontName="STIX-Bold", fontSize=7.5, leading=8.9, alignment=TA_CENTER, textColor=BLACK, spaceBefore=5.5, spaceAfter=2.0, keepWithNext=True),
        "tnote": ParagraphStyle("tnote", fontName="STIX-Italic", fontSize=6.35, leading=7.5, alignment=TA_JUSTIFY, textColor=GRAY, spaceBefore=1.4, spaceAfter=4.5),
        "fcap": ParagraphStyle("fcap", fontName="STIX", fontSize=7.1, leading=8.4, alignment=TA_JUSTIFY, textColor=DARK, spaceBefore=1.8, spaceAfter=6.0),
        "th": ParagraphStyle("th", fontName="STIX-Bold", fontSize=6.15, leading=7.2, alignment=TA_CENTER, textColor=BLACK),
        "td": ParagraphStyle("td", fontName="STIX", fontSize=5.95, leading=7.0, alignment=TA_CENTER, textColor=BLACK),
        "tdl": ParagraphStyle("tdl", fontName="STIX", fontSize=5.95, leading=7.0, alignment=TA_LEFT, textColor=BLACK),
        "tds": ParagraphStyle("tds", fontName="STIX", fontSize=5.35, leading=6.3, alignment=TA_CENTER, textColor=BLACK),
        "tdsl": ParagraphStyle("tdsl", fontName="STIX", fontSize=5.35, leading=6.3, alignment=TA_LEFT, textColor=BLACK),
    }


def bt_tbl(rows, widths, extra=None, pad_v=1.55, pad_h=1.8) -> Table:
    sc = CW / float(sum(widths))
    t = Table(rows, colWidths=[w * sc for w in widths], repeatRows=1)
    cmds = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, BLACK),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F4F6")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
        ("LEFTPADDING", (0, 0), (-1, -1), pad_h),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad_h),
    ]
    if extra:
        cmds.extend(extra)
    t.setStyle(TableStyle(cmds))
    t.hAlign = "CENTER"
    return t


def img_fl(path: Path, max_w: float, max_h: float) -> Image:
    with PILImage.open(path) as im:
        iw, ih = im.size
    asp = ih / float(iw)
    w = max_w; h = w * asp
    if h > max_h:
        h = max_h; w = h / asp
    o = Image(str(path), width=w, height=h)
    o.hAlign = "CENTER"
    return o


def sanitize_confound_text(x: str) -> str:
    return (str(x)
            .replace("strict_fair", "harmonized")
            .replace("03_ --protocol harmonized", "harmonized benchmark")
            .replace("03_ & flagged in Fig. 10(a)", "harmonized protocol")
            .replace("script 03", "benchmark script")
            .replace("strictly fair", "harmonized")
            .replace("weight-equivalent", "architecture-matched")
            .replace("30 ep, pat=6", "35 ep, pat=8 (E2/E3)")
            .replace("03_ adds 5-seed mean±SD, Holm-corrected McNemar & DS2 Wilcoxon.",
                     "Harmonized protocol reports 3-seed mean±SD & 18-record cluster bootstrap CIs.")
            .replace("legacy master_test_results.csv", "legacy summary table")
            .replace("old 03_ ran 20/100 classical vs 30/150 DL repeats;", "legacy script varied repeat counts;"))


def build_supplement(out_path: Path):
    S = mk_styles()
    doc = BaseDocTemplate(
        str(out_path), pagesize=A4, leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
        title=SUPP_TITLE, author="", subject="IEEE Conference Double-Blind Supplementary Material", creator=""
    )
    doc.addPageTemplates([PageTemplate(id="s", frames=[Frame(ML, MB, CW, PH - MT - MB, 0, 0, 0, 0)])])
    st: list = []

    st.append(Paragraph(SUPP_TITLE, S["title"]))
    st.append(Paragraph("Anonymous Author(s) &nbsp;|&nbsp; Companion Tables S1–S9 and Figures S1–S5 (Double-Blind Review)", S["sub"]))
    st.append(safe_p(
        "This supplementary document provides complete secondary tables, technical reconciliations, per-record and per-seed matrices, "
        "and auxiliary descriptive figures moved from the 8-page main manuscript to preserve focus on its core thesis. All numerical "
        "entries derive directly from SHA-256-verified MIT-BIH Arrhythmia Database v1.0.0 runs.",
        S["txt"]
    ))

    # ── TABLE S1: Ten-axis confound matrix ──
    cf = pd.read_csv(RES / "fair_comparison_confound_audit.csv")
    s1_rows = [[Paragraph(h, S["th"]) for h in ["ID", "Severity", "Confound Axis", "Unharmonized Legacy Behavior", "Harmonized Control"]]]
    for _, r in cf.iterrows():
        s1_rows.append([
            Paragraph(str(r["axis_id"]), S["td"]),
            Paragraph(str(r["severity"]), S["td"]),
            Paragraph(sanitize_confound_text(r["confound_axis"]), S["tdl"]),
            Paragraph(sanitize_confound_text(r["legacy_asymmetry"]), S["tdsl"]),
            Paragraph(sanitize_confound_text(r["strict_fair_control"]), S["tdsl"]),
        ])
    st.append(KeepTogether([
        Paragraph("TABLE S1 — Ten-Axis Confound Matrix: Unharmonized Legacy Runs vs. Harmonized Protocol", S["tcap"]),
        bt_tbl(s1_rows, [24, 42, 95, 178, 178], pad_v=1.5),
        safe_p("Classical scikit-learn models retain their native objectives/solvers and early feature concatenation; hence the protocol is termed harmonized rather than identical across paradigms.", S["tnote"]),
    ]))

    # ── TABLE S2: Full S-beat error disposition (moved from old Table VI) ──
    se = pd.read_csv(RES / "s_class_error_breakdown_41889.csv")
    s2_rows = [[Paragraph(h, S["th"]) for h in [
        "Morph.-Only Model", "True S", "S→N (n, %)", "S→S TP (%)", "S→V (n, %)", "FP N→S", "FP V→S", "Total Pred S", "S-Prec (%)", "FP / TP", "FA_S / h"
    ]]]
    for _, r in se.iterrows():
        fp_tot = int(r["FP_N_as_S"]) + int(r["FP_V_as_S"])
        fptp = "∞" if not np.isfinite(r["FP_per_TP_ratio"]) else f'{r["FP_per_TP_ratio"]:.1f}'
        s2_rows.append([
            Paragraph(str(r["model"]), S["tdl"]),
            Paragraph(f'{int(r["true_S_total"]):,}', S["td"]),
            Paragraph(f'{int(r["S_pred_as_N"]):,} ({r["S_pred_as_N_pct"]:.1f}%)', S["td"]),
            Paragraph(f'{int(r["S_pred_as_S_TP"]):,} ({r["S_pred_as_S_pct"]:.2f}%)', S["td"]),
            Paragraph(f'{int(r["S_pred_as_V"]):,} ({r["S_pred_as_V_pct"]:.1f}%)', S["td"]),
            Paragraph(f'{int(r["FP_N_as_S"]):,}', S["td"]),
            Paragraph(f'{int(r["FP_V_as_S"]):,}', S["td"]),
            Paragraph(f'{int(r["total_pred_S"]):,}', S["td"]),
            Paragraph(f'{r["S_precision_pct"]:.2f}', S["td"]),
            Paragraph(fptp, S["td"]),
            Paragraph(f'{fp_tot / DS2_HOURS:.1f}', S["td"]),
        ])
    st.append(KeepTogether([
        Paragraph("TABLE S2 — Complete Legacy Morphology-Only S-Beat Error Disposition on DS2 (n = 41,889; 1,801 True S Beats; 9.03 h)", S["tcap"]),
        bt_tbl(s2_rows, [82, 34, 62, 54, 54, 38, 34, 42, 38, 36, 38], pad_v=1.5),
        safe_p("Across all 7 morphology-only models, 64.5%–97.9% of true S beats are absorbed into the Normal (N) class.", S["tnote"]),
    ]))

    # ── TABLE S3: 12-row paper_ds1 imbalance ablation + S2 reconciliation ──
    ia = pd.read_csv(RES / "real_paper_ds1_imbalance_ablation_2dcnn.csv")
    ia_a = ia[ia["decision_rule"] == "argmax"].copy()
    ia_v = ia[ia["decision_rule"] == "val_tuned_Nrec80"].set_index("run_id")
    s3_rows = [[Paragraph(h, S["th"]) for h in [
        "Run", "RR Mode", "Imbalance Strategy", "Argmax Acc%", "Argmax MF1%", "Argmax S-Rec%", "S-Prec%", "V-Rec%", "Val-Tuned MF1%", "Val-Tuned S-Rec%"
    ]]]
    for _, r in ia_a.iterrows():
        rid = str(r["run_id"])
        rv = ia_v.loc[rid]
        s3_rows.append([
            Paragraph(rid, S["td"]),
            Paragraph(str(r["rr_mode"]), S["td"]),
            Paragraph(str(r["strategy"]), S["tdl"]),
            Paragraph(f'{r["accuracy_pct"]:.2f}', S["td"]),
            Paragraph(f'{r["macro_f1_pct"]:.2f}', S["td"]),
            Paragraph(f'<b>{r["S_recall_pct"]:.2f}</b>' if rid == "S1" else f'{r["S_recall_pct"]:.2f}', S["td"]),
            Paragraph(f'{r["S_precision_pct"]:.2f}', S["td"]),
            Paragraph(f'{r["V_recall_pct"]:.2f}', S["td"]),
            Paragraph(f'{rv["macro_f1_pct"]:.2f}', S["td"]),
            Paragraph(f'{rv["S_recall_pct"]:.2f}', S["td"]),
        ])
    st.append(KeepTogether([
        Paragraph("TABLE S3 — 12-Configuration 2D-CNN (STFT) Imbalance Ablation on Unstratified paper_ds1 (314 Training S Beats, Seed 42)", S["tcap"]),
        bt_tbl(s3_rows, [28, 38, 86, 46, 46, 52, 42, 42, 54, 54], extra=[
            ("BACKGROUND", (0, 1), (-1, 1), HL_SOFT),
            ("BACKGROUND", (0, 2), (-1, 2), HL_WARN),
            ("BACKGROUND", (0, 8), (-1, 8), HL_GRAY),
            ("LINEABOVE", (0, 11), (-1, 11), 0.45, RULE),
        ], pad_v=1.45),
        safe_p(
            "<b>Reconciliation of S2 (1.50% S recall, 51.87% MF1) vs. Main Paper Table III 2D-CNN (7.55% S recall, 56.17% MF1):</b> "
            "Both runs train 2D-CNN (STFT) with sqrt class weights on <i>paper_ds1</i> (seed 42), but Table III caches STFT memmaps "
            "z-normalized in-place as <b>float16</b> (4 CPU threads), whereas Table S3 computes <b>float32</b> STFTs online via "
            "STFTPreprocessor (2 CPU threads). On only 314 training S beats, floating-point rounding and thread scheduling shift "
            "early-stopping trajectory and threshold boundary substantially. Notice also that unweighted CE (S1) achieves the highest "
            "S recall (12.38%), while weighted random sampling (S8) yields the highest overall Macro-F1 (59.60%) on argmax.",
            S["tnote"],
        ),
    ]))

    st.append(PageBreak())

    # ── TABLE S4: Full legacy controlled CPU latency audit (moved from old Table VIII) ──
    cl = pd.read_csv(RES / "controlled_cpu_latency.csv")
    cl_sub = cl[cl["task"] == "three_class"].sort_values(["model", "num_threads", "batch_size"])
    s4_rows = [[Paragraph(h, S["th"]) for h in [
        "Model (3-Class Legacy)", "Thr", "Batch B", "Preproc (ms)", "Model-Only (ms)", "E2E Med (ms)", "E2E P95 (ms)", "Preproc %", "E2E/Model"
    ]]]
    for _, r in cl_sub.iterrows():
        s4_rows.append([
            Paragraph(str(r["model"]), S["tdl"]),
            Paragraph(str(int(r["num_threads"])), S["td"]),
            Paragraph(str(int(r["batch_size"])), S["td"]),
            Paragraph(f'{r["preprocess_median_ms"]:.3f}', S["td"]),
            Paragraph(f'{r["model_only_median_ms"]:.3f}', S["td"]),
            Paragraph(f'{r["end_to_end_median_ms"]:.3f}', S["td"]),
            Paragraph(f'{r["end_to_end_p95_ms"]:.3f}', S["td"]),
            Paragraph(f'{r["preprocess_share_of_e2e_pct"]:.1f}%', S["td"]),
            Paragraph(f'{r["e2e_to_model_only_ratio"]:.2f}×', S["td"]),
        ])
    st.append(KeepTogether([
        Paragraph("TABLE S4 — Complete Paired Multi-Batch / Multi-Thread Legacy 3-Class CPU Latency Audit (ms / beat)", S["tcap"]),
        bt_tbl(s4_rows, [110, 26, 36, 56, 62, 56, 54, 52, 48], pad_v=1.25),
        safe_p("Timed with 50 warmup + 300 repeats on identical x86-64 CPU hardware (post-R buffer = 600.0 ms fixed across all models).", S["tnote"]),
    ]))

    # ── TABLE S5: E1 cap-2500 All-8 Single-Seed Benchmark ──
    e1 = pd.read_csv(RES / "real_ds2_all8_full_cap2500.csv")
    e1d = e1[e1["decision_rule"] == "default"].copy()
    s5_rows = [[Paragraph(h, S["th"]) for h in [
        "Model (E1 Cap-2500, Full 20-d RR)", "Bin Acc%", "Bin MF1%", "Bin BalAcc%", "3C Acc%", "3C MF1%", "3C BalAcc%", "3C S-Rec%", "3C V-Rec%"
    ]]]
    for mk in ["MLP", "RBF_SVM", "Random_Forest", "2D_CNN_STFT", "InceptionTime", "BiLSTM", "ResNet18_1D", "MLP_PyTorch"]:
        rb = e1d[(e1d["task"] == "binary") & (e1d["model"] == mk)].iloc[0]
        r3 = e1d[(e1d["task"] == "three_class") & (e1d["model"] == mk)].iloc[0]
        s5_rows.append([
            Paragraph(mk.replace("_", "-"), S["tdl"]),
            Paragraph(f'{rb["accuracy_pct"]:.2f}', S["td"]),
            Paragraph(f'{rb["macro_f1_pct"]:.2f}', S["td"]),
            Paragraph(f'{rb["balanced_accuracy_pct"]:.2f}', S["td"]),
            Paragraph(f'{r3["accuracy_pct"]:.2f}', S["td"]),
            Paragraph(f'{r3["macro_f1_pct"]:.2f}', S["td"]),
            Paragraph(f'{r3["balanced_accuracy_pct"]:.2f}', S["td"]),
            Paragraph(f'{r3["S_recall_pct"]:.2f}', S["td"]),
            Paragraph(f'{r3["V_recall_pct"]:.2f}', S["td"]),
        ])
    st.append(KeepTogether([
        Paragraph("TABLE S5 — Regime E1: All-8 Architecture Cap-2500 Single-Seed Benchmark on DS2 (n = 41,889; default Argmax)", S["tcap"]),
        bt_tbl(s5_rows, [126, 48, 48, 52, 48, 48, 52, 48, 48], extra=[
            ("BACKGROUND", (0, 5), (-1, 6), HL_GRAY),
        ], pad_v=1.45),
        safe_p("Training Normal (N) capped to 2,500 beats so InceptionTime and BiLSTM run within CPU wall-clock budget. See Main Paper Table VI for isolation of the MLP vs. MLP-PyTorch binary gap (94.46% vs. 81.72%).", S["tnote"]),
    ]))

    # ── TABLE S6: Per-Seed Canonical E2/E3 + val_joint Sensitivity ──
    ms = pd.read_csv(RES / "real_ds2_multiseed3_summary.csv")
    ms_j = ms[(ms["task"] == "three_class") & (ms["decision_rule"].isin(["default", "val_joint_acc_f1_s"]))].copy()
    s6_rows = [[Paragraph(h, S["th"]) for h in [
        "Regime", "Model", "Decision Rule", "Acc% (mean±SD)", "MF1% (mean±SD)", "BalAcc%", "S-Rec% (mean±SD)", "S-Prec%", "V-Rec%"
    ]]]
    for _, r in ms_j.sort_values(["regime", "model", "decision_rule"]).iterrows():
        s6_rows.append([
            Paragraph(str(r["regime"]), S["td"]),
            Paragraph(str(r["model"]).replace("_", "-"), S["tdl"]),
            Paragraph("default" if r["decision_rule"] == "default" else "val_joint*", S["td"]),
            Paragraph(f'{r["accuracy_pct_mean"]:.2f}±{r["accuracy_pct_std"]:.2f}', S["td"]),
            Paragraph(f'{r["macro_f1_pct_mean"]:.2f}±{r["macro_f1_pct_std"]:.2f}', S["td"]),
            Paragraph(f'{r["balanced_accuracy_pct_mean"]:.2f}', S["td"]),
            Paragraph(f'{r["S_recall_pct_mean"]:.2f}±{r["S_recall_pct_std"]:.2f}', S["td"]),
            Paragraph(f'{r["S_precision_pct_mean"]:.2f}', S["td"]),
            Paragraph(f'{r["V_recall_pct_mean"]:.2f}', S["td"]),
        ])
    st.append(KeepTogether([
        Paragraph("TABLE S6 — Canonical 3-Seed ({42, 123, 2026}) 3-Class Summary: Pre-Declared default vs. Post-Hoc val_joint* Sensitivity", S["tcap"]),
        bt_tbl(s6_rows, [48, 72, 48, 66, 66, 44, 66, 44, 44], pad_v=1.25),
        safe_p("*val_joint_acc_f1_s multipliers were NOT selected on DS1 5-fold CV (Table II of main paper showed 5/5 models favored default argmax); shown here strictly for sensitivity transparency.", S["tnote"]),
    ]))

    st.append(PageBreak())

    # ── TABLE S7: Full 18-Record DS2 Per-Record S-Recall Matrix ──
    pr = pd.read_csv(RES / "real_ds2_per_record_breakdown.csv")
    m_keys = [
        ("E2_MLP (def)", "MLP"),
        ("E2_RBF_SVM (def)", "SVM"),
        ("E2_DS1SelEns (RBF_SVM+Random_Forest)", "SVM+RF"),
        ("E2_Random_Forest (def)", "RF"),
        ("E2_2D_CNN_STFT (def)", "2D-CNN"),
        ("E2_MLP_PyTorch (def)", "MLP-PT"),
        ("Legacy_2D_CNN_STFT (morph)", "Leg.CNN"),
    ]
    base_pr = pr[pr["model"] == "E2_MLP (def)"].sort_values("S_sup", ascending=False)
    s7_rows = [[Paragraph(h, S["th"]) for h in ["Rec", "Total n", "N", "S", "V"] + [f"{lbl} S%" for _, lbl in m_keys]]]
    for _, rb in base_pr.iterrows():
        rec = int(rb["record"])
        ssup = int(rb["S_sup"])
        row = [
            Paragraph(f"<b>{rec}</b>" if rec in (232, 222) else str(rec), S["td"]),
            Paragraph(f'{int(rb["n_beats"]):,}', S["td"]),
            Paragraph(f'{int(rb["n_beats"]) - int(rb["S_sup"]) - int(rb["V_sup"]):,}', S["td"]),
            Paragraph(f"<b>{ssup:,}</b>" if rec in (232, 222) else str(ssup), S["td"]),
            Paragraph(f'{int(rb["V_sup"]):,}', S["td"]),
        ]
        for mk, _ in m_keys:
            rr = pr[(pr["model"] == mk) & (pr["record"] == rec)].iloc[0]
            row.append(Paragraph("—" if ssup == 0 else f'{rr["S_recall_pct"]:.1f}', S["td"]))
        s7_rows.append(row)
    st.append(KeepTogether([
        Paragraph("TABLE S7 — Complete 18-Record Held-Out DS2 Beat Counts and Per-Record S-Class Recall (%) (Sorted by True S Count)", S["tcap"]),
        bt_tbl(s7_rows, [32, 42, 40, 36, 36] + [47] * 7, extra=[
            ("BACKGROUND", (0, 1), (-1, 1), HL_WARN),
            ("BACKGROUND", (0, 2), (-1, 2), HL_GRAY),
        ], pad_v=1.35),
        safe_p("Record 232 holds 1,382/1,801 DS2 S beats (76.74%); record 222 holds 209 (11.60%). Five records contain 0 S beats (indicated by —).", S["tnote"]),
    ]))

    # ── TABLE S8: Complete 24-row R-peak jitter & Pan-Tompkins table ──
    rp = pd.read_csv(RES / "real_ds2_rpeak_robustness.csv")
    s8_rows = [[Paragraph(h, S["th"]) for h in [
        "Condition", "Model", "Acc%", "MF1%", "S-Rec%", "e2e S%", "V-Rec%", "e2e V%", "FA_S / h", "FA_abn / h"
    ]]]
    for _, r in rp.iterrows():
        cond = (str(r["condition"])
                .replace("pan_tompkins_150ms", "Pan-Tompkins (±150ms)")
                .replace("jitter_pm", "Jitter ±")
                .replace("jitter_", "Jitter ±"))
        if "Jitter" in cond:
            cond += f' smp (±{int(r["jitter_samples"])/360*1000:.1f}ms)'
        s8_rows.append([
            Paragraph(cond, S["tdsl"]),
            Paragraph(str(r["model"]).replace("_", "-"), S["tdl"]),
            Paragraph(f'{r["accuracy_pct"]:.2f}', S["tds"]),
            Paragraph(f'{r["macro_f1_pct"]:.2f}', S["tds"]),
            Paragraph(f'{r["S_recall_pct"]:.1f}', S["tds"]),
            Paragraph(f'{r["e2e_S_recall_of_1801_pct"]:.1f}' if pd.notna(r.get("e2e_S_recall_of_1801_pct")) else "—", S["tds"]),
            Paragraph(f'{r["V_recall_pct"]:.1f}', S["tds"]),
            Paragraph(f'{r["e2e_V_recall_of_3216_pct"]:.1f}' if pd.notna(r.get("e2e_V_recall_of_3216_pct")) else "—", S["tds"]),
            Paragraph(f'{r["false_S_per_h"]:.1f}', S["tds"]),
            Paragraph(f'{r["false_abn_per_h"]:.1f}', S["tds"]),
        ])
    st.append(KeepTogether([
        Paragraph("TABLE S8 — Complete 24-Row R-Peak Jitter (±0 to ±20 Samples) and Automated Pan-Tompkins (±150 ms) Evaluation on DS2", S["tcap"]),
        bt_tbl(s8_rows, [112, 68, 40, 40, 40, 40, 40, 40, 46, 48], pad_v=1.1),
        safe_p("Pan-Tompkins matched 40,555 / 41,889 annotated DS2 beats within ±150 ms (Se = 96.82%, +P = 99.85%, median |Δr| = 0.0 ms, mean 1.5 ms; missed N/S/V = 1,216 / 20 / 98).", S["tnote"]),
    ]))

    # ── TABLE S9: Feature Inventory + Excluded Non-V1 Counts ──
    ex = pd.read_csv(RES / "real_excluded_non_v1_counts.csv")
    s9_rows = [[Paragraph(h, S["th"]) for h in ["Group", "Record", "Leads Present", "N Beats", "S Beats", "V Beats", "Total n"]]]
    for _, r in ex.iterrows():
        s9_rows.append([
            Paragraph(str(r["group"]).replace("_excl_noV1", " (excl.)"), S["td"]),
            Paragraph(str(int(r["record"])), S["td"]),
            Paragraph(str(r["leads"]), S["td"]),
            Paragraph(f'{int(r["N"]):,}', S["td"]),
            Paragraph(f'{int(r["S"]):,}', S["td"]),
            Paragraph(f'{int(r["V"]):,}', S["td"]),
            Paragraph(f'{int(r["total"]):,}', S["td"]),
        ])
    st.append(KeepTogether([
        Paragraph("TABLE S9 — Excluded Non-V1 MIT-BIH Records (AAMI N/S/V Counts) &amp; Auxiliary Feature Inventory", S["tcap"]),
        bt_tbl(s9_rows, [76, 52, 82, 76, 76, 76, 78], pad_v=1.35),
        safe_p(
            "<b>16 Causal Features (E2, +0 ms wait):</b> <i>11 RR:</i> <font name='Mono' size='5.4'>pre_rr_s, pre2_rr_s, local_rr_past5_s, local_rr_past20_s, local_rr_past100_s, "
            "pre_rr_ratio5, pre_rr_ratio20, pre_rr_ratio100, pre_rr_diff20_s, delta_rr_norm20, rr_cv_past5</font>. "
            "<i>5 Causal Template:</i> <font name='Mono' size='5.4'>log_rel_ptp_lead0, log_rel_ptp_lead1, causal_qrs_corr_lead0, causal_qrs_corr_lead1, causal_p_diff_lead0</font>. "
            "<b>+4 Non-Causal Post-RR (E3):</b> <font name='Mono' size='5.4'>post_rr_s, post_rr_ratio20, pause_ratio_post_over_pre, coupling_sum_ratio20</font>. "
            "<i>Timing stub note:</i> Paired neural CPU latency benchmarking (Main Table VIII) instantiates a 10-d causal / 14-d full RR projection stub; "
            "expanding to 16-d / 20-d adds 6×32 = 192 FP32 parameters (+0.00077 MB, &lt;0.002 ms/beat).",
            S["tnote"],
        ),
    ]))

    st.append(PageBreak())

    # ── SUPPLEMENTARY FIGURES S1–S5 (Moved legacy / duplicate figures) ──
    figs_spec = [
        ("fig3_binary_performance.png", "Fig. S1. Legacy morphology-only binary (N vs. S+V) multi-metric comparison on DS2 (n = 41,889; moved from main text to avoid duplicating Table III).", 215),
        ("fig4_all_binary_confusion_matrices.png", "Fig. S2. Complete 7-model legacy morphology-only binary confusion matrices on DS2 (n = 41,889).", 235),
        ("fig5_three_class_metrics_heatmap.png", "Fig. S3. Legacy morphology-only three-class per-class metric heatmap on DS2 (moved from main text).", 215),
        ("fig6_s_class_error_and_cm.png", "Fig. S4. Visual S-beat misclassification breakdown (S→N vs. S→V) across legacy morphology-only models (complements Table S2).", 220),
        ("fig9_all_three_class_confusion_matrices.png", "Fig. S5. Complete 7-model legacy morphology-only three-class confusion matrices on DS2 (n = 41,889).", 260),
    ]
    for fn, cap, mh in figs_spec:
        p = FIG / fn
        if p.exists():
            st.append(KeepTogether([
                img_fl(p, CW * 0.96, mh),
                safe_p(cap, S["fcap"]),
            ]))

    doc.build(st, canvasmaker=BlindSuppCanvas)
    import pymupdf
    d = pymupdf.open(str(out_path))
    txt = "\n".join(pg.get_text() for pg in d)
    print(f"Built {out_path} -> {len(d)} pages, {out_path.stat().st_size/1024:.1f} KB | U+FFFD={txt.count(chr(65533))}")


if __name__ == "__main__":
    build_supplement(REV / "conference_paper_supplement.pdf")
