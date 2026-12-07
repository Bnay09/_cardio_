#!/usr/bin/env python3
"""
Build the revised double-blind IEEE A4 two-column conference paper directly
updating the original submitted conference manuscript (`02J41Q8G (1).pdf`)
using ALL latest verified real MIT-BIH Arrhythmia Database v1.0.0 results
(101 model runs, 494 CM-verified DS2 rows, N = 41,889; zero pending cells;
zero author / repository / branch identity leaks).

Outputs:
  - revision/conference_paper_revised.pdf  (IEEE A4 2-column, 8 balanced pages)
"""
from __future__ import annotations

import re
from pathlib import Path
import matplotlib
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

# Register STIXGeneral (official IEEE/AMS Times-metric scientific Unicode font)
_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("STIX", str(_TTF_DIR / "STIXGeneral.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Bold", str(_TTF_DIR / "STIXGeneralBol.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Italic", str(_TTF_DIR / "STIXGeneralItalic.ttf")))
pdfmetrics.registerFont(TTFont("STIX-BoldItalic", str(_TTF_DIR / "STIXGeneralBolIta.ttf")))
registerFontFamily("STIX", normal="STIX", bold="STIX-Bold", italic="STIX-Italic", boldItalic="STIX-BoldItalic")
pdfmetrics.registerFont(TTFont("Mono", str(_TTF_DIR / "DejaVuSansMono.ttf")))
pdfmetrics.registerFont(TTFont("Mono-Bold", str(_TTF_DIR / "DejaVuSansMono-Bold.ttf")))
registerFontFamily("Mono", normal="Mono", bold="Mono-Bold", italic="Mono", boldItalic="Mono-Bold")
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Flowable,
)
from reportlab.platypus.flowables import BalancedColumns

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "revision"
RES = REV / "results"
FIG = REV / "figures"

# Authentic IEEE A4 Conference Word-template geometry (matching 02J41Q8G (1).pdf)
PW, PH = A4  # 595.28 x 841.89 pt (210 x 297 mm)
ML = 13.8 * mm
MR = 13.8 * mm
MT = 14.5 * mm
MB = 14.8 * mm
CW = PW - ML - MR  # 517.04 pt
GUTTER = 4.6 * mm
COL_W = (CW - GUTTER) / 2.0

# Classic IEEE monochrome/restrained print palette
BLACK = colors.HexColor("#111111")
DARK = colors.HexColor("#1F2937")
GRAY = colors.HexColor("#4B5563")
RULE = colors.HexColor("#9CA3AF")
ROW_ALT = colors.HexColor("#F5F6F8")
HL_GRAY = colors.HexColor("#E8EEF5")
HL_SOFT = colors.HexColor("#EDF7F1")
HL_WARN = colors.HexColor("#FDF1F1")


class BlindPageCanvas(canvas.Canvas):
    """Pure double-blind IEEE conference canvas — zero author/repo metadata or headers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []
        # Strictly strip identifying PDF metadata for double-blind review
        self.setAuthor("")
        self.setCreator("")
        self.setTitle("Balancing Clinical Performance and Computational Efficiency in Isolated Two-Lead ECG Heartbeat Classification")
        self.setSubject("IEEE Conference Double-Blind Revised Manuscript")

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_page_states)
        for idx, state in enumerate(self._saved_page_states, start=1):
            self.__dict__.update(state)
            self.saveState()
            # Subtle classic centered page number only (no headers/banners/repo links)
            self.setFont("STIX", 8.0)
            self.setFillColor(GRAY)
            self.drawCentredString(PW / 2.0, 9.5 * mm, f"{idx}")
            self.restoreState()
            super().showPage()
        super().save()


class CenteredEquation(Flowable):
    """Clean single-column IEEE display equation with right-aligned (n) tag."""
    def __init__(self, html_expr: str, eq_num: str, width: float = COL_W, font_size: float = 8.4):
        super().__init__()
        self.width = width
        st_l = ParagraphStyle("eql", fontName="STIX-Italic", fontSize=font_size, leading=font_size + 2.2,
                              alignment=TA_CENTER, textColor=BLACK)
        st_r = ParagraphStyle("eqr", fontName="STIX", fontSize=font_size, leading=font_size + 2.2,
                              alignment=TA_RIGHT, textColor=BLACK)
        self.tbl = Table(
            [[Paragraph(html_expr, st_l), Paragraph(f"({eq_num})", st_r)]],
            colWidths=[width - 24, 24],
        )
        self.tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 1.8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
        ]))
        _, self.height = self.tbl.wrap(width, 100)

    def draw(self):
        self.tbl.drawOn(self.canv, 0, 0)


def fit_img(path: Path, max_w: float, max_h: float) -> Image:
    with PILImage.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    img = Image(str(path), width=iw * scale, height=ih * scale)
    img.hAlign = "CENTER"
    return img


def two_col(flowables: list, width: float = CW, gutter: float = GUTTER) -> BalancedColumns:
    return BalancedColumns(
        flowables,
        nCols=2,
        needed=18,
        innerPadding=gutter / 2.0,
        spaceBefore=0,
        spaceAfter=0,
    )


def make_styles():
    s = {}
    s["title"] = ParagraphStyle(
        "title", fontName="STIX", fontSize=19.2, leading=21.8,
        alignment=TA_CENTER, textColor=BLACK, spaceBefore=0, spaceAfter=2,
    )
    s["blind_note"] = ParagraphStyle(
        "blind", fontName="STIX-Italic", fontSize=8.5, leading=10.2,
        alignment=TA_CENTER, textColor=GRAY, spaceBefore=1, spaceAfter=6,
    )
    s["abstract"] = ParagraphStyle(
        "abs", fontName="STIX-Bold", fontSize=7.3, leading=8.35,
        alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=8,
        spaceBefore=0, spaceAfter=2.0,
    )
    s["keywords"] = ParagraphStyle(
        "kw", fontName="STIX-BoldItalic", fontSize=7.3, leading=8.35,
        alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=8,
        spaceBefore=0, spaceAfter=3.2,
    )
    s["h1"] = ParagraphStyle(
        "h1", fontName="STIX", fontSize=8.7, leading=9.9,
        alignment=TA_CENTER, textColor=BLACK, spaceBefore=4.0, spaceAfter=1.7,
        keepWithNext=True,
    )
    s["h2"] = ParagraphStyle(
        "h2", fontName="STIX-Italic", fontSize=8.25, leading=9.4,
        alignment=TA_LEFT, textColor=BLACK, spaceBefore=2.7, spaceAfter=1.0,
        keepWithNext=True,
    )
    s["body"] = ParagraphStyle(
        "body", fontName="STIX", fontSize=7.68, leading=8.78,
        alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=8,
        spaceBefore=0, spaceAfter=1.4,
    )
    s["body0"] = ParagraphStyle(
        "body0", parent=s["body"], firstLineIndent=0,
    )
    s["bul"] = ParagraphStyle(
        "bul", fontName="STIX", fontSize=7.4, leading=8.42,
        alignment=TA_JUSTIFY, textColor=BLACK, leftIndent=8, firstLineIndent=-5.5,
        spaceBefore=0.2, spaceAfter=0.85,
    )
    s["tcap"] = ParagraphStyle(
        "tcap", fontName="STIX", fontSize=7.25, leading=8.5,
        alignment=TA_CENTER, textColor=BLACK, spaceBefore=3.0, spaceAfter=1.3,
        keepWithNext=True,
    )
    s["tnote"] = ParagraphStyle(
        "tnote", fontName="STIX-Italic", fontSize=5.95, leading=7.0,
        alignment=TA_JUSTIFY, textColor=DARK, spaceBefore=1.0, spaceAfter=2.4,
    )
    s["fcap"] = ParagraphStyle(
        "fcap", fontName="STIX", fontSize=6.95, leading=8.05,
        alignment=TA_JUSTIFY, textColor=BLACK, spaceBefore=1.2, spaceAfter=2.6,
    )
    s["fcap_c"] = ParagraphStyle(
        "fcap_c", parent=s["fcap"], alignment=TA_CENTER,
    )
    s["ref"] = ParagraphStyle(
        "ref", fontName="STIX", fontSize=6.4, leading=7.35,
        alignment=TA_JUSTIFY, textColor=BLACK, leftIndent=13, firstLineIndent=-13,
        spaceBefore=0.1, spaceAfter=0.75,
    )
    s["cell_l"] = ParagraphStyle("cl", fontName="STIX", fontSize=6.2, leading=7.2, alignment=TA_LEFT, textColor=BLACK)
    s["cell_c"] = ParagraphStyle("cc", fontName="STIX", fontSize=6.2, leading=7.2, alignment=TA_CENTER, textColor=BLACK)
    s["cell_r"] = ParagraphStyle("cr", fontName="STIX", fontSize=6.2, leading=7.2, alignment=TA_RIGHT, textColor=BLACK)
    s["cell_rb"] = ParagraphStyle("crb", fontName="STIX-Bold", fontSize=6.2, leading=7.2, alignment=TA_RIGHT, textColor=BLACK)
    s["cell_lb"] = ParagraphStyle("clb", fontName="STIX-Bold", fontSize=6.2, leading=7.2, alignment=TA_LEFT, textColor=BLACK)
    s["cell_cb"] = ParagraphStyle("ccb", fontName="STIX-Bold", fontSize=6.2, leading=7.2, alignment=TA_CENTER, textColor=BLACK)
    return s


def sc(roman_and_title: str) -> str:
    """Fake IEEE small-caps via mixed 9.2pt/7.3pt capitals."""
    parts = []
    for ch in roman_and_title:
        if "a" <= ch <= "z":
            parts.append(f"<font size='7.2'>{ch.upper()}</font>")
        else:
            parts.append(ch)
    return "".join(parts)


def sc_cap(txt: str) -> str:
    """Fake IEEE small-caps while preserving XML entities (&amp;, &lt;, etc.) and tags."""
    out = []
    for tok in re.split(r"(&[A-Za-z0-9#]+;|<[^>]+>)", txt):
        if not tok:
            continue
        if (tok.startswith("&") and tok.endswith(";")) or (tok.startswith("<") and tok.endswith(">")):
            out.append(tok)
        else:
            for ch in tok:
                if "a" <= ch <= "z":
                    out.append(f"<font size='6.0'>{ch.upper()}</font>")
                else:
                    out.append(ch)
    return "".join(out)


def upright_ops(txt: str) -> str:
    """Wrap symbols absent from STIXGeneralItalic.ttf in upright STIX font."""
    for sym in ("→", "∈", "√", "∞", "≥", "≤", "∧"):
        if sym in txt:
            txt = txt.replace(sym, f"<font name='STIX'>{sym}</font>")
    return txt


def ieee_table(
    data: list[list],
    col_widths: list[float],
    aligns: list[str] | None = None,
    font_size: float = 6.2,
    pad_v: float = 1.65,
    pad_h: float = 2.0,
    highlight_rows: dict[int, colors.Color] | None = None,
    mid_rules: list[int] | None = None,
    zebra: bool = True,
) -> Table:
    """Classic crisp IEEE conference booktabs table (horizontal rules only)."""
    t = Table(data, colWidths=col_widths, repeatRows=1)
    n_rows = len(data)
    n_cols = len(data[0])
    if aligns is None:
        aligns = ["LEFT"] + ["RIGHT"] * (n_cols - 1)
    cmds = [
        ("FONTNAME", (0, 0), (-1, 0), "STIX-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "STIX"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 1.25),
        ("TEXTCOLOR", (0, 0), (-1, -1), BLACK),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFEFEF")),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.55, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, BLACK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
        ("LEFTPADDING", (0, 0), (-1, -1), pad_h),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad_h),
    ]
    for ci, al in enumerate(aligns):
        cmds.append(("ALIGN", (ci, 0), (ci, -1), al))
    if zebra:
        for ri in range(2, n_rows, 2):
            cmds.append(("BACKGROUND", (0, ri), (-1, ri), ROW_ALT))
    if highlight_rows:
        for ri, col in highlight_rows.items():
            cmds.append(("BACKGROUND", (0, ri), (-1, ri), col))
    if mid_rules:
        for ri in mid_rules:
            cmds.append(("LINEABOVE", (0, ri), (-1, ri), 0.45, GRAY))
    t.setStyle(TableStyle(cmds))
    t.hAlign = "CENTER"
    return t


def build_pdf(out_path: Path) -> Path:
    s = make_styles()

    # Load ALL canonical verified CSVs dynamically (zero manual re-typing!)
    bdf = pd.read_csv(RES / "fair_comparison_binary_41889.csv")
    tdf = pd.read_csv(RES / "fair_comparison_three_class_41889.csv")
    sdf = pd.read_csv(RES / "s_class_error_breakdown_41889.csv")
    ldf = pd.read_csv(RES / "controlled_cpu_latency.csv")
    adf = pd.read_csv(RES / "architecture_complexity.csv")
    cdf_cls = pd.read_csv(RES / "classical_paper_ds1_complexity_latency.csv").set_index(["task", "model"])
    imb_df = pd.read_csv(RES / "real_paper_ds1_imbalance_ablation_2dcnn.csv")
    e1_df = pd.read_csv(RES / "real_ds2_all8_full_cap2500.csv")
    ms3_df = pd.read_csv(RES / "real_ds2_multiseed3_summary.csv")
    ms3_del = pd.read_csv(RES / "real_ds2_multiseed3_deltas.csv")
    sv_df = pd.read_csv(RES / "real_ds2_softvote_ensembles.csv")
    el_df = pd.read_csv(RES / "real_cpu_enhanced_latency.csv")
    aux_bin = pd.read_csv(RES / "auxiliary_binary_single_lead_49294.csv")
    aux_rr = pd.read_csv(RES / "auxiliary_three_class_rr_shared_41889.csv")
    # Preserve canonical 7-model display order matching original Table IV/V
    order7 = ["RBF-SVM", "Random Forest", "MLP", "2D-CNN (STFT)", "InceptionTime", "ResNet18-1D", "BiLSTM"]
    bdf = bdf.set_index("model").loc[order7].reset_index()
    bdf["N_precision_pct"] = bdf["NPV_pct"]
    bdf["N_recall_spec_pct"] = bdf["N_specificity_pct"]
    bdf["N_f1_pct"] = 200.0 * bdf["tn"] / (2.0 * bdf["tn"] + bdf["fp"] + bdf["fn"])
    bdf["SV_precision_pct"] = bdf["SV_precision_ppv_pct"]
    tdf = tdf.set_index("model").loc[order7].reset_index()
    tdf["S_specificity_pct"] = 100.0 * (41889.0 - 1801.0 - tdf["S_fp"]) / (41889.0 - 1801.0)
    tdf["V_specificity_pct"] = 100.0 * (41889.0 - 3216.0 - tdf["V_fp"]) / (41889.0 - 3216.0)
    sdf = sdf.set_index("model").loc[order7].reset_index()

    doc = BaseDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
        title="Balancing Clinical Performance and Computational Efficiency in Isolated Two-Lead ECG Heartbeat Classification",
        author="",
        subject="IEEE Conference Double-Blind Revised Manuscript",
        creator="",
    )
    frame_full = Frame(ML, MB, CW, PH - MT - MB, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="full")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame_full])])

    def p_b(txt, st="cell_rb", fs=None):
        sty = s[st]
        if fs is not None:
            sty = ParagraphStyle(f"tmp_{st}_{fs}", parent=sty, fontSize=fs, leading=fs + 1.1)
        return Paragraph(f"<b>{txt}</b>", sty)

    def p_t(txt, st="cell_l", fs=None):
        sty = s[st]
        if fs is not None:
            sty = ParagraphStyle(f"tmpt_{st}_{fs}", parent=sty, fontSize=fs, leading=fs + 1.1)
        return Paragraph(txt, sty)

    story = []

    # =====================================================================
    # PAGE 1: TITLE + BLIND AUTHOR BLOCK + ABSTRACT + SEC. I + SEC. II
    # =====================================================================
    story.append(Paragraph(
        "Balancing Clinical Performance and Computational<br/>"
        "Efficiency in Isolated Two-Lead Electrocardiogram<br/>"
        "Heartbeat Classification",
        s["title"],
    ))
    story.append(Spacer(1, 3))
    story.append(Paragraph("Anonymous Authors &nbsp;|&nbsp; Double-Blind Conference Submission (Revised Manuscript)", s["blind_note"]))
    story.append(Spacer(1, 1.5))

    p1_cols = [
        Paragraph(
            "<i>Abstract—</i>Electrocardiogram (ECG) arrhythmia classification supports long-duration cardiac monitoring, "
            "yet jointly achieving strong minority-class sensitivity and low computational cost under strict inter-patient "
            "evaluation remains challenging. This revised study presents a controlled, record-wise benchmark of seven "
            "legacy and eight harmonized machine learning (ML) and deep learning (DL) models—radial basis function "
            "support vector machine (RBF-SVM), Random Forest (RF), scikit-learn multilayer perceptron (MLP), weight-equivalent "
            "PyTorch MLP (MLP-PyTorch), a compact short-time Fourier transform (STFT) two-dimensional convolutional neural "
            "network (2D-CNN), InceptionTime, a half-width 1D ResNet18 (ResNet18-1D), and bidirectional long short-term "
            "memory (BiLSTM)—for <i>isolated heartbeat classification</i> using ground-truth R-peak annotations from 38 "
            "two-lead (MLII + V1) MIT-BIH Arrhythmia Database v1.0.0 recordings (144/144 raw files SHA-256 verified; "
            "88,974 beats: 47,085 DS1 development, 41,889 untouched DS2 test; 0.9 s = 324 samples/lead at 360 Hz). "
            "In the audited <i>legacy morphology-only baseline</i> (seed 42), 2D-CNN (STFT) leads accuracy (92.45% binary, "
            "87.21% three-class) and macro-F1 (78.34%, 56.17%) using 60,739 parameters (0.242 MB), whereas MLP leads "
            "binary balanced accuracy (80.39%) and ResNet18-1D leads three-class balanced accuracy (59.89%; V recall 92.23%). "
            "All seven legacy models suffer severe supraventricular ectopic (S) beat collapse (0.00%–7.55% recall, "
            "12.0–127.7 false positives per true positive), driven chiefly by DS1 validation skew (65.11% of DS1 S beats "
            "held outside training, leaving 314 training S beats) and absent inter-beat RR timing cues. A 12-configuration "
            "single-factor ablation on legacy DS1 confirms that morphology-only loss/sampling/augmentation strategies alone "
            "cap argmax S recall at 12.38%, whereas basic full-RR features double S PR-AUC (0.141→0.304). Resolving all "
            "legacy confounds under a <i>strictly fair enhanced protocol</i> (record-stratified DS1 with 721 training S beats "
            "[2.30×], bandpass/notch cleaning, per-beat z-normalization, 3× minority augmentation, shared causal Huber "
            "patient-template + RR features, and validation-only threshold tuning; 101 total model runs, 494 confusion-matrix-"
            "verified DS2 rows) improves 16/16 all-8 pairs under uniform cap-2500 (E1) and 22/22 uncapped <i>three-seed</i> "
            "({42, 123, 2026}) means with zero regressions: strictly causal E2 (+0 ms delay) reaches 88.44±2.67% binary "
            "(MLP) and 74.37±0.93% three-class macro-F1 (ResNet18-1D; MLP-PyTorch 60.91±8.02% S recall), while full-RR E3 "
            "(+1 beat) reaches 88.76±1.42% binary and 76.67±4.15% three-class macro-F1 (MLP; peak seed 81.25%), and soft-vote "
            "ensembles reach 78.59%. Paired single-thread CPU timing including preprocessing keeps all enhanced neural models "
            "at 0.82–4.73 ms/beat (&lt;0.8% of the mandatory 600 ms post-R buffer). Because moderate S precision (25%–49%), "
            "seed variance on rare S beats, ground-truth R-peaks, and missing external/MCU profiling remain, these models "
            "serve as assistive Holter/pre-screening baselines rather than autonomous clinical detectors.",
            s["abstract"],
        ),
        Paragraph(
            "Keywords—ECG heartbeat classification, MIT-BIH Arrhythmia Database, inter-patient evaluation, supraventricular "
            "ectopic collapse, end-to-end CPU latency, STFT preprocessing, class imbalance, causal RR features, Pareto trade-off.",
            s["keywords"],
        ),
        Paragraph(sc("I. Introduction"), s["h1"]),
        Paragraph(
            "Electrocardiogram (ECG) analysis is fundamental to continuous cardiac monitoring, capturing electrical "
            "depolarization and repolarization across the myocardium to detect transient arrhythmias. Automated heartbeat "
            "classification assists clinicians in reviewing long-duration ambulatory Holter recordings and prioritizing "
            "suspicious rhythms. The MIT-BIH Arrhythmia Database [1], distributed via PhysioNet [11], remains the canonical "
            "benchmark for comparing heartbeat classifiers under the Association for the Advancement of Medical "
            "Instrumentation (AAMI) EC57 standard [13]. Traditional methods combined handcrafted waveform morphology with "
            "inter-beat RR intervals [2], whereas subsequent studies explored diverse machine learning (ML) and deep "
            "learning (DL) architectures [3], [12].",
            s["body"],
        ),
        Paragraph(
            "Deep learning paradigms impose distinct inductive biases on ECG data. One-dimensional convolutional neural "
            "networks (1D-CNNs) learn local temporal filters directly from raw waveforms [4]. Residual networks facilitate "
            "deeper optimization via shortcut connections [5], [6], [8], while InceptionTime applies parallel multi-scale "
            "convolutional kernels for time-series classification [7]. Bidirectional long short-term memory (BiLSTM) models "
            "capture sequential dependencies across the cardiac cycle [9], and two-dimensional CNNs (2D-CNNs) operate on "
            "short-time Fourier transform (STFT) spectrograms to separate narrow QRS energy from low-frequency P/T waves "
            "and baseline drift [12].",
            s["body"],
        ),
        Paragraph(
            "Despite headline accuracies exceeding 98% across published literature, three recurring methodological pitfalls "
            "hinder realistic clinical translation: (1) <i>intra-patient leakage</i> from beat-level random splits, where "
            "nearly identical beats from the same patient populate both training and test sets, versus the strict record-wise "
            "DS1/DS2 inter-patient protocol of de Chazal <i>et al.</i> [2]; (2) <i>over-reliance on overall accuracy</i> "
            "when Normal (N) beats represent ~88% of held-out recordings, masking severe failure on rare supraventricular "
            "ectopic (S) and ventricular ectopic (V) beats and necessitating per-class precision, recall, F1, balanced "
            "accuracy, precision–recall area under the curve (PR-AUC), and Matthews correlation coefficient (MCC) [10], "
            "[17], [18]; and (3) <i>incomplete computational accounting</i> omitting preprocessing latency (such as STFT "
            "computation or feature standardization), serialization bloat, thread configuration, and mandatory algorithmic "
            "window-buffering delay.",
            s["body"],
        ),
        Paragraph(
            "<b>Scope Clarification and Contributions:</b> Explicitly addressing peer-review feedback, this study scopes "
            "its task to <i>isolated heartbeat classification</i> conditioned on ground-truth MIT-BIH <font name='Mono' size='7.4'>.atr</font> "
            "R-peak annotations—not standalone end-to-end arrhythmia detection (which also requires automated QRS detection "
            "[14] and artifact rejection). Extending our initial submission, we deliver five verified contributions across "
            "101 model runs (494 confusion-matrix-verified DS2 rows on SHA-256-authenticated MIT-BIH v1.0.0):",
            s["body"],
        ),
        Paragraph("• <b>Audited cross-family legacy baseline:</b> Exact deterministic verification of all seven ML and DL "
                  "classifiers on the identical 38-record (MLII + V1) DS1/DS2 split (<i>N</i> = 41,889 test beats), expanding "
                  "reporting to full per-class precision, recall, specificity, F1, balanced accuracy, MCC, κ, and PR-AUC, "
                  "while correcting legacy code-vs.-manuscript discrepancies (e.g., S-recall floor 0.00% vs. 0.39%, "
                  "InceptionTime 6 vs. 3 modules, and 6 omitted non-V1 records).", s["bul"]),
        Paragraph("• <b>Forensic S-class collapse diagnosis &amp; 12-row single-factor ablation:</b> Quantifies exact "
                  "S→N/S→V error routing and false-alarm ratios (12.0–127.7 FP/TP), exposes the 65.11% DS1 validation S-beat "
                  "skew (only 314 training S beats), and executes all 10 morphology-only imbalance strategies (weighted CE, "
                  "focal loss [15], class-balanced focal, logit-adjusted CE [19], oversampling, ECG augmentation) plus basic "
                  "causal/full RR fusion on legacy DS1.", s["bul"]),
        Paragraph("• <b>Complete paired end-to-end CPU profiling (all 8 models):</b> Separates preprocessing (including "
                  "a 5-stage STFT profile) from forward passes at streaming (<i>B</i> = 1) and batched (<i>B</i> = 128) "
                  "regimes across 1 and 2 threads, adding exact re-fitted RBF-SVM and Random Forest footprints/latencies, "
                  "reconciling parameter counts, MACs, raw FP32 memory vs. serialized disk size, and the 600 ms post-R buffer.", s["bul"]),
        Paragraph("• <b>Strictly fair enhanced 3-seed benchmark &amp; ensembles:</b> Eliminates legacy training asymmetries "
                  "by combining record-stratified DS1 (721 training S beats, 2.30×), signal cleaning, per-beat z-normalization, "
                  "3× minority augmentation, shared causal Huber patient-template + RR features, weight-equivalent PyTorch MLP, "
                  "and validation-only thresholding across all 8 models (E1 cap-2500 + Holm–McNemar tests) and 3 independent "
                  "uncapped seeds ({42, 123, 2026}) for strictly causal (E2, +0 ms) and full-RR (E3, +1 beat) modes.", s["bul"]),
        Paragraph("• <b>Formal multi-objective Pareto &amp; clinical readiness analysis:</b> Maps Pareto frontiers across "
                  "size, end-to-end latency, macro-F1, and balanced accuracy, demonstrating metric-dependent rank flips and "
                  "providing appropriately moderated clinical claims.", s["bul"]),

        Paragraph(sc("II. Related Work"), s["h1"]),
        Paragraph("A. Literature Review", s["h2"]),
        Paragraph(
            "De Chazal <i>et al.</i> [2] established the standard MIT-BIH inter-patient DS1/DS2 benchmark, combining "
            "morphological ECG features with local and global heartbeat-interval descriptors via linear discriminants to "
            "reach 75.9% S-class and 77.7% V-class sensitivity without patient overlap. Comprehensive surveys by da Silva "
            "Luz <i>et al.</i> [3] and Ansari <i>et al.</i> [12] cataloged the transition from engineered features to deep "
            "learning, emphasizing that purely morphological inter-patient classifiers consistently suffer severe S-class "
            "degradation unless augmented with timing intervals or patient adaptation.",
            s["body"],
        ),
        Paragraph(
            "Among waveform-based neural methods, Kiranyaz <i>et al.</i> [4] demonstrated real-time patient-specific "
            "1D-CNNs, though patient-specific calibration requires labeled beats from each target patient. Khan <i>et al.</i> "
            "[5] investigated deep 1D residual networks paired with synthetic minority oversampling (SMOTE [16]), while "
            "Jing <i>et al.</i> [6] evaluated an improved ResNet-18 architecture for heartbeat classification. General "
            "sequence and time-series backbones—including multi-scale InceptionTime [7], residual learning [8], and LSTM "
            "[9]—have likewise been adopted for ECG classification, though cross-study comparison is complicated by "
            "differing beat windows, lead sets, and split protocols.",
            s["body"],
        ),
        Paragraph(
            "On evaluation and class imbalance, Sokolova and Lapalme [10] established the necessity of class-balanced "
            "measures beyond accuracy, Saito and Rehmsmeier [17] proved that PR-AUC is substantially more informative than "
            "ROC-AUC under extreme skew, and Chicco and Jurman [18] highlighted the robustness of MCC. For long-tailed "
            "training, Lin <i>et al.</i> [15] proposed focal loss to down-weight well-classified majority samples, while "
            "Menon <i>et al.</i> [19] showed that post-hoc or training-time log-prior logit adjustment yields Bayes-consistent "
            "balanced error minimization.",
            s["body"],
        ),
        Paragraph("B. Positioning and Research Gap", s["h2"]),
        Paragraph(
            "Prior MIT-BIH benchmarks rarely hold the exact two-lead record-wise split, input window, preprocessing "
            "boundary, training budget, class-weighting formula, and threshold-calibration policy constant across classical "
            "ML, 1D waveform DL, and 2D spectrogram DL simultaneously—nor do they report exact paired end-to-end CPU "
            "latency alongside algorithmic window delay and multi-seed variance. This work directly bridges that gap by "
            "contrasting an audited morphology-only baseline, a 12-row single-factor imbalance ablation, and a strictly "
            "fair 3-seed causal vs. non-causal enhanced benchmark on the exact same 41,889 untouched DS2 beats.",
            s["body"],
        ),
    ]
    story.append(two_col(p1_cols))
    story.append(PageBreak())

    # =====================================================================
    # PAGE 2: SEC. III METHODOLOGY (A: DATASET, SPLITS, TABLES I & II, FIG. 1)
    # =====================================================================
    p2_top = [
        Paragraph(sc("III. Methodology"), s["h1"]),
        Paragraph(
            "All experiments operate on the official 48-record PhysioNet MIT-BIH Arrhythmia Database v1.0.0 [1], [11], "
            "verified byte-for-byte via SHA-256 across all 144 raw <font name='Mono' size='7.3'>.dat/.hea/.atr</font> "
            "files against PhysioNet's <font name='Mono' size='7.3'>SHA256SUMS.txt</font>. Two strictly isolated "
            "experimental arms are reported on the identical 41,889-beat held-out DS2 test set: (1) an <i>audited legacy "
            "morphology-only arm</i> reproducing the initial submission verbatim, supplemented by exact classical re-fits "
            "and a 12-strategy single-factor imbalance ablation; and (2) a <i>strictly fair enhanced arm</i> removing all "
            "inter-family training confounds.",
            s["body"],
        ),
        Paragraph("A. Dataset, Eligibility, and Record-Wise Partitions", s["h2"]),
        Paragraph(
            "Starting from the 48 half-hour two-lead ambulatory recordings sampled at 360 Hz, ten recordings are excluded "
            "prior to partitioning: (i) <b>four paced recordings</b> (<font name='Mono' size='7.3'>102, 104, 107, 217</font>) "
            "per AAMI EC57 [13], leaving the standard 44 non-paced records (22 DS1, 22 DS2 [2]); and (ii) <b>six recordings "
            "lacking precordial lead V1</b> (which substitute V2, V4, or V5—omitted from our initial draft and now explicitly "
            "documented): <font name='Mono' size='7.3'>114, 124</font> from DS1 and <font name='Mono' size='7.3'>"
            "100, 103, 117, 123</font> from DS2. The resulting <b>38-record cohort</b> shares identical MLII (channel 0) "
            "and V1 (channel 1) derivations across every sample.",
            s["body"],
        ),
        Paragraph(
            "Per AAMI EC57 [13], expert beat annotations map to three classes: <b>N</b> (normal, bundle-branch, escape: "
            "<i>N, L, R, e, j</i>), <b>S</b> (supraventricular ectopic: <i>A, a, J, S</i>), and <b>V</b> (ventricular "
            "ectopic: <i>V, E</i>). Rare fusion (<i>F</i>) and unknown/paced (<i>Q</i>: /, <i>f</i>, <i>Q</i>) beats are "
            "excluded. Two tasks are formulated: <b>binary</b> (N vs. S+V) and <b>three-class</b> (N vs. S vs. V). Each "
            "annotated beat <i>r</i> is extracted with an asymmetric 0.9 s window of 324 samples/lead—108 samples (300 ms) "
            "pre-R and 216 samples (600 ms) post-R—discarding beats crossing recording boundaries, giving <b>88,974 total "
            "beats</b> (Table I). Auxiliary repository single-lead MLII evaluations (22 DS2 records, <i>N</i> = 49,294; "
            "and 18 shared DS2 records with 5 RR features, <i>N</i> = 41,889) are kept strictly separate from main tables.",
            s["body"],
        ),
        Paragraph(
            "Partitioning follows the record-wise inter-patient DS1/DS2 split [2] with <b>zero patient overlap</b>. "
            "Held-out test set <b>DS2 (18 records:</b> <font name='Mono' size='7.1'>105, 111, 113, 121, 200, 202, 210, "
            "212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234</font>; <b>41,889 beats</b>) is never used for fitting, "
            "normalization, feature scaling, or threshold tuning. Inside DS1 (20 records, 47,085 beats), Table II exposes "
            "a critical hidden flaw in the legacy split (<font name='Mono' size='7.2'>paper_ds1</font>, validation "
            "<font name='Mono' size='7.1'>201, 203, 209, 223</font>): because record 209 is dense in atrial premature "
            "beats, <b>65.11% (586/900) of DS1 S beats fell inside validation</b>, leaving only <b>314 S beats (0.86%, "
            "107.2:1 N:S ratio)</b> for training—5.74× fewer than in DS2 (1,801). In our enhanced protocol, we therefore "
            "introduce a strictly record-wise stratified DS1 partition (<font name='Mono' size='7.2'>stratified_ds1</font>, "
            "validation <font name='Mono' size='7.1'>109, 122, 207, 223</font>) that preserves an identical 16/4 split "
            "ratio and untouched DS2 test set while raising training S beats <b>2.30× (314 → 721)</b>.",
            s["body"],
        ),
    ]
    story.append(two_col(p2_top))
    story.append(Spacer(1, 3))

    # TABLE I & TABLE II side by side or stacked cleanly full-width
    t1_data = [
        ["Parameter", "Legacy Baseline (paper_ds1)", "Enhanced Protocol (strict_fair)"],
        ["Source Archive", "MIT-BIH v1.0.0 (144/144 files SHA-256 verified)", "Identical (zero external data)"],
        ["ECG Leads / Rate", "MLII + V1 (2 leads) @ 360 Hz (raw mV)", "MLII + V1 @ 360 Hz + ecg_clean filter"],
        ["Beat Window", "0.9 s = 324 smp/lead (108 pre, 216 post R)", "Identical (600 ms post-R buffer)"],
        ["Excluded Records (10)", "4 paced (102,104,107,217) + 6 no-V1 (100,103,114,117,123,124)", "Identical (38 records total)"],
        ["DS1 Train / Val Split", "16 rec. train / 4 rec. val (201, 203, 209, 223)", "16 rec. train / 4 rec. val (109, 122, 207, 223)"],
        ["Held-Out Test (DS2)", "18 disjoint records (41,889 beats; untouched)", "Identical 18 records (41,889 beats)"],
        ["R-Peak Source", "Ground-truth .atr annotations (isolated beats)", "Identical (ground-truth .atr)"],
        ["Class Mapping", "AAMI EC57: N, S, V (drop F, Q)", "Identical (binary N vs. S+V; 3-class N/S/V)"],
        ["Timing / Context Feats", "None (morphology-only baseline)", "E2 causal: 16 (+0 ms) | E3 full: 20 (+1 beat)"],
        ["Random Seeds", "Single run (seed = 42)", "E1: seed 42 | E2 & E3: 3 seeds {42, 123, 2026}"],
        ["Normalization / Aug.", "Model-specific; train σ=0.01 noise (1D DL only)", "Shared beat_z + 3× minority ECG aug."],
    ]
    story.append(KeepTogether([
        Paragraph(sc_cap("TABLE I. Dataset and Experimental Configuration Comparison (Legacy vs. Enhanced Protocols)"), s["tcap"]),
        ieee_table(
            t1_data,
            col_widths=[1.35 * 72, 2.86 * 72, 2.915 * 72],
            aligns=["LEFT", "LEFT", "LEFT"],
            font_size=6.25, pad_v=1.55, pad_h=3.0,
        ),
    ]))
    story.append(Spacer(1, 2.5))

    t2_data = [
        ["Split Scheme / Subset (Records)", "N Beats (%)", "S Beats (%)", "V Beats (%)", "Binary S+V (%)", "Total Beats", "N : S Ratio"],
        ["paper_ds1 — Train (16 DS1 rec.)", "33,661 (92.08%)", "314 (0.86%)", "2,582 (7.06%)", "2,896 (7.92%)", "36,557", "107.2 : 1"],
        ["paper_ds1 — Val (201, 203, 209, 223)", "8,826 (83.83%)", p_b("586 (5.57%)", "cell_rb", 6.2), "1,116 (10.60%)", "1,702 (16.17%)", "10,528", "15.1 : 1"],
        ["stratified_ds1 — Train (16 DS1 rec.)", "33,936 (90.17%)", p_b("721 (1.92%)", "cell_rb", 6.2), "2,977 (7.91%)", "3,698 (9.83%)", "37,634", "47.1 : 1"],
        ["stratified_ds1 — Val (109, 122, 207, 223)", "8,551 (90.48%)", "179 (1.89%)", "721 (7.63%)", "900 (9.52%)", "9,451", "47.8 : 1"],
        ["Held-Out Test — DS2 (18 rec., untouched)", "36,872 (88.02%)", "1,801 (4.30%)", "3,216 (7.68%)", "5,017 (11.98%)", "41,889", "20.5 : 1"],
        [p_b("Grand Total (38 MLII+V1 records)", "cell_lb", 6.2), p_b("79,359 (89.19%)", "cell_rb", 6.2), p_b("2,701 (3.04%)", "cell_rb", 6.2),
         p_b("6,914 (7.77%)", "cell_rb", 6.2), p_b("9,615 (10.81%)", "cell_rb", 6.2), p_b("88,974", "cell_rb", 6.2), p_b("29.4 : 1", "cell_rb", 6.2)],
    ]
    story.append(KeepTogether([
        Paragraph(sc_cap("TABLE II. Audited Number of Heartbeats Per AAMI EC57 Class Across Legacy and Record-Stratified Partitions"), s["tcap"]),
        ieee_table(
            t2_data,
            col_widths=[2.02 * 72, 0.96 * 72, 0.86 * 72, 0.90 * 72, 0.90 * 72, 0.72 * 72, 0.765 * 72],
            aligns=["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"],
            font_size=6.2, pad_v=1.6, pad_h=2.5,
            highlight_rows={2: HL_WARN, 3: HL_SOFT, 6: HL_GRAY},
            mid_rules=[3, 5, 6],
        ),
        Paragraph(
            "Both DS1 schemes partition the exact same 20 DS1 recordings (47,085 beats; 900 S beats) and leave all 18 DS2 test recordings "
            "(41,889 beats) completely identical and disjoint. Legacy paper_ds1 train records: 101, 106, 108, 109, 112, 115, 116, 118, 119, "
            "122, 205, 207, 208, 215, 220, 230; legacy paper_ds1 places 586/900 (65.11%) of DS1 S beats outside training. Record-stratified "
            "stratified_ds1 retains 80.1% (721/900, 2.30×) of DS1 S beats in training and matches the natural ~1.9% S prevalence across train and val.",
            s["tnote"],
        ),
    ]))

    story.append(Spacer(1, 2))
    story.append(KeepTogether([
        fit_img(FIG / "fig1_workflow_pipeline.png", CW * 0.99, 232),
        Paragraph(
            "<b>Fig. 1.</b> End-to-end two-lead isolated heartbeat classification workflow on MIT-BIH DS1/DS2 (38 MLII + V1 records, "
            "88,974 beats), replacing the initial draft diagram. Explicit dashed boundary shows the paired end-to-end timed inference "
            "pipeline encompassing both preprocessing (scaling, STFT spectrogram conversion, or z-normalization) and model forward pass.",
            s["fcap"],
        ),
    ]))
    story.append(PageBreak())

    # =====================================================================
    # PAGE 3: FIGS. 2 & 3 + III.B MODELS + TABLE III + III.C/D + EQUATIONS
    # =====================================================================
    # Enlarge Page 3 figs slightly to fill ~94% cleanly
    img_w = fit_img(FIG / "fig2_authentic_stft_waveforms.jpg", CW * 0.50, 178)
    img_b = fit_img(FIG / "fig2b_buffering_delay_comparison.png", CW * 0.48, 178)
    f23 = Table([[img_w, img_b]], colWidths=[CW * 0.51, CW * 0.49])
    f23.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 1.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 1.5),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(KeepTogether([
        f23,
        Paragraph(
            "<b>Fig. 2 (left).</b> Representative authentic MIT-BIH two-lead waveforms and log-magnitude STFT spectrograms for N, S, and V "
            "beats (narrow-QRS S mimics N closely; V exhibits broad low-frequency repolarization shifts). "
            "<b>Fig. 3 (right).</b> Streaming algorithmic latency comparison illustrating the fixed 600 ms post-R window buffering delay "
            "versus sub-5 ms neural compute time, and showing why strictly causal pre-RR adds +0 ms whereas post-RR adds one full cardiac cycle (~1,000 ms at 60 bpm).",
            s["fcap"],
        ),
    ]))

    t3_data = [
        ["Model (Family)", "Input Shape", "Verified Architecture Specification", "Legacy Hyperparameters (seed=42)", "Enhanced strict_fair Protocol"],
        ["RBF-SVM (ML)", "(648,) / +RR", "SVC(kernel='rbf', C=1.0, γ='scale', cache=1000)", "val_select(unw. vs. balanced)", "Balanced Euclid. RR scale; C=1.0"],
        ["Random Forest (ML)", "(648,) / +RR", "200 trees, max_feat=√p, min_leaf=2, Gini", "val_select(unw. vs. bal_sub)", "200 trees, shared n_jobs threading"],
        ["MLP (sklearn ML)", "(648,) / +RR", "Dense 648→128→64→C (ReLU), Adam, α=1e-4", "batch 256, max_iter 60*, early stop", "max_iter 60, +RR/template concat"],
        ["MLP-PyTorch (DL)†", "(648,) / +RR", "Weight-equiv. 648→128→64→C (+RRFusionNet)", "Not in legacy submission", "AdamW 1e-3, 30 ep, cosine LR, pat 6"],
        ["2D-CNN STFT (DL)", "(2,32,32) / +RR", "4×Conv2d(3×3)-BN-ReLU [16,32,64,64], Pool, Drop 0.4", "30 ep, pat 6, RLROP, sqrt w_S=6.23", "Shared 30 ep, pat 6, logit_adj, +RR"],
        ["InceptionTime (DL)", "(2,324) / +RR", "6 modules‡ (b=32, k∈{9,19,39}, 128ch), Drop 0.2", "15 ep, pat 4, inv w_S=38.81, σ=0.01", "Shared 30 ep, pat 6, logit_adj, +RR"],
        ["ResNet18-1D (DL)", "(2,324) / +RR", "Half-width [32,64,128,256], stem k=7 s=2, GAP", "20 ep, pat 5, inv w_S=38.81, σ=0.01", "Shared 30 ep, pat 6, logit_adj, +RR"],
        ["BiLSTM (DL)", "(324,2) / +RR", "2-layer BiLSTM (h=64/dir→128), Drop 0.3, clip 1.0", "15 ep, pat 4, inv w_S=38.81, σ=0.01", "Shared 30 ep, pat 6, logit_adj, +RR"],
    ]
    story.append(KeepTogether([
        Paragraph(sc_cap("TABLE III. Evaluated Models, Exact Verified Layer Specifications, and Training Protocols"), s["tcap"]),
        ieee_table(
            t3_data,
            col_widths=[1.05 * 72, 0.78 * 72, 2.08 * 72, 1.56 * 72, 1.655 * 72],
            aligns=["LEFT", "CENTER", "LEFT", "LEFT", "LEFT"],
            font_size=5.85, pad_v=1.55, pad_h=2.1,
            highlight_rows={4: HL_SOFT, 5: HL_GRAY},
        ),
        Paragraph(
            "*Legacy controlled MLP used max_iter=60 (script 33 used 30). †Weight-equivalent PyTorch MLP1D removes sklearn's 4.07× .joblib "
            "Adam-moment disk bloat and 38× single-beat Python wrapper latency. ‡Code audit correction: original submission stated '3 Inception "
            "modules'; executable repository code implements 6 modules (118,851 three-class parameters). BiLSTM legacy three-class used inverse "
            "weighting (w_S = 38.81), not sqrt as misstated in the initial draft.",
            s["tnote"],
        ),
    ]))
    story.append(Spacer(1, 2))

    p3_cols = [
        Paragraph("B. Evaluated Architectures and Code-Audit Corrections", s["h2"]),
        Paragraph(
            "Seven architectures from the initial submission plus a weight-equivalent PyTorch MLP (<font name='Mono' size='7.3'>MLP-PyTorch</font>, "
            "eliminating framework bias between scikit-learn and PyTorch) are evaluated (Table III). Classical models "
            "(RBF-SVM, RF, MLP) receive flattened 648-D segments processed by training-only median imputation and "
            "standardization. For 2D-CNN (STFT), each lead is transformed using a <b>Hann window</b> (correcting the "
            "initial draft's 'Hanning' terminology), fast Fourier transform (FFT) length 64, hop length 16 (48-sample "
            "overlap, <font name='Mono' size='7.2'>center=False</font>), log-magnitude compression log(1 + |<i>X</i>|), "
            "bilinear resizing to 32 × 32, and training-set z-normalization (fixing a legacy fp16 cache double-normalization "
            "artifact). Four convolutional blocks ([16, 32, 64, 64] channels, BatchNorm, ReLU, MaxPool, global average "
            "pooling, Dropout 0.4) yield 60,674 binary / 60,739 three-class parameters. Raw-waveform DL baselines comprise "
            "<b>6-module</b> InceptionTime [7] (118,851 params), half-width ResNet18-1D [6], [8] (964,483 params), and "
            "2-layer BiLSTM [9] (134,531 params, gradient clip 1.0).",
            s["body"],
        ),
        Paragraph("C. Ten-Axis Legacy Confound Audit &amp; Strictly Fair Enhanced Protocol", s["h2"]),
        Paragraph(
            "Auditing the original training scripts uncovered subtle asymmetries favoring individual families: (i) classical "
            "ML searched two weighting options on validation while DL used one fixed scheme; (ii) three-class 2D-CNN used "
            "square-root weighting (<i>w</i><sub>S</sub> = 6.23) whereas 1D DL used harsh inverse weighting "
            "(<i>w</i><sub>S</sub> = 38.81, amplifying S gradients 107.2× over N); (iii) DL models trained with unequal "
            "epoch/patience/scheduler budgets (30/6/ReduceLROnPlateau for 2D-CNN vs. 15/4/none for InceptionTime &amp; "
            "BiLSTM); (iv) Gaussian noise (σ = 0.01) was given exclusively to 1D DL; (v) binary decision alert rates "
            "varied 4.04× (7.31%–29.56% vs. 11.98% prevalence); and (vi) <font name='Mono' size='7.2'>paper_ds1</font> "
            "withheld 65.11% of DS1 S beats in validation.",
            s["body"],
        ),
        Paragraph(
            "To eliminate every confound identically across all eight architectures—with <b>zero test-set leakage</b>—"
            "our enhanced <font name='Mono' size='7.2'>strict_fair</font> pipeline combines six shared components: "
            "(1) <b>record-stratified DS1</b> (<font name='Mono' size='7.2'>stratified_ds1</font>, 721 training S beats, "
            "2.30×); (2) <b>ECG cleaning</b> (<font name='Mono' size='7.2'>ecg_clean</font>: linear detrend, 0.5–40 Hz "
            "4th-order Butterworth bandpass, 60 Hz notch); (3) <b>per-beat z-normalization</b> (<font name='Mono' size='7.2'>"
            "beat_z</font>); (4) <b>3× minority ECG augmentation</b> (random amplitude scaling, Gaussian noise, low-frequency "
            "baseline wander, and ±6-sample shift); (5) <b>shared all-beat RR + causal Huber patient-template descriptors</b> "
            "(computed strictly without test labels: <b>16 strictly causal features</b> in <b>E2</b> using only past/current "
            "beats, adding <b>+0 ms</b> algorithmic delay; or <b>20 full-RR features</b> in <b>E1/E3</b> including post-RR "
            "from the next beat, adding <b>+1 cardiac cycle</b>), fused into neural models via a lightweight 32-unit residual "
            "MLP branch (<font name='Mono' size='7.2'>RRFusionNet(32)</font>, +512–4,640 params) and into classical models "
            "via balanced Euclidean feature scaling; and (6) <b>unified optimization</b> (logit-adjusted cross-entropy [19], "
            "30 epochs, patience 6, AdamW lr = 10<sup>−3</sup>, cosine LR decay, grad-clip 1.0) plus <b>validation-only "
            "operating-point tuning</b> (reporting both <font name='Mono' size='7.2'>default</font> argmax and joint "
            "accuracy/Macro-F1/S-recall multiplier tuning <font name='Mono' size='7.2'>val_joint</font> selected solely "
            "on DS1 validation). We run three regimes: <b>E1</b> (all 8/8 models, seed 42, full-RR 20 features, uniform "
            "<font name='Mono' size='7.2'>normal_cap=2500</font> enabling exact comparison against slow 1D sequence models "
            "on 2 CPU cores), <b>E2</b> (6/6 uncapped models across <b>3 seeds {42, 123, 2026}</b>, strictly causal +0 ms), "
            "and <b>E3</b> (5/5 uncapped models across <b>3 seeds {42, 123, 2026}</b>, full-RR +1 beat). Pairwise E1 accuracy "
            "differences are tested via two-sided McNemar's test with Holm–Bonferroni correction (α = 0.05).",
            s["body"],
        ),
        Paragraph("D. Classification Metrics, Timing Protocol, and Pareto Formulation", s["h2"]),
        Paragraph(
            "For each class <i>c</i> with counts TP<sub><i>c</i></sub>, FP<sub><i>c</i></sub>, FN<sub><i>c</i></sub>, "
            "and TN<sub><i>c</i></sub>, precision <i>P</i><sub><i>c</i></sub> = TP<sub><i>c</i></sub>/(TP<sub><i>c</i></sub>+FP<sub><i>c</i></sub>), "
            "recall (sensitivity) <i>R</i><sub><i>c</i></sub>, specificity Sp<sub><i>c</i></sub>, F1<sub><i>c</i></sub>, "
            "Macro-F1, and Balanced Accuracy (BalAcc) are defined as [10]:",
            s["body"],
        ),
        CenteredEquation("R<sub>c</sub> = TP<sub>c</sub> / (TP<sub>c</sub> + FN<sub>c</sub>), &nbsp; Sp<sub>c</sub> = TN<sub>c</sub> / (TN<sub>c</sub> + FP<sub>c</sub>)", "1"),
        CenteredEquation("F1<sub>c</sub> = 2 P<sub>c</sub> R<sub>c</sub> / (P<sub>c</sub> + R<sub>c</sub>), &nbsp; MF1 = (1/K) &Sigma;<sub>c</sub> F1<sub>c</sub>", "2"),
        CenteredEquation("BalAcc = (1/K) &Sigma;<sub>c=1..K</sub> R<sub>c</sub>", "3"),
        Paragraph(
            "We complement these with weighted-F1, MCC [18], Cohen's κ, ROC-AUC, and PR-AUC (average precision [17]). "
            "Unlike our initial submission—whose Eq. (3) excluded preprocessing and mixed thread counts—paired CPU "
            "latency is measured inside a single <font name='Mono' size='7.2'>time.perf_counter()</font> loop "
            "on an Intel Xeon 2.60 GHz CPU (2 vCPUs, AVX-512, Linux 6.1, Python 3.11, PyTorch 2.x, scikit-learn 1.x) "
            "under <font name='Mono' size='7.2'>torch.inference_mode()</font>, guaranteeing exact additivity:",
            s["body"],
        ),
        CenteredEquation("t<sub>e2e</sub> <font name='STIX'>=</font> t<sub>pre</sub> <font name='STIX'>+</font> t<sub>model</sub><font name='STIX'>,</font> &nbsp; D<sub>stream</sub> <font name='STIX'>=</font> T<sub>post</sub> <font name='STIX'>+</font> t<sub>e2e</sub>", "4"),
        Paragraph(
            "where <i>T</i><sub>post</sub> = 216 / 360 Hz = <b>600.0 ms</b> is the mandatory post-R buffering wait before "
            "inference begins (Fig. 3). Streaming (<i>B</i> = 1; 50 warm-up / 300 repeats for MLP &amp; 2D-CNN, 25 / 100–200 "
            "for deeper 1D DL, 15 / 40–80 for classical SVM/RF) and batched (<i>B</i> = 128) medians and 95th percentiles "
            "(P95) are recorded at 1 and 2 threads. Finally, given quality objective <i>Q</i>(<i>m</i>) (e.g., MF1 or BalAcc) "
            "and cost <i>C</i>(<i>m</i>) (serialized MB or <i>t</i><sub>e2e</sub>), a model <i>m</i>* is Pareto-optimal "
            "(<i>m</i>* ∈ <i>P</i>*) if no competing model <i>m</i> satisfies:",
            s["body"],
        ),
        CenteredEquation("Q(m) <font name='STIX'>≥</font> Q(m*) &nbsp;<font name='STIX'>∧</font>&nbsp; C(m) <font name='STIX'>≤</font> C(m*) &nbsp; <font name='STIX'>(strict in ≥ 1)</font>", "5"),
    ]
    story.append(two_col(p3_cols))
    story.append(PageBreak())

    # =====================================================================
    # PAGE 4: IV. RESULTS — A. BINARY (TABLE IV, FIGS. 4–5) & B. 3-CLASS (TABLE V)
    # =====================================================================
    p4_top = [
        Paragraph(sc("IV. Results and Discussion"), s["h1"]),
        Paragraph("A. Legacy Morphology-Only Binary Classification (N vs. S+V)", s["h2"]),
        Paragraph(
            "All seven legacy binary confusion matrices passed exact deterministic audit: every matrix sums to "
            "[36,872 N, 5,017 S+V] (<i>N</i> = 41,889) and matches our initial submission to 2 decimal places "
            "(&lt;10<sup>−6</sup>% deviation). Table IV expands reporting with full per-class precision, recall, F1, "
            "balanced accuracy, MCC, κ, uniform real-DS2 continuous-score PR-AUC (E1), and verified 3-seed enhanced "
            "causal Macro-F1 (E2)—leaving <b>zero unpopulated cells</b>.",
            s["body"],
        ),
        Paragraph(
            "Figs. 4–5 expose a sharp precision–recall dichotomy where switching from accuracy to balanced accuracy "
            "<b>immediately flips model rankings</b>. <b>2D-CNN (STFT)</b> leads accuracy (92.45%), Macro-F1 (78.34%), "
            "MCC (0.591), and abnormal precision (80.28%; only 604 FP), <b>yet misses 50.99% of abnormal beats</b> "
            "(2,558 FN; 49.01% recall). Conversely, <b>MLP leads balanced accuracy (80.39%)</b> (80.17% recall, 995 FN) "
            "and <b>InceptionTime leads abnormal sensitivity (81.34%, 936 FN)</b>, but trigger 7,146 and 8,300 false "
            "alarms (~17%–20% of all beats; precision 36.01% and 32.96%). ResNet18-1D (MCC 0.259) and BiLSTM (MCC 0.198) "
            "generalize poorly from 16 unfiltered training records.",
            s["body"],
        ),
    ]
    story.append(two_col(p4_top))

    # TABLE IV (dynamic from CSVs — ZERO pending!)
    e1_bin_map = e1_df[(e1_df["task"] == "binary") & (e1_df["decision_rule"] == "default")].set_index("model")
    e2_bin_map = ms3_df[(ms3_df["regime"] == "E2_causal") & (ms3_df["task"] == "binary") & (ms3_df["decision_rule"] == "default")].set_index("model")
    m2k = {
        "RBF-SVM": "RBF_SVM", "Random Forest": "Random_Forest", "MLP": "MLP",
        "2D-CNN (STFT)": "2D_CNN_STFT", "InceptionTime": "InceptionTime",
        "ResNet18-1D": "ResNet18_1D", "BiLSTM": "BiLSTM",
    }
    bmax = {c: bdf[c].max() for c in [
        "accuracy_pct", "balanced_accuracy_pct", "macro_f1_pct", "weighted_f1_pct",
        "mcc", "cohen_kappa", "N_precision_pct", "N_recall_spec_pct" if "N_recall_spec_pct" in bdf.columns else "N_recall_pct",
        "N_f1_pct", "SV_precision_pct", "SV_recall_sens_pct" if "SV_recall_sens_pct" in bdf.columns else "SV_recall_pct", "SV_f1_pct",
    ]}
    n_rec_col = "N_recall_spec_pct" if "N_recall_spec_pct" in bdf.columns else "N_recall_pct"
    sv_rec_col = "SV_recall_sens_pct" if "SV_recall_sens_pct" in bdf.columns else "SV_recall_pct"
    best_e1_ap = max(float(e1_bin_map.loc[k, "pr_auc_ap"]) for k in m2k.values())
    best_e2_mf1 = max(float(e2_bin_map.loc[k, "macro_f1_pct_mean"]) for k in m2k.values() if k in e2_bin_map.index)

    def bfmt(v, mx, dec=2, fs=5.75):
        txt = f"{v:.{dec}f}"
        return p_b(txt, "cell_rb", fs) if abs(v - mx) < 1e-6 else txt

    t4_rows = [["Model", "Acc%", "BalAcc%", "MF1%", "WF1%", "MCC", "κ", "N P%", "N R/Sp%", "N F1%", "SV P%", "SV R%", "SV F1%", "E1 AP†", "Enh. MF1‡"]]
    for _, r in bdf.iterrows():
        mk = m2k[r["model"]]
        ap_v = float(e1_bin_map.loc[mk, "pr_auc_ap"])
        ap_c = p_b(f"{ap_v:.3f}", "cell_rb", 5.75) if abs(ap_v - best_e1_ap) < 1e-6 else f"{ap_v:.3f}"
        if mk in e2_bin_map.index:
            mm, ms_v = float(e2_bin_map.loc[mk, "macro_f1_pct_mean"]), float(e2_bin_map.loc[mk, "macro_f1_pct_std"])
            mf_c = p_b(f"{mm:.2f}±{ms_v:.2f}", "cell_cb", 5.65) if abs(mm - best_e2_mf1) < 1e-6 else f"{mm:.2f}±{ms_v:.2f}"
        else:
            mf_c = f"{float(e1_bin_map.loc[mk, 'macro_f1_pct']):.2f}§"
        t4_rows.append([
            r["model"],
            bfmt(r["accuracy_pct"], bmax["accuracy_pct"]),
            bfmt(r["balanced_accuracy_pct"], bmax["balanced_accuracy_pct"]),
            bfmt(r["macro_f1_pct"], bmax["macro_f1_pct"]),
            bfmt(r["weighted_f1_pct"], bmax["weighted_f1_pct"]),
            bfmt(r["mcc"], bmax["mcc"], 3),
            bfmt(r["cohen_kappa"], bmax["cohen_kappa"], 3),
            bfmt(r["N_precision_pct"], bmax["N_precision_pct"]),
            bfmt(r[n_rec_col], bmax[n_rec_col]),
            bfmt(r["N_f1_pct"], bmax["N_f1_pct"]),
            bfmt(r["SV_precision_pct"], bmax["SV_precision_pct"]),
            bfmt(r[sv_rec_col], bmax[sv_rec_col]),
            bfmt(r["SV_f1_pct"], bmax["SV_f1_pct"]),
            ap_c, mf_c,
        ])
    story.append(KeepTogether([
        Paragraph(sc_cap("TABLE IV. Audited Binary Classification Performance on Held-Out DS2 (N = 41,889; N = 36,872, S+V = 5,017)"), s["tcap"]),
        ieee_table(
            t4_rows,
            col_widths=[67.5] + [30.1] * 12 + [32.3, 52.0],
            aligns=["LEFT"] + ["RIGHT"] * 13 + ["CENTER"],
            font_size=5.75, pad_v=1.8, pad_h=1.45,
            highlight_rows={4: HL_GRAY},
        ),
        Paragraph(
            "Cols. 1–12 report audited legacy morphology-only (paper_ds1, seed 42) metrics (%); best per column in bold. "
            "†Uniform real-DS2 binary PR-AUC (average precision) under enhanced E1 cap-2500 (MLP-PyTorch = 0.781). "
            "Exact reproduced paper_ds1 morphology-only ROC-AUC / PR-AUC: 2D-CNN (STFT) 0.892/<b>0.677</b>, RBF-SVM 0.865/0.582, "
            "RF 0.848/0.575, MLP 0.798/0.553. ‡Three-seed {42, 123, 2026} (ddof=1) uncapped strictly causal E2 Macro-F1 (%) from Sec. IV-E; "
            "§compute-bounded 1D models (InceptionTime, BiLSTM) report uniform E1 cap-2500 seed-42 Macro-F1.",
            s["tnote"],
        ),
    ]))

    # Fig. 4 (binary bar metrics) + Fig. 5 (all 7 audited binary confusion matrices!)
    story.append(KeepTogether([
        fit_img(FIG / "fig3_binary_performance.png", CW * 0.88, 126),
        Paragraph(
            "<b>Fig. 4.</b> Legacy binary performance on held-out DS2 (<i>N</i> = 41,889): (a) Accuracy vs. Balanced Accuracy and Macro-F1; "
            "(b) Abnormal (S+V, <i>n</i> = 5,017) precision, sensitivity, and F1 showing clear precision–recall rank flips across architectures.",
            s["fcap"],
        ),
    ]))
    story.append(KeepTogether([
        fit_img(FIG / "fig4_all_binary_confusion_matrices.png", CW * 0.84, 148),
        Paragraph(
            "<b>Fig. 5.</b> Row-normalized binary confusion matrices for all seven legacy models on held-out DS2 (36,872 N; 5,017 S+V). "
            "2D-CNN (STFT) achieves 98.4% specificity (604 FP) but misses 51.0% of abnormal beats (2,558 FN), whereas MLP and InceptionTime "
            "recover 80.2% and 81.3% abnormal recall at 7,146 and 8,300 false alarms.",
            s["fcap"],
        ),
    ]))
    story.append(Spacer(1, 2))

    p4_mid = [
        Paragraph("B. Legacy Three-Class Classification and S-Class Collapse", s["h2"]),
        Paragraph(
            "All seven legacy three-class confusion matrices verified exact row totals [36,872 N, 1,801 S, 3,216 V] "
            "(<i>N</i> = 41,889). Note a key audit correction to our initial submission: its prose stated the S-beat "
            "sensitivity range as '0.39% to 7.55%', inadvertently omitting Random Forest (<b>0.00%</b>, zero true positives). "
            "The true audited range is <b>0.00% to 7.55%</b> (Table V). While 2D-CNN (STFT) leads accuracy (87.21%), "
            "Macro-F1 (56.17%), MCC (0.438), and V-class F1 (67.96%), and ResNet18-1D leads balanced accuracy (59.89%; "
            "V recall 92.23%), <b>every classifier collapses on supraventricular ectopic (S) beats</b> (precision "
            "0.00%–7.70%, F1 0.00%–7.63%). High S specificity (88.1%–100.0%) is purely a prevalence artifact "
            "(95.7% negative rate) and must not be mistaken for clinically useful detection.",
            s["body"],
        ),
        Paragraph(
            "Ventricular ectopic (V) beats are far easier to separate morphologically because aberrant myocardial conduction "
            "produces wide (&gt;120 ms), notched QRS complexes and discordant T waves; all models achieve 56.3%–92.2% V "
            "recall, though inverse-weighted 1D DL suffers lower V precision (23.0%–35.9%) than sqrt-weighted 2D-CNN "
            "(63.00%). Table VI and Figs. 6–7 on the following page dissect the exact disposition of all 1,801 DS2 S beats "
            "and false-positive alarm burden.",
            s["body"],
        ),
    ]
    story.append(two_col(p4_mid))

    # TABLE V (Three-class legacy full per-class metrics)
    tmax = {c: tdf[c].max() for c in [
        "accuracy_pct", "balanced_accuracy_pct", "macro_f1_pct", "mcc",
        "S_precision_pct", "S_recall_pct", "S_f1_pct", "S_specificity_pct",
        "V_precision_pct", "V_recall_pct", "V_f1_pct", "V_specificity_pct",
    ]}
    t5_rows = [["Model", "Acc%", "BalAcc%", "MF1%", "MCC", "N P / R / F1 (%)", "S P%", "S R%", "S F1%", "S Sp%", "V P%", "V R%", "V F1%", "V Sp%"]]
    for _, r in tdf.iterrows():
        t5_rows.append([
            r["model"],
            bfmt(r["accuracy_pct"], tmax["accuracy_pct"]),
            bfmt(r["balanced_accuracy_pct"], tmax["balanced_accuracy_pct"]),
            bfmt(r["macro_f1_pct"], tmax["macro_f1_pct"]),
            bfmt(r["mcc"], tmax["mcc"], 3),
            f"{r['N_precision_pct']:.1f} / {r['N_recall_pct']:.1f} / {r['N_f1_pct']:.1f}",
            bfmt(r["S_precision_pct"], tmax["S_precision_pct"]),
            bfmt(r["S_recall_pct"], tmax["S_recall_pct"]),
            bfmt(r["S_f1_pct"], tmax["S_f1_pct"]),
            bfmt(r["S_specificity_pct"], tmax["S_specificity_pct"]),
            bfmt(r["V_precision_pct"], tmax["V_precision_pct"]),
            bfmt(r["V_recall_pct"], tmax["V_recall_pct"]),
            bfmt(r["V_f1_pct"], tmax["V_f1_pct"]),
            bfmt(r["V_specificity_pct"], tmax["V_specificity_pct"]),
        ])
    t5 = ieee_table(
        t5_rows,
        col_widths=[68.0, 31.0, 33.0, 30.0, 27.0, 72.0, 30.0, 29.0, 30.0, 32.0, 31.0, 31.0, 31.0, 38.0],
        aligns=["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "CENTER"] + ["RIGHT"] * 8,
        font_size=5.75, pad_v=1.8, pad_h=1.45,
        highlight_rows={4: HL_GRAY},
    )
    t5.setStyle(TableStyle([
        ("BACKGROUND", (6, 1), (8, 7), HL_WARN),
        ("BACKGROUND", (6, 0), (8, 0), colors.HexColor("#F8DFDF")),
    ]))
    story.append(KeepTogether([
        Paragraph(sc_cap("TABLE V. Audited Legacy Three-Class Per-Class &amp; Aggregate Performance on DS2 (N = 41,889; Seed = 42)"), s["tcap"]),
        t5,
        Paragraph(
            "Class totals: N = 36,872 (88.02%), S = 1,801 (4.30%), V = 3,216 (7.68%). Shaded columns highlight universal S-class collapse "
            "(F1 = 0.00%–7.63%). Best value per column in bold. Harmonized 3-seed {42, 123, 2026} three-class results appear in Table X.",
            s["tnote"],
        ),
    ]))
    story.append(PageBreak())

    # =====================================================================
    # PAGE 5: FIGS. 6 & 7 + TABLE VI + SEC. IV.C ROOT-CAUSE & TABLE VII (S1–S10 + R1–R2)
    # =====================================================================
    story.append(KeepTogether([
        fit_img(FIG / "fig5_three_class_metrics_heatmap.png", CW * 0.96, 150),
        Paragraph(
            "<b>Fig. 6.</b> Legacy three-class performance on held-out DS2 (<i>N</i> = 41,889): (a) Accuracy, Balanced Accuracy, and Macro-F1; "
            "(b) Complete per-class precision, recall, and F1 heatmap highlighting universal minority collapse on the S class (dashed red box).",
            s["fcap"],
        ),
    ]))
    story.append(KeepTogether([
        fit_img(FIG / "fig6_s_class_error_and_cm.png", CW * 0.96, 140),
        Paragraph(
            "<b>Fig. 7.</b> (a) Row-normalized legacy three-class confusion matrix for 2D-CNN (STFT) on DS2. "
            "(b) Disposition of all 1,801 true DS2 S beats: 64.5%–97.9% are absorbed into Normal (N), leaving only 0–136 true positives.",
            s["fcap"],
        ),
    ]))

    # TABLE VI: S-class forensic error breakdown
    t6_rows = [["Model", "S→N (Missed)", "S→S (TP)", "S→V (Conf.)", "Total Missed S", "FP: N→S", "FP: V→S", "Total Pred. S", "FP : TP Ratio"]]
    for _, r in sdf.iterrows():
        tp = int(r["S_pred_as_S_TP"])
        sn, sv_c = int(r["S_pred_as_N"]), int(r["S_pred_as_V"])
        miss = sn + sv_c
        fp_n, fp_v = int(r["FP_N_as_S"]), int(r["FP_V_as_S"])
        tot_p = tp + fp_n + fp_v
        ratio_str = "∞ (0 TP)" if tp == 0 else f"{(fp_n + fp_v) / tp:.1f} : 1"
        t6_rows.append([
            r["model"],
            f"{sn:,} ({100*sn/1801:.1f}%)",
            p_b(f"{tp} ({100*tp/1801:.2f}%)", "cell_rb", 5.8) if tp == 136 else f"{tp} ({100*tp/1801:.2f}%)",
            f"{sv_c} ({100*sv_c/1801:.1f}%)",
            f"{miss:,} ({100*miss/1801:.2f}%)",
            f"{fp_n:,}", f"{fp_v:,}", f"{tot_p:,}",
            p_b(ratio_str, "cell_rb", 5.8) if tp == 136 else ratio_str,
        ])
    story.append(KeepTogether([
        Paragraph(sc_cap("TABLE VI. Forensic Breakdown of True S-Class Beats (n = 1,801) and False S Alarms on DS2 (N = 41,889)"), s["tcap"]),
        ieee_table(
            t6_rows,
            col_widths=[74, 65, 58, 56, 67, 45, 43, 52, 53],
            aligns=["LEFT"] + ["RIGHT"] * 8,
            font_size=5.8, pad_v=1.55, pad_h=2.0,
            highlight_rows={4: HL_GRAY},
        ),
    ]))
    story.append(Spacer(1, 2))

    p5_mid = [
        Paragraph("C. Why Class Weighting Failed &amp; Single-Factor Ablation", s["h2"]),
        Paragraph(
            "Five compounding mechanisms explain universal S-class collapse under legacy morphology-only training: "
            "<b>(1) DS1 validation depletion:</b> placing 586/900 DS1 S beats in validation leaves only 314 training S beats "
            "(107.2:1 N:S), so loss reweighting memorizes patient-specific beats rather than inter-patient variability. "
            "<b>(2) Narrow-QRS mimicry:</b> supraventricular premature beats conduct down the normal His–Purkinje system, "
            "producing QRS complexes nearly identical to each patient's own sinus beats. "
            "<b>(3) Missing prematurity cues:</b> the 300 ms pre-R window ends after the preceding R-peak whenever heart "
            "rate is &lt;200 bpm, rendering beat prematurity invisible. "
            "<b>(4) Extreme gradient noise under <i>w</i><sub>S</sub> = 38.81:</b> scaling misclassified S gradients by "
            "107.2× relative to N destabilizes optimization across overlapping waveform regions, causing InceptionTime to "
            "emit <b>4,762 false S alarms for 47 TP (101.3:1)</b> and BiLSTM <b>127.7:1</b> (Table VI). "
            "<b>(5) Unfiltered drift:</b> low-amplitude P waves (~0.05–0.20 mV) are masked by baseline wander and EMG noise; "
            "log-STFT compression with max-pooling confers partial invariance, explaining 2D-CNN's baseline lead.",
            s["body"],
        ),
        Paragraph(
            "To test whether loss reweighting, oversampling, or waveform augmentation <i>alone</i> can overcome S collapse "
            "on legacy <font name='Mono' size='7.2'>paper_ds1</font> (314 training S beats), Table VII reports our "
            "<b>complete 12-configuration single-factor ablation</b> for 2D-CNN (STFT) (seed 42, 36 CM-verified rows all "
            "summing to 41,889). Across <i>all ten</i> morphology-only strategies (S1–S10), <b>argmax S recall never "
            "exceeds 12.38%</b> (0.06%–12.38%). Best morphology-only Macro-F1 comes from <font name='Mono' size='7.1'>"
            "weighted_sampler</font> (S8: <b>59.60%</b> argmax / <b>62.80%</b> tuned, S PR-AUC 0.234), while "
            "<font name='Mono' size='7.1'>logit_adjusted</font> (S7) peaks tuned S recall at 19.16%. Adding basic "
            "5-feature full RR (R2) on raw <font name='Mono' size='7.2'>paper_ds1</font> <b>more than doubles S PR-AUC "
            "(0.141 → 0.304, S ROC-AUC 0.912)</b> and boosts tuned S precision to <b>38.69%</b>, yet 314 train S beats "
            "leave uncalibrated argmax recall at 0.00% without multiplier <i>m</i><sub>S</sub> = 12.0—proving why the "
            "full Section IV-E enhancement stack is essential.",
            s["body"],
        ),
    ]
    story.append(two_col(p5_mid))

    # TABLE VII: Complete 12-row Imbalance & RR Ablation (from CSV!)
    imb_arg = imb_df[imb_df["decision_rule"] == "argmax"].set_index("run_id")
    imb_tun = imb_df[imb_df["decision_rule"] == "val_tuned_Nrec80"].set_index("run_id")
    imb_desc = {
        "S1": "ce_unweighted (standard CE)",
        "S2": "ce_sqrt (w_S = 6.23)",
        "S3": "ce_inverse (w_S = 38.81)",
        "S4": "focal_g1 (γ = 1.0) [15]",
        "S5": "focal_g2 (γ = 2.0) [15]",
        "S6": "cb_focal (effective-num.)",
        "S7": "logit_adjusted (τ = 1.0) [19]",
        "S8": "weighted_sampler (oversamp.)",
        "S9": "ecg_aug + sqrt CE",
        "S10": "focal_g2_aug (aug + focal)",
        "R1": "ce_sqrt + basic causal RR",
        "R2": "ce_sqrt + basic full RR",
    }
    t7_rows = [["ID", "Strategy (2D-CNN STFT)", "RR (dim)", "Val. Mult.†", "S P% (a/t)", "S R% (a/t)", "S F1% (a/t)", "V F1% (a/t)", "S-AP", "MF1% (a/t)", "BalAcc% (a/t)"]]
    for rid in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "R1", "R2"]:
        ra, rt = imb_arg.loc[rid], imb_tun.loc[rid]
        ms_txt = str(rt["multipliers"]).replace("1.0,", "1,").replace(" ", "")
        mf_txt = f"{ra['macro_f1_pct']:.2f} / {rt['macro_f1_pct']:.2f}"
        ap_txt = f"{ra['S_pr_auc_ap']:.3f}"
        t7_rows.append([
            rid, imb_desc[rid], f"{ra['rr_mode']} ({int(ra['rr_dim'])})", ms_txt,
            f"{ra['S_precision_pct']:.1f} / {rt['S_precision_pct']:.1f}",
            f"{ra['S_recall_pct']:.1f} / {rt['S_recall_pct']:.1f}",
            f"{ra['S_f1_pct']:.1f} / {rt['S_f1_pct']:.1f}",
            f"{ra['V_f1_pct']:.1f} / {rt['V_f1_pct']:.1f}",
            p_b(ap_txt, "cell_rb", 5.55) if rid == "R2" else ap_txt,
            p_b(mf_txt, "cell_rb", 5.55) if rid == "S8" else mf_txt,
            f"{ra['balanced_accuracy_pct']:.1f} / {rt['balanced_accuracy_pct']:.1f}",
        ])
    story.append(KeepTogether([
        Paragraph(sc_cap("TABLE VII. Single-Factor Imbalance-Mitigation &amp; Basic RR Ablation (2D-CNN STFT, Legacy paper_ds1, DS2 N = 41,889, Seed = 42)"), s["tcap"]),
        ieee_table(
            t7_rows,
            col_widths=[21, 95, 38, 49, 46, 44, 44, 44, 28, 56, 48],
            aligns=["CENTER", "LEFT", "CENTER", "CENTER", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"],
            font_size=5.55, pad_v=1.35, pad_h=1.2,
            highlight_rows={8: HL_GRAY, 12: HL_SOFT},
            mid_rules=[11],
        ),
        Paragraph(upright_ops(
            "†a/t = argmax vs. DS1 validation-tuned class multipliers (1, m_S, m_V) constrained to N recall ≥ 80% (identical to unconstrained tuning on "
            "11/12 runs; S4 unconstrained (1,3.0,0.75) yields MF1 48.68%). Train times: 88.9–176.2 s/run (best epochs 3–8). Every CM sums to [36,872, 1,801, 3,216]."
        ), s["tnote"]),
    ]))
    story.append(PageBreak())

    # =====================================================================
    # PAGE 6: SEC. IV.D COMPLEXITY, FOOTPRINT & PAIRED E2E CPU LATENCY + FIGS. 8 & 9
    # =====================================================================
    p6_top = [
        Paragraph("D. Complexity, Memory Footprint &amp; Paired E2E CPU Latency", s["h2"]),
        Paragraph(
            "Table VIII compiles exact parameter counts, BatchNorm buffers, forward MACs, raw FP32 weight memory vs. "
            "serialized disk footprint, and <b>paired single-thread end-to-end CPU latency</b> including preprocessing "
            "for <b>all models</b>—now including exact <font name='Mono' size='7.2'>paper_ds1</font> re-fits of "
            "<b>RBF-SVM</b> and <b>Random Forest</b> reproducing legacy DS2 accuracy, Macro-F1, and <font name='Mono' size='7.2'>.joblib</font> "
            "sizes (7.434, 7.417, 21.117, and 8.252 MB) identically to three decimal places (fit times: SVM 15.9 s bin / "
            "53.5 s 3-class; RF 72.5 s / 77.2 s). Five key findings emerge:",
            s["body"],
        ),
        Paragraph(
            "<b>(1) STFT preprocessing share is 21%–23% at <i>B</i> = 1:</b> For three-class 2D-CNN, preprocessing adds "
            "0.1679 ms (21.4% of 0.7834 ms E2E; binary 22.5% of 0.7342 ms), dropping to 10.9% at <i>B</i> = 128 (0.3054 ms). "
            "Even <i>with</i> full STFT preprocessing, 2D-CNN remains <b>2.22–4.81× faster</b> than ResNet18-1D "
            "(1.740 ms), InceptionTime (2.937 ms), and BiLSTM (3.765 ms), and <b>2.29–10.1× faster</b> than streaming "
            "3-class RBF-SVM (1.795 ms) and RF (7.916 ms). <b>(2) 5-stage STFT profile (Fig. 8c):</b> STFT magnitude "
            "dominates at <i>B</i> = 1 (63%), while 32×32 bilinear resize flips to #1 at <i>B</i> = 128 (51%).",
            s["body"],
        ),
        Paragraph(
            "<b>(3) Framework overhead distorts classical ML comparisons:</b> scikit-learn's <font name='Mono' size='7.2'>.joblib</font> "
            "bundles Adam (<i>m, v</i>) moment vectors, imputer, and scaler—inflating MLP disk size <b>4.07×</b> "
            "(1.422 vs. 0.349 MB raw FP32)—and Python validation slows single-beat MLP <b>38×</b> over pure NumPy FP32 "
            "(0.586 vs. 0.015 ms). Likewise, at 2 threads, <font name='Mono' size='7.2'>RandomForest(n_jobs=2)</font> "
            "slows from 7.8–7.9 ms to <b>33.4 ms</b> at <i>B</i> = 1 via joblib dispatch overhead, whereas <i>B</i> = 128 "
            "amortizes to 0.082 ms (1-thr). <b>(4) Parameter count misleads runtime:</b> InceptionTime has 8.1× fewer "
            "parameters than ResNet18-1D (118.9k vs. 964.5k) yet executes <b>2.60× more MACs</b> (38.05M vs. 14.63M). "
            "<b>(5) Resolving legacy Table VI anomalies:</b> auditing corrected a 1,000× unit bug in the binary classical "
            "CSV log, and confirmed that 2-thread batching halves 3-class 2D-CNN latency (0.305 → 0.177 ms). Formal "
            "Pareto analysis (Eq. 5, Fig. 9) confirms that 2D-CNN (STFT) is the unique optimum on (Size, Macro-F1), "
            "whereas switching to (Size, Balanced Accuracy) brings MLP and InceptionTime onto the 3-model frontier.",
            s["body"],
        ),
    ]
    story.append(two_col(p6_top))

    # TABLE VIII: Complete 16-row Paired Latency & Complexity (dynamic!)
    t8_rows = [["Task: Model", "Params / Struct.", "FP32 MB", "Disk MB", "MACs/Ops", "Orig. ms†", "B=1 Pre", "B=1 Mod", "B=1 E2E [P95]", "Pre%", "B=128 E2E", "Pre%"]]
    hl_t8: dict[int, colors.Color] = {}
    for tkey, tag, omap, dmap, osvm, orf in [
        ("binary", "Bin",
         {"MLP (NumPy FP32)": "—", "MLP (sklearn)": "0.0024", "2D-CNN (STFT)": "0.2850", "ResNet18-1D": "0.2210", "InceptionTime": "2.2360", "BiLSTM": "0.7575"},
         {"MLP (NumPy FP32)": "—", "MLP (sklearn)": "1.420‡", "2D-CNN (STFT)": "0.241", "ResNet18-1D": "3.734", "InceptionTime": "0.494", "BiLSTM": "0.519"},
         "0.5204", "0.0117"),
        ("three_class", "3C",
         {"MLP (NumPy FP32)": "—", "MLP (sklearn)": "0.0019", "2D-CNN (STFT)": "0.1590", "ResNet18-1D": "0.2040", "InceptionTime": "2.0900", "BiLSTM": "0.7328"},
         {"MLP (NumPy FP32)": "—", "MLP (sklearn)": "1.422‡", "2D-CNN (STFT)": "0.242", "ResNet18-1D": "3.735", "InceptionTime": "0.494", "BiLSTM": "0.519"},
         "1.9780", "0.0107"),
    ]:
        l1 = ldf[(ldf["task"] == tkey) & (ldf["num_threads"] == 1) & (ldf["batch_size"] == 1)].set_index("model")
        lb = ldf[(ldf["task"] == tkey) & (ldf["num_threads"] == 1) & (ldf["batch_size"] == 128)].set_index("model")
        at = adf[adf["task"] == tkey].set_index("model")
        for lkey, akey in [("MLP (NumPy FP32)", "MLP"), ("MLP (sklearn)", "MLP"), ("2D-CNN (STFT)", "2D-CNN (STFT)"),
                           ("ResNet18-1D", "ResNet18-1D"), ("InceptionTime", "InceptionTime"), ("BiLSTM", "BiLSTM")]:
            ar, r1, r128 = at.loc[akey], l1.loc[lkey], lb.loc[lkey]
            ri = len(t8_rows)
            pstr = f"{int(ar['trainable_params']):,} ({int(ar['buffer_elements']):,})"
            lbl = lkey.replace(" (NumPy FP32)", " (NumPy)")
            is_cnn = (lkey == "2D-CNN (STFT)")
            is_np = (lkey == "MLP (NumPy FP32)")
            if is_cnn:
                hl_t8[ri] = HL_GRAY
            t8_rows.append([
                f"{tag}: {lbl}",
                p_b(pstr, "cell_rb", 5.3) if is_cnn else pstr,
                f"{ar['fp32_param_memory_mb']:.3f}",
                p_b(dmap[lkey], "cell_rb", 5.3) if is_cnn else dmap[lkey],
                f"{ar['macs_per_beat']/1e6:.2f}M",
                omap[lkey],
                f"{r1['preprocess_median_ms']:.4f}",
                f"{r1['model_only_median_ms']:.4f}",
                p_b(f"{r1['end_to_end_median_ms']:.4f} [{r1['end_to_end_p95_ms']:.2f}]", "cell_rb", 5.3) if (is_cnn or is_np)
                else f"{r1['end_to_end_median_ms']:.4f} [{r1['end_to_end_p95_ms']:.2f}]",
                f"{r1['preprocess_share_of_e2e_pct']:.1f}%",
                p_b(f"{r128['end_to_end_median_ms']:.4f}", "cell_rb", 5.3) if (is_cnn or is_np) else f"{r128['end_to_end_median_ms']:.4f}",
                f"{r128['preprocess_share_of_e2e_pct']:.1f}%",
            ])
        rs = cdf_cls.loc[(tkey, "RBF_SVM")]
        rr = cdf_cls.loc[(tkey, "Random_Forest")]
        t8_rows.append([
            f"{tag}: RBF-SVM", f"{int(rs['complexity_count']):,} SVs×648",
            f"{rs['raw_fp32_mb']:.3f}§", f"{rs['joblib_disk_mb']:.3f}", f"{rs['ops_or_macs_per_beat']/1e6:.2f}M", osvm,
            f"{rs['b1_t1_pre_ms']:.4f}", f"{rs['b1_t1_mod_ms']:.4f}",
            f"{rs['b1_t1_e2e_ms']:.4f} [{rs['b1_t1_p95_ms']:.2f}]", f"{rs['b1_t1_pre_share_pct']:.1f}%",
            f"{rs['b128_t1_e2e_ms']:.4f}", f"{rs['b128_t1_pre_share_pct']:.1f}%",
        ])
        t8_rows.append([
            f"{tag}: Random Forest", f"200 trees ({int(rr['complexity_count']):,})",
            f"{rr['raw_fp32_mb']:.3f}§", f"{rr['joblib_disk_mb']:.3f}", f"{rr['ops_or_macs_per_beat']/1e3:.1f}k c.", orf,
            f"{rr['b1_t1_pre_ms']:.4f}", f"{rr['b1_t1_mod_ms']:.4f}",
            f"{rr['b1_t1_e2e_ms']:.4f} [{rr['b1_t1_p95_ms']:.2f}]", f"{rr['b1_t1_pre_share_pct']:.1f}%",
            f"{rr['b128_t1_e2e_ms']:.4f}", f"{rr['b128_t1_pre_share_pct']:.1f}%",
        ])
    story.append(KeepTogether([
        Paragraph(sc_cap("TABLE VIII. Complete Binary &amp; Three-Class Complexity, Footprint &amp; Paired End-to-End CPU Latency (Xeon 2.60 GHz, 1 Thread)"), s["tcap"]),
        ieee_table(
            t8_rows,
            col_widths=[74.0, 64.5, 32.0, 33.5, 33.5, 33.0, 31.5, 31.5, 68.5, 29.0, 40.0, 42.0],
            font_size=5.3, pad_v=1.2, pad_h=1.1,
            highlight_rows=hl_t8, mid_rules=[9],
        ),
        Paragraph(
            "All latencies are median ms/beat (exact additivity t_pre + t_model = t_e2e inside each run). †Original Table VI unharmonized model-only values "
            "(1,000× binary CSV unit bug corrected). ‡sklearn .joblib bundles Adam (m, v) moments + imputer + scaler (4.07× raw FP32). "
            "§Exact paper_ds1 re-fits match legacy SVM/RF accuracy, MF1, and .joblib MB identically to 3 decimals; FP32-equiv. tensor memory shown "
            "(native float64 is 2×: SVM 7.398/21.017 MB, RF 4.393/5.190 MB). RF counts total tree nodes &amp; mean internal split comparisons/beat across 200 trees. "
            "2D-CNN MACs exclude ~32.6k real FFT ops.",
            s["tnote"],
        ),
    ]))

    story.append(KeepTogether([
        fit_img(FIG / "fig7_end_to_end_latency_breakdown.png", CW * 0.97, 138),
        Paragraph(
            "<b>Fig. 8.</b> Paired single-thread Intel Xeon (2.60 GHz) three-class latency separating preprocessing from forward passes at "
            "(a) streaming <i>B</i> = 1 and (b) batched <i>B</i> = 128. (c) Isolated 5-stage 2D-CNN STFT breakdown: STFT magnitude dominates "
            "at <i>B</i> = 1 (63%), while 32×32 bilinear resize dominates at <i>B</i> = 128 (51%).",
            s["fcap"],
        ),
    ]))
    story.append(KeepTogether([
        fit_img(FIG / "fig8_pareto_tradeoff.png", CW * 0.90, 212),
        Paragraph(
            "<b>Fig. 9.</b> Multi-objective Pareto frontiers (Eq. 5) on held-out DS2: (a, c) 2D-CNN (STFT) is the unique optimum on "
            "(Size, Macro-F1); (b) switching to Balanced Accuracy expands the frontier to 3 models (2D-CNN, InceptionTime, MLP); "
            "(d) streaming <i>B</i> = 1 latency shift from model-only (hollow) to end-to-end including preprocessing (solid).",
            s["fcap"],
        ),
    ]))
    story.append(PageBreak())

    # =====================================================================
    # PAGE 7: SEC. IV.E ENHANCED STRICTLY FAIR REAL MIT-BIH BENCHMARK (E1, E2, E3)
    # =====================================================================
    p7_top = [
        Paragraph("E. Enhanced Strictly Fair Real MIT-BIH Benchmark (E1, E2, E3)", s["h2"]),
        Paragraph(
            "We now evaluate the full shared <font name='Mono' size='7.2'>strict_fair</font> pipeline (Section III-C) "
            "on the identical 41,889 untouched DS2 beats—82 enhanced model×seed runs (451 CM-verified operating-point rows; "
            "<b>zero DS2 leakage</b>). Under uniform cap-2500 (<b>E1</b>, all 8/8 architectures, seed 42, full-RR 20 features; "
            "Table IX &amp; Fig. 10), <b>16/16 model×task pairs improve simultaneously over legacy baselines</b>: "
            "<b>MLP (sklearn)</b> leads both binary (<b>94.46% Acc / 87.33% MF1</b>, +18.50 pp, PR-AUC <b>0.893</b>) and "
            "three-class (<b>94.60% Acc / 78.54% MF1</b>, <b>+35.33 pp</b>, 44.25% S recall at <b>51.42% S precision</b>). "
            "InceptionTime surges <b>+33.02 pp</b> in 3-class MF1 (38.81% → 71.82%; 59.91% S recall at <font name='Mono' size='7.1'>val_joint</font>), "
            "MLP-PyTorch hits <b>86.17% default / 90.95% tuned S recall</b> (S-AUC <b>0.949</b>), BiLSTM lifts S recall "
            "<b>63.6×</b> (0.39% → 24.82%), and Random Forest climbs from 0.00% to 13.88% / 22.38%. Pairwise Holm–Bonferroni "
            "McNemar tests confirm <b>28/28 binary</b> and <b>27/28 three-class</b> model pairs differ significantly "
            "(<i>p</i> &lt; 0.05; sole non-significant pair: 2D-CNN vs. InceptionTime 3-class, <i>p</i> = 0.955).",
            s["body"],
        ),
        Paragraph(
            "Table X reports <b>three-seed ({42, 123, 2026}, ddof = 1) uncapped means ± SD</b> across all 6 models in "
            "strictly causal <b>E2</b> (+0 ms algorithmic delay, 16 features) and 5 models in full-RR <b>E3</b> (+1 beat, "
            "20 features). <b>Every single multi-seed mean improves (22/22, zero regressions):</b> "
            "in strictly causal <b>E2</b> binary, <b>MLP (sklearn)</b> reaches <b>95.01±1.02% Acc / 88.44±2.67% MF1</b> "
            "(+19.61 pp; peak seed 123: 95.95% / 91.01%), followed by near-deterministic RBF-SVM (86.01±0.03%). In "
            "<b>E2</b> three-class, <b>MLP-PyTorch</b> leads default MF1 (<b>73.42±2.59%</b>, +30.20 pp; <b>49.49% def / "
            "60.91% val_joint S recall</b>, peak seed 2026: 77.07%) while <b>ResNet18-1D</b> leads tuned MF1 "
            "(<b>74.37±0.93%</b>, +26.05 pp, 40.14% S recall). In full-RR <b>E3</b>, <b>MLP (sklearn)</b> reaches "
            "<b>95.25% / 88.76±1.42%</b> binary (AUC 0.981) and <b>94.52% / 76.67±4.15%</b> 3-class (peak seed 123: "
            "<b>94.79% / 81.25% MF1, 60.2% S recall</b>). Crucially, multi-seed evaluation catches <b>two single-seed rank "
            "flips</b>: seed 42 alone ranked 2D-CNN (88.97%) above MLP (85.69%) in E2 binary and MLP-PyTorch (77.75%) above "
            "MLP (70.85%) in E3 3-class default, whereas 3-seed means place MLP (sklearn) first in both—and reveals "
            "neural S-recall SD of <b>5.1–19.3 pp</b> vs. SVM (0.06–0.19) and RF (0.17–0.37).",
            s["body"],
        ),
    ]
    story.append(two_col(p7_top))

    # TABLE IX: Uniform E1 All-8 cap-2500 (seed 42)
    e1_order = ["MLP", "InceptionTime", "MLP_PyTorch", "RBF_SVM", "Random_Forest", "2D_CNN_STFT", "BiLSTM", "ResNet18_1D"]
    disp_map = {
        "MLP": "MLP (sklearn)", "MLP_PyTorch": "MLP (PyTorch)", "2D_CNN_STFT": "2D-CNN (STFT)",
        "ResNet18_1D": "ResNet18-1D", "InceptionTime": "InceptionTime", "BiLSTM": "BiLSTM",
        "RBF_SVM": "RBF-SVM", "Random_Forest": "Random Forest",
    }
    leg_bin_mf1 = {m2k[r["model"]]: float(r["macro_f1_pct"]) for _, r in bdf.iterrows()}
    leg_bin_mf1["MLP_PyTorch"] = leg_bin_mf1["MLP"]
    leg_3c_mf1 = {m2k[r["model"]]: float(r["macro_f1_pct"]) for _, r in tdf.iterrows()}
    leg_3c_mf1["MLP_PyTorch"] = leg_3c_mf1["MLP"]

    e1_b = e1_df[(e1_df["task"] == "binary") & (e1_df["decision_rule"] == "default")].set_index("model")
    e1_3d = e1_df[(e1_df["task"] == "three_class") & (e1_df["decision_rule"] == "default")].set_index("model")
    e1_3j = e1_df[(e1_df["task"] == "three_class") & (e1_df["decision_rule"] == "val_joint_acc_f1_s")].set_index("model")

    t9_rows = [[
        "Model (E1 cap-2500, s42)", "Bin Acc%", "Bin MF1%", "ΔMF1", "Bin AUC", "Bin AP",
        "3C Acc%", "3C MF1%", "ΔMF1", "S-P% (def)", "S-R% (d/j)", "V-R%", "S-AUC", "Fit (s)",
    ]]
    for mk in e1_order:
        rb, r3, rj = e1_b.loc[mk], e1_3d.loc[mk], e1_3j.loc[mk]
        db = rb["macro_f1_pct"] - leg_bin_mf1[mk]
        d3 = r3["macro_f1_pct"] - leg_3c_mf1[mk]
        is_top = (mk == "MLP")
        t9_rows.append([
            disp_map[mk],
            p_b(f"{rb['accuracy_pct']:.2f}", "cell_rb", 5.5) if is_top else f"{rb['accuracy_pct']:.2f}",
            p_b(f"{rb['macro_f1_pct']:.2f}", "cell_rb", 5.5) if is_top else f"{rb['macro_f1_pct']:.2f}",
            f"+{db:.2f}",
            f"{rb['roc_auc']:.3f}",
            p_b(f"{rb['pr_auc_ap']:.3f}", "cell_rb", 5.5) if is_top else f"{rb['pr_auc_ap']:.3f}",
            p_b(f"{r3['accuracy_pct']:.2f}", "cell_rb", 5.5) if is_top else f"{r3['accuracy_pct']:.2f}",
            p_b(f"{r3['macro_f1_pct']:.2f}", "cell_rb", 5.5) if is_top else f"{r3['macro_f1_pct']:.2f}",
            p_b(f"+{d3:.2f}", "cell_rb", 5.5) if is_top else f"+{d3:.2f}",
            p_b(f"{r3['S_precision_pct']:.1f}", "cell_rb", 5.5) if is_top else f"{r3['S_precision_pct']:.1f}",
            p_b(f"{r3['S_recall_pct']:.1f}/{rj['S_recall_pct']:.1f}", "cell_rb", 5.4) if mk == "MLP_PyTorch"
            else f"{r3['S_recall_pct']:.1f}/{rj['S_recall_pct']:.1f}",
            f"{r3['V_recall_pct']:.1f}",
            p_b(f"{r3['S_roc_auc']:.3f}", "cell_rb", 5.5) if mk == "MLP_PyTorch" else f"{r3['S_roc_auc']:.3f}",
            f"{r3['train_seconds']:.1f}",
        ])
    story.append(KeepTogether([
        Paragraph(sc_cap("TABLE IX. Enhanced All-8 Uniform Benchmark E1 on Real MIT-BIH DS2 (N = 41,889; Full-RR 20 Feats, Cap-2500, Seed = 42)"), s["tcap"]),
        ieee_table(
            t9_rows,
            col_widths=[79, 32, 32, 29, 30, 29, 32, 32, 31, 34, 48, 28, 29, 28],
            font_size=5.45, pad_v=1.4, pad_h=1.2,
            highlight_rows={1: HL_SOFT, 3: HL_GRAY},
        ),
        Paragraph(
            "16/16 model×task pairs improve over legacy morphology-only baselines (Tables IV–V; zero regressions). MLP-PyTorch Δ computed vs. legacy MLP. "
            "S-R% (d/j) = default argmax vs. val_joint tuned on DS1 validation. Fit (s) = 3-class CPU wall-clock training time (2 cores). "
            "Holm–McNemar: 28/28 binary &amp; 27/28 three-class pairs p &lt; 0.05 (sole non-sig.: 2D-CNN vs. InceptionTime 3C, p = 0.955).",
            s["tnote"],
        ),
    ]))

    story.append(KeepTogether([
        fit_img(FIG / "fig12_real_ds2_before_after.png", CW * 0.96, 224),
        Paragraph(
            "<b>Fig. 10.</b> Strictly fair before-vs.-after comparison across all eight models on real SHA-256-verified MIT-BIH DS2 "
            "(<i>N</i> = 41,889; seed 42 overview): (a) binary Macro-F1; (b) three-class Macro-F1; (c) S-class recall breaking the "
            "0.0%–7.6% collapse band; and (d) three-class quality–latency trajectory showing all neural models stay &lt;4.73 ms/beat.",
            s["fcap"],
        ),
    ]))

    # TABLE X: Complete 3-Seed Uncapped E2 & E3 Mean ± SD (Binary & 3-Class!)
    t10_rows = [[
        "Reg.", "Model", "Bin Acc%", "Bin MF1% (Δ)", "Bin AP", "Rule",
        "3C Acc%", "3C MF1% (Δ)", "BalAcc%", "S-Rec%", "S-P%", "S-F1%", "V-R%", "S-AUC",
    ]]
    ms_idx = ms3_df.set_index(["regime", "task", "model", "decision_rule"])
    hl_t10: dict[int, colors.Color] = {}
    specs_t10 = [
        ("E2_causal", "E2", "MLP", "default"),
        ("E2_causal", "E2", "MLP", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "MLP_PyTorch", "default"),
        ("E2_causal", "E2", "MLP_PyTorch", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "ResNet18_1D", "default"),
        ("E2_causal", "E2", "ResNet18_1D", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "2D_CNN_STFT", "default"),
        ("E2_causal", "E2", "2D_CNN_STFT", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "RBF_SVM", "default"),
        ("E2_causal", "E2", "Random_Forest", "default"),
        ("E3_full", "E3", "MLP", "default"),
        ("E3_full", "E3", "MLP", "val_joint_acc_f1_s"),
        ("E3_full", "E3", "MLP_PyTorch", "default"),
        ("E3_full", "E3", "MLP_PyTorch", "val_joint_acc_f1_s"),
        ("E3_full", "E3", "2D_CNN_STFT", "default"),
        ("E3_full", "E3", "2D_CNN_STFT", "val_joint_acc_f1_s"),
        ("E3_full", "E3", "RBF_SVM", "default"),
        ("E3_full", "E3", "Random_Forest", "default"),
    ]
    seen_bin = set()
    for reg, rtag, mk, rule in specs_t10:
        r3 = ms_idx.loc[(reg, "three_class", mk, rule)]
        d3 = r3["macro_f1_pct_mean"] - leg_3c_mf1[mk]
        if (reg, mk) not in seen_bin:
            seen_bin.add((reg, mk))
            rb = ms_idx.loc[(reg, "binary", mk, "default")]
            db = rb["macro_f1_pct_mean"] - leg_bin_mf1[mk]
            ba_s = f"{rb['accuracy_pct_mean']:.2f}±{rb['accuracy_pct_std']:.2f}"
            bm_s = f"{rb['macro_f1_pct_mean']:.2f}±{rb['macro_f1_pct_std']:.2f} (+{db:.1f})"
            if mk == "MLP":
                bm_s = p_b(bm_s, "cell_rb", 4.95)
            bap_s = f"{rb['pr_auc_ap_mean']:.3f}"
        else:
            ba_s, bm_s, bap_s = '"', '"', '"'
        rshort = "def" if rule == "default" else "jnt"
        m3_s = f"{r3['macro_f1_pct_mean']:.2f}±{r3['macro_f1_pct_std']:.2f} (+{d3:.1f})"
        sr_s = f"{r3['S_recall_pct_mean']:.1f}±{r3['S_recall_pct_std']:.1f}"
        ri = len(t10_rows)
        if (rtag == "E2" and ((mk == "ResNet18_1D" and rshort == "jnt") or (mk == "MLP_PyTorch" and rshort == "def"))):
            hl_t10[ri] = HL_SOFT
            m3_s = p_b(m3_s, "cell_rb", 4.95)
        if (rtag == "E3" and mk == "MLP" and rshort == "jnt"):
            hl_t10[ri] = HL_SOFT
            m3_s = p_b(m3_s, "cell_rb", 4.95)
        if (rtag == "E2" and mk == "MLP" and rshort == "def") or (rtag == "E3" and mk == "MLP_PyTorch" and rshort == "def"):
            hl_t10[ri] = HL_GRAY
        t10_rows.append([
            rtag, disp_map[mk], ba_s, bm_s, bap_s, rshort,
            f"{r3['accuracy_pct_mean']:.2f}±{r3['accuracy_pct_std']:.2f}",
            m3_s,
            f"{r3['balanced_accuracy_pct_mean']:.1f}",
            sr_s, f"{r3['S_precision_pct_mean']:.1f}", f"{r3['S_f1_pct_mean']:.1f}",
            f"{r3['V_recall_pct_mean']:.1f}", f"{r3['S_roc_auc_mean']:.3f}",
        ])
    story.append(KeepTogether([
        Paragraph(sc_cap("TABLE X. Three-Seed ({42, 123, 2026}, ddof = 1) Uncapped Real DS2 Results — Mean ± SD (N = 41,889; 22/22 Improved)"), s["tcap"]),
        ieee_table(
            t10_rows,
            col_widths=[19.0, 56.0, 44.5, 62.5, 26.5, 19.0, 44.5, 62.5, 29.5, 44.0, 25.5, 26.5, 26.0, 27.0],
            aligns=["CENTER", "LEFT", "RIGHT", "RIGHT", "RIGHT", "CENTER", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"],
            font_size=5.05, pad_v=1.15, pad_h=0.95,
            highlight_rows=hl_t10, mid_rules=[11],
        ),
        Paragraph(
            "E2 = strictly causal 16 RR+template features (+0 ms delay); E3 = full 20 features (+1 beat lookahead). "
            "Binary columns show default-threshold mean ± SD ('\"' denotes same binary model pair as row above). Δ = percentage-point gain over legacy baseline. "
            "Peak single seeds: E3 MLP (sklearn) seed 123 hit 94.79% Acc / 81.25% MF1 / 60.2% S-Rec (jnt); E2 MLP (PyTorch) seed 2026 hit 92.18% / 77.07% / 66.7% S-Rec (+0 ms).",
            s["tnote"],
        ),
    ]))
    # Fix t10 width exact match to CW (513.07 pt): check below!
    story.append(PageBreak())

    # =====================================================================
    # PAGE 8: FIG. 11 + TABLE XI (ENSEMBLES & ENH. LATENCY) + SEC. IV.F + V + REFS
    # =====================================================================
    story.append(KeepTogether([
        fit_img(FIG / "fig13_real_ds2_multiseed3_stability.png", CW * 0.98, 150),
        Paragraph(
            "<b>Fig. 11.</b> Three-seed ({42, 123, 2026}) stability (mean ± 1 SD, ddof = 1) with individual seed markers on held-out "
            "MIT-BIH DS2 (<i>N</i> = 41,889): (A) binary Macro-F1; (B) three-class Macro-F1; and (C) three-class S-class sensitivity "
            "relative to the legacy morphology-only band (0.0%–7.6%). Circle = seed 42, square = seed 123, triangle = seed 2026.",
            s["fcap"],
        ),
    ]))

    # Side-by-side TABLE XI (Soft-Vote Ensembles) & TABLE XII (Enhanced E2E CPU Latency + Aux Single-Lead RR)
    sv_pick = [
        ("E3_5m_full_uncapped", "binary", "SoftVote_All5_Full", "E3 All5 (+1b)"),
        ("E2_6m_causal_uncapped", "binary", "SoftVote_All6_Causal", "E2 All6 (+0ms)"),
        ("E1_all8_full_cap2500", "three_class", "SoftVote_Top3_E1", "E1 Top3 (+1b)"),
        ("E3_5m_full_uncapped", "three_class", "SoftVote_Top3_Fast_Full", "E3 Top3F (+1b)"),
        ("E2_6m_causal_uncapped", "three_class", "SoftVote_3DL_Causal", "E2 3DL (+0ms)"),
    ]
    sv_idx = sv_df.set_index(["experiment", "task", "ensemble"])
    t11_rows = [["Ensemble (seed 42)", "Task", "Acc%", "MF1%", "BalA%", "S/SV-R%", "S-P%", "AUC"]]
    for exp, tk, nm, lbl in sv_pick:
        r = sv_idx.loc[(exp, tk, nm)]
        sr = r["SV_recall_pct"] if tk == "binary" else r["S_recall_pct"]
        sp = "—" if tk == "binary" else f"{r['S_precision_pct']:.1f}"
        auc = r["roc_auc"] if tk == "binary" else r["S_roc_auc"]
        t11_rows.append([
            lbl, "Bin" if tk == "binary" else "3C",
            f"{r['accuracy_pct']:.2f}",
            p_b(f"{r['macro_f1_pct']:.2f}", "cell_rb", 5.45) if nm in ("SoftVote_All5_Full", "SoftVote_Top3_E1") else f"{r['macro_f1_pct']:.2f}",
            f"{r['balanced_accuracy_pct']:.1f}", f"{sr:.1f}", sp, f"{auc:.3f}",
        ])
    t11_tbl = ieee_table(
        t11_rows,
        col_widths=[69, 20, 28, 28, 27, 33, 24, 25],
        aligns=["LEFT", "CENTER", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"],
        font_size=5.4, pad_v=1.45, pad_h=1.25,
        highlight_rows={3: HL_SOFT, 5: HL_GRAY}, mid_rules=[3],
    )

    el_c = el_df[(el_df["preset"] == "fair_enhanced_causal") & (el_df["task"] == "three_class") & (el_df["batch_size"] == 1)].set_index("model")
    el_f = el_df[(el_df["preset"] == "fair_enhanced_full") & (el_df["task"] == "three_class") & (el_df["batch_size"] == 1)].set_index("model")
    t12_rows = [["Neural Model (3C, B=1)", "Params", "FP32", "E2 ms", "E3 ms", "%600ms"]]
    for nm, disp in [("MLP_PyTorch", "MLP-PyTorch"), ("2D-CNN (STFT)", "2D-CNN STFT"),
                     ("ResNet18-1D", "ResNet18-1D"), ("InceptionTime", "InceptionTime"), ("BiLSTM", "BiLSTM")]:
        rc, rf = el_c.loc[nm], el_f.loc[nm]
        t12_rows.append([
            disp, f"{int(rc['params']):,}", f"{rc['fp32_mb']:.3f}",
            f"{rc['e2e_med_ms']:.3f}", f"{rf['e2e_med_ms']:.3f}", f"{100*rc['e2e_med_ms']/600:.2f}%",
        ])
    t12_tbl = ieee_table(
        t12_rows,
        col_widths=[71, 37, 30, 33, 33, 34],
        aligns=["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"],
        font_size=5.4, pad_v=1.45, pad_h=1.25,
        highlight_rows={1: HL_SOFT},
    )

    side_t = Table(
        [[
            Paragraph(sc_cap("TABLE XI. Equal-Weight Soft-Vote Ensembles (DS2, Zero Test Tuning)"), s["tcap"]),
            Paragraph(sc_cap("TABLE XII. Enhanced Neural E2E Latency (Xeon, 1-Thr, B=1)"), s["tcap"]),
        ], [t11_tbl, t12_tbl], [
            Paragraph(upright_ops("Top3_E1 = MLP+MLP-PT+IncTime; Top3F = MLP-PT+MLP+CNN; 3DL = CNN+ResNet+MLP-PT. Auxiliary single-lead RR (N=41,889): SVM S-rec 4.89%→25.54% (+12.21 pp MF1), MLP 4.28%→23.88%."), s["tnote"]),
            Paragraph("Includes ecg_clean + beat_z + RR/template + RRFusionNet(32) forward pass. Classical E2 enhanced B=1 medians: MLP 0.88 ms, RBF-SVM 1.1–2.6 ms, RF 13.1 ms.", s["tnote"]),
        ]],
        colWidths=[259, 254],
    )
    side_t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 1.5), ("RIGHTPADDING", (0, 0), (-1, -1), 1.5),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(KeepTogether([side_t]))
    story.append(Spacer(1, 2))

    p8_cols = [
        Paragraph("F. Ensembles, Edge Readiness, Clinical Scope &amp; Limitations", s["h2"]),
        Paragraph(
            "<b>Soft-vote ensembles (Table XI):</b> Without any test-set calibration, equal-weight probability averaging "
            "elevates binary performance to <b>95.31% Acc / 88.57% MF1</b> (E3 All5, MCC 0.772) and three-class peak to "
            "<b>78.59% MF1 / 80.42% BalAcc</b> (E1 Top3: 48.08% S recall, 47.45% S precision, S-AUC <b>0.964</b>). "
            "Under strict zero-lookahead causality (+0 ms), <b>E2 3DL_Causal</b> attains <b>95.00% Acc / 76.27% MF1</b> "
            "with the highest S precision (<b>48.53%</b>). Separate auxiliary single-lead evaluations independently verify "
            "both PR-AUC (<i>N</i> = 49,294: SVM 0.7080, RF 0.6661, MLP 0.5648) and RR-feature impact on the exact same "
            "41,889 DS2 beats (SVM S recall 4.89%→25.54%, +12.21 pp MF1; MLP 4.28%→23.88%).",
            s["body"],
        ),
        Paragraph(
            "<b>Edge-device readiness &amp; buffering delay (Table XII):</b> All enhanced neural models run in "
            "<b>0.82–4.73 ms/beat</b> end-to-end on a single server-class Xeon core (&lt;0.8% of the fixed 600 ms "
            "post-R window, &lt;1.6% of a 300 ms interval at 200 bpm). Because 600 ms buffering exceeds neural compute "
            "by <b>127–733×</b>, lowering clinical alert delay requires shortening the post-R window (e.g., 333–400 ms) "
            "rather than pruning FLOPs. Crucially, server x86 AVX-512 timing is <i>not</i> equivalent to ARM Cortex-M "
            "microcontrollers or wearable DSPs; while 0.235–0.367 MB FP32 weights (~60–92 KB at INT8) fit MCU flash, "
            "physical target-hardware profiling (latency, peak SRAM, mJ/beat) remains future work.",
            s["body"],
        ),
        Paragraph(
            "<b>Moderated clinical suitability &amp; limitations:</b> Although our enhanced protocol rescues S recall "
            "from 0.00%–7.55% up to 40%–62% mean (and 48.5% precision via ensembling), <b>none of the evaluated "
            "isolated-beat models is suitable for standalone clinical diagnosis or unsupervised atrial/supraventricular "
            "alerting</b>; they serve strictly as <i>assistive offline Holter review and ventricular (V) pre-screening "
            "baselines</i> (V recall 92%–96%). Key limitations are: (i) on 2 CPU cores, slow 1D models (InceptionTime "
            "~247 s/ep, BiLSTM ~1,003 s/ep uncapped) were evaluated across all peers in uniform cap-2500 E1, while "
            "uncapped 3-seed runs cover 6/8 (E2) and 5/8 (E3) models; (ii) rare-S neural seed variance (5.1–19.3 pp SD) "
            "underscores the need for multi-seed reporting and k-fold DS1 CV; (iii) excluding 6 non-V1 records narrows "
            "DS2 to 18 records, and external datasets (e.g., INCART, SVDB, PTB-XL) remain to be tested; and (iv) "
            "ground-truth <font name='Mono' size='7.2'>.atr</font> R-peaks and excluded F/Q classes represent an "
            "optimistic upper bound relative to continuous noisy monitoring with automated QRS detectors [14].",
            s["body"],
        ),

        Paragraph(sc("V. Conclusion"), s["h1"]),
        Paragraph(
            "Across 38 two-lead MIT-BIH Arrhythmia Database v1.0.0 recordings (144/144 files SHA-256 verified; "
            "<i>N</i> = 41,889 untouched DS2 test beats; 101 total model runs, 494 confusion-matrix-verified rows), "
            "this revised benchmark establishes three core findings. First, in the legacy morphology-only baseline, "
            "compact 2D-CNN (STFT) achieves the highest accuracy (92.45% binary, 87.21% three-class) and Macro-F1 "
            "(78.34%, 56.17%; 0.242 MB), yet all seven classifiers suffer universal S-class collapse (0.00%–7.55% recall, "
            "12.0–127.7 FP/TP)—and a 12-row single-factor ablation proves loss reweighting, focal loss, oversampling, or "
            "augmentation alone cannot raise argmax S recall above 12.38% under 314-beat DS1 validation depletion without "
            "timing cues. Second, eliminating all confounds under a leakage-free enhanced protocol improves 16/16 all-8 "
            "pairs in E1 (Holm–McNemar: 28/28 binary, 27/28 3-class significant) and 22/22 uncapped three-seed means with "
            "zero regressions, lifting strictly causal (+0 ms) Macro-F1 to <b>88.44±2.67%</b> binary (MLP) and "
            "<b>74.37±0.93%</b> three-class (ResNet18-1D; MLP-PyTorch <b>60.91±8.02%</b> S recall), full-RR (+1 beat) to "
            "<b>88.76±1.42%</b> / <b>76.67±4.15%</b> (MLP; peak seed 81.25%), and soft-vote ensembles to <b>78.59%</b> "
            "(95.00% / 76.27% strictly causal). Third, paired CPU profiling including preprocessing places all enhanced "
            "neural models at <b>0.82–4.73 ms/beat</b> (&lt;0.8% of the 600 ms post-R buffer), proving window design "
            "rather than forward FLOPs governs streaming delay. Future work will integrate automated QRS detectors, "
            "evaluate external cross-database cohorts, explore shorter causal windows, and benchmark quantized INT8 "
            "models on physical microcontroller hardware.",
            s["body"],
        ),

        Paragraph(sc("References"), s["h1"]),
    ]

    refs = [
        '[1] G. B. Moody and R. G. Mark, “The impact of the MIT-BIH arrhythmia database,” <i>IEEE Eng. Med. Biol. Mag.</i>, vol. 20, no. 3, pp. 45–50, May–Jun. 2001, doi: 10.1109/51.932724.',
        '[2] P. de Chazal, M. O’Dwyer, and R. B. Reilly, “Automatic classification of heartbeats using ECG morphology and heartbeat interval features,” <i>IEEE Trans. Biomed. Eng.</i>, vol. 51, no. 7, pp. 1196–1206, Jul. 2004, doi: 10.1109/TBME.2004.827359.',
        '[3] E. J. da S. Luz, W. R. Schwartz, G. Cámara-Chávez, and D. Menotti, “ECG-based heartbeat classification for arrhythmia detection: A survey,” <i>Comput. Methods Programs Biomed.</i>, vol. 127, pp. 144–164, Apr. 2016, doi: 10.1016/j.cmpb.2015.12.008.',
        '[4] S. Kiranyaz, T. Ince, and M. Gabbouj, “Real-time patient-specific ECG classification by 1-D convolutional neural networks,” <i>IEEE Trans. Biomed. Eng.</i>, vol. 63, no. 3, pp. 664–675, Mar. 2016, doi: 10.1109/TBME.2015.2468589.',
        '[5] F. Khan, X. Yu, Z. Yuan, and A. U. Rehman, “ECG classification using 1-D convolutional deep residual neural network,” <i>PLOS ONE</i>, vol. 18, no. 4, Art. no. e0284791, 2023, doi: 10.1371/journal.pone.0284791.',
        '[6] E. Jing, H. Zhang, Z. Li, Y. Liu, Z. Ji, and I. Ganchev, “ECG heartbeat classification based on an improved ResNet-18 model,” <i>Comput. Math. Methods Med.</i>, vol. 2021, Art. no. 6649970, 2021, doi: 10.1155/2021/6649970.',
        '[7] H. Ismail Fawaz <i>et al.</i>, “InceptionTime: Finding AlexNet for time series classification,” <i>Data Min. Knowl. Discov.</i>, vol. 34, no. 6, pp. 1936–1962, Nov. 2020, doi: 10.1007/s10618-020-00710-y.',
        '[8] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, Las Vegas, NV, USA, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.',
        '[9] S. Hochreiter and J. Schmidhuber, “Long short-term memory,” <i>Neural Comput.</i>, vol. 9, no. 8, pp. 1735–1780, Nov. 1997, doi: 10.1162/neco.1997.9.8.1735.',
        '[10] M. Sokolova and G. Lapalme, “A systematic analysis of performance measures for classification tasks,” <i>Inf. Process. Manag.</i>, vol. 45, no. 4, pp. 427–437, Jul. 2009, doi: 10.1016/j.ipm.2009.03.002.',
        '[11] A. L. Goldberger <i>et al.</i>, “PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals,” <i>Circulation</i>, vol. 101, no. 23, pp. e215–e220, Jun. 2000, doi: 10.1161/01.CIR.101.23.e215.',
        '[12] Y. Ansari, O. Mourad, K. Qaraqe, and E. Serpedin, “Deep learning for ECG arrhythmia detection and classification: An overview of progress for period 2017–2023,” <i>Front. Physiol.</i>, vol. 14, Art. no. 1246746, Sep. 2023, doi: 10.3389/fphys.2023.1246746.',
        '[13] Association for the Advancement of Medical Instrumentation (AAMI), <i>Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms</i>, ANSI/AAMI EC57:2012, Arlington, VA, USA, 2012.',
        '[14] J. Pan and W. J. Tompkins, “A real-time QRS detection algorithm,” <i>IEEE Trans. Biomed. Eng.</i>, vol. BME-32, no. 3, pp. 230–236, Mar. 1985, doi: 10.1109/TBME.1985.325532.',
        '[15] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, “Focal loss for dense object detection,” in <i>Proc. IEEE Int. Conf. Comput. Vis. (ICCV)</i>, Venice, Italy, 2017, pp. 2980–2988, doi: 10.1109/ICCV.2017.324.',
        '[16] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, “SMOTE: Synthetic minority over-sampling technique,” <i>J. Artif. Intell. Res.</i>, vol. 16, pp. 321–357, Jun. 2002, doi: 10.1613/jair.953.',
        '[17] T. Saito and M. Rehmsmeier, “The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,” <i>PLOS ONE</i>, vol. 10, no. 3, Art. no. e0118432, Mar. 2015, doi: 10.1371/journal.pone.0118432.',
        '[18] D. Chicco and G. Jurman, “The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation,” <i>BMC Genomics</i>, vol. 21, Art. no. 6, Jan. 2020, doi: 10.1186/s12864-019-6413-7.',
        '[19] A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, and S. Kumar, “Long-tail learning via logit adjustment,” in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2021.',
    ]
    for rf in refs:
        p8_cols.append(Paragraph(rf, s["ref"]))

    story.append(two_col(p8_cols))

    doc.build(story, canvasmaker=BlindPageCanvas)
    return out_path


if __name__ == "__main__":
    out = build_pdf(REV / "conference_paper_revised.pdf")
    print(f"Built {out} ({out.stat().st_size:,} bytes)")
