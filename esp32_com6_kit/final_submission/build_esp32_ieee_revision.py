#!/usr/bin/env python3
"""
Build the ESP32-S3 IEEE CONFERENCE REVISION of the original submitted manuscript
02J41Q8G (1).pdf (new folder; original files untouched):
  - Retitled per Step 5(c):
      "Balancing Classification Performance and Computational Efficiency in
       ECG Arrhythmia Classification"
  - Preserves original paper structure, voice, prose, 7-model benchmark, and
    12 original references [1]-[12] without rewriting the paper.
  - Applies Step 5(c)-(n) surgical fixes + adds "On-Device Validation
    (ESP32-S3)" with [PENDING: COM6 capture] until raw COM6 logs are uploaded
    (Hard Rule 1: no fabricated on-device numbers).
  - Outputs strict classic monochrome IEEE Conference Proceedings A4 format
    (NO running headers/page numbers, pure black #000000 on white, blank
    double-blind author block, stripped metadata) in THREE synchronized formats:
      1) esp32_com6_kit/final_submission/conference_paper_esp32_revised.pdf
      2) esp32_com6_kit/final_submission/conference_paper_esp32_revised.docx
      3) esp32_com6_kit/final_submission/conference_paper_esp32_revised.tex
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
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.flowables import Flowable

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
REV = ROOT / "revision"
RES = REV / "results"
FIG = REV / "figures"
OUT_DIR = Path(__file__).resolve().parent

# Register STIXGeneral (Times-Roman-metric scientific serif)
_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("STIX", str(_TTF_DIR / "STIXGeneral.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Bold", str(_TTF_DIR / "STIXGeneralBol.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Italic", str(_TTF_DIR / "STIXGeneralItalic.ttf")))
pdfmetrics.registerFont(TTFont("STIX-BoldItalic", str(_TTF_DIR / "STIXGeneralBolIta.ttf")))
registerFontFamily("STIX", normal="STIX", bold="STIX-Bold", italic="STIX-Italic", boldItalic="STIX-BoldItalic")

# Official IEEE Conference Proceedings A4 geometry (210 x 297 mm)
PW, PH = A4
ML = 14.3 * mm
MR = 14.3 * mm
MT = 16.5 * mm
MB = 17.5 * mm
CW = PW - ML - MR            # 181.4 mm full text width
GUTTER = 5.0 * mm            # official IEEEtran gutter
COL_W = (CW - GUTTER) / 2.0  # 88.2 mm single column width

BLACK = colors.black
RULE_LIGHT = colors.HexColor("#666666")

# RETITLED PER STEP 5(c)
PAPER_TITLE = (
    "Balancing Classification Performance and Computational Efficiency "
    "in ECG Arrhythmia Classification"
)

_UPRIGHT_GLYPHS = re.compile(r"([→←≥≤Δ−±×·≈†‡§τγσ√])")


def safe_p(txt: str, style: ParagraphStyle) -> Paragraph:
    """Wrap glyphs absent from STIX Italic/BoldItalic in upright STIX and size sub/sup snugly."""
    fs = getattr(style, "fontSize", 9.4)
    sub_fs = f"{max(4.5, fs * 0.68):.2f}"
    sub_rise = f"{max(1.1, fs * 0.21):.2f}"
    sup_rise = f"{max(1.9, fs * 0.34):.2f}"
    txt = txt.replace("<sub>", f'<sub rise="{sub_rise}" size="{sub_fs}">')
    txt = txt.replace("<sup>", f'<sup rise="{sup_rise}" size="{sub_fs}">')
    fn = getattr(style, "fontName", "")
    if "BoldItalic" in fn:
        clean = _UPRIGHT_GLYPHS.sub(r'<font name="STIX-Bold">\1</font>', txt)
        return Paragraph(clean, style)
    if "Italic" in fn:
        clean = _UPRIGHT_GLYPHS.sub(r'<font name="STIX">\1</font>', txt)
        return Paragraph(clean, style)

    def _fix_bi(m):
        return "<b><i>" + _UPRIGHT_GLYPHS.sub(r'<font name="STIX-Bold">\1</font>', m.group(1)) + "</i></b>"

    def _fix_i(m):
        return "<i>" + _UPRIGHT_GLYPHS.sub(r'<font name="STIX">\1</font>', m.group(1)) + "</i>"

    clean = re.sub(r"<b><i>(.*?)</i></b>", _fix_bi, txt, flags=re.DOTALL)
    clean = re.sub(r"<i><b>(.*?)</b></i>", _fix_bi, clean, flags=re.DOTALL)
    clean = re.sub(r"<i>(.*?)</i>", _fix_i, clean, flags=re.DOTALL)
    return Paragraph(clean, style)


def small_caps_markup(text: str, full_pt: float = 9.8, sc_pt: float = 7.6) -> str:
    """Convert Title Case text to genuine IEEE Small Caps ReportLab markup."""
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "&":
            semi = text.find(";", i)
            if semi != -1:
                out.append(text[i:semi + 1])
                i = semi + 1
                continue
        if ch.islower():
            j = i
            while j < len(text) and text[j].islower():
                j += 1
            out.append(f'<font size="{sc_pt:.2f}">{text[i:j].upper()}</font>')
            i = j
        else:
            out.append(ch)
            i += 1
    return "".join(out)


class IEEEBlankCanvas(canvas.Canvas):
    """Official IEEE Conference Proceedings canvas: NO headers, NO page numbers, stripped metadata."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setAuthor("")
        self.setCreator("")
        self.setProducer("")
        self.setTitle(PAPER_TITLE)
        self.setSubject("IEEE Conference Proceedings Double-Blind Manuscript")


class VStack(Flowable):
    def __init__(self, items: list[Flowable], width: float):
        super().__init__()
        self.items = items
        self.width = width
        self._heights = []
        tot = 0.0
        for it in items:
            _, h = it.wrap(width, 10000)
            sb = it.getSpaceBefore() if hasattr(it, "getSpaceBefore") else 0.0
            sa = it.getSpaceAfter() if hasattr(it, "getSpaceAfter") else 0.0
            self._heights.append((sb, h, sa))
            tot += sb + h + sa
        self.height = tot

    def wrap(self, availWidth, availHeight):
        return self.width, self.height

    def draw(self):
        y = self.height
        for it, (sb, h, sa) in zip(self.items, self._heights):
            y -= sb + h
            it.drawOn(self.canv, 0, y)
            y -= sa


def make_styles():
    return {
        "title": ParagraphStyle(
            "title", fontName="STIX", fontSize=23.5, leading=26.8,
            alignment=TA_CENTER, textColor=BLACK, spaceAfter=0,
        ),
        "abs": ParagraphStyle(
            "abs", fontName="STIX-Bold", fontSize=8.75, leading=10.0,
            alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=3.5 * mm, spaceAfter=3.6,
        ),
        "kw": ParagraphStyle(
            "kw", fontName="STIX-BoldItalic", fontSize=8.7, leading=9.9,
            alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=3.5 * mm, spaceAfter=4.8,
        ),
        "h1": ParagraphStyle(
            "h1", fontName="STIX", fontSize=9.6, leading=11.0,
            alignment=TA_CENTER, textColor=BLACK, spaceBefore=7.2, spaceAfter=2.6, keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "h2", fontName="STIX-Italic", fontSize=9.5, leading=10.8,
            alignment=TA_LEFT, textColor=BLACK, spaceBefore=4.8, spaceAfter=1.6, keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "body", fontName="STIX", fontSize=9.55, leading=10.78,
            alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=3.5 * mm, spaceAfter=0.88,
        ),
        "body_noindent": ParagraphStyle(
            "body_noindent", fontName="STIX", fontSize=9.55, leading=10.78,
            alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=0, spaceAfter=0.88,
        ),
        "eq": ParagraphStyle("eq", fontName="STIX", fontSize=9.75, leading=11.4, alignment=TA_CENTER, textColor=BLACK),
        "eq_num": ParagraphStyle("eq_num", fontName="STIX", fontSize=9.75, leading=11.4, alignment=TA_RIGHT, textColor=BLACK),
        "fcap": ParagraphStyle(
            "fcap", fontName="STIX", fontSize=7.95, leading=9.15,
            alignment=TA_JUSTIFY, textColor=BLACK, spaceBefore=2.2, spaceAfter=0.0,
        ),
        "tnum": ParagraphStyle(
            "tnum", fontName="STIX", fontSize=7.95, leading=9.0,
            alignment=TA_CENTER, textColor=BLACK, spaceBefore=0.0, spaceAfter=0.3, keepWithNext=True,
        ),
        "tcap": ParagraphStyle(
            "tcap", fontName="STIX", fontSize=7.9, leading=8.95,
            alignment=TA_CENTER, textColor=BLACK, spaceBefore=0.0, spaceAfter=1.9, keepWithNext=True,
        ),
        "tnote": ParagraphStyle(
            "tnote", fontName="STIX-Italic", fontSize=6.65, leading=7.7,
            alignment=TA_JUSTIFY, textColor=BLACK, spaceBefore=1.6, spaceAfter=0.0,
        ),
        "th": ParagraphStyle("th", fontName="STIX-Bold", fontSize=6.7, leading=7.75, alignment=TA_CENTER, textColor=BLACK),
        "thl": ParagraphStyle("thl", fontName="STIX-Bold", fontSize=6.7, leading=7.75, alignment=TA_LEFT, textColor=BLACK),
        "td": ParagraphStyle("td", fontName="STIX", fontSize=6.55, leading=7.55, alignment=TA_CENTER, textColor=BLACK),
        "tdl": ParagraphStyle("tdl", fontName="STIX", fontSize=6.55, leading=7.55, alignment=TA_LEFT, textColor=BLACK),
        "tdr": ParagraphStyle("tdr", fontName="STIX", fontSize=6.55, leading=7.55, alignment=TA_RIGHT, textColor=BLACK),
        "ref": ParagraphStyle(
            "ref", fontName="STIX", fontSize=7.85, leading=8.95,
            alignment=TA_JUSTIFY, textColor=BLACK, leftIndent=5.1 * mm, firstLineIndent=-5.1 * mm, spaceAfter=1.35,
        ),
    }


def ieee_table(headers, rows, col_widths, st, aligns=None, font_sz=6.5, mid_rules=None, pad_v=1.45):
    hdr_cells = []
    for i, h in enumerate(headers):
        al = aligns[i] if aligns else "C"
        base = st["thl"] if al == "L" else st["th"]
        hs = ParagraphStyle("_th", parent=base, fontSize=font_sz, leading=font_sz + 1.05)
        hdr_cells.append(safe_p(h, hs))
    data = [hdr_cells]
    for r in rows:
        rc = []
        for i, v in enumerate(r):
            al = aligns[i] if aligns else "C"
            base = st["tdl"] if al == "L" else (st["tdr"] if al == "R" else st["td"])
            ds = ParagraphStyle("_td", parent=base, fontSize=font_sz - 0.1, leading=font_sz + 0.95)
            rc.append(safe_p(str(v), ds))
        data.append(rc)

    t = Table(data, colWidths=col_widths, repeatRows=1)
    ts = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.90, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.50, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.90, BLACK),
        ("LINEBELOW", (0, 1), (-1, -2), 0.22, RULE_LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, 0), 2.1),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2.1),
        ("TOPPADDING", (0, 1), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 1), (-1, -1), pad_v),
        ("LEFTPADDING", (0, 0), (-1, -1), 1.9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 1.9),
    ]
    if mid_rules:
        for rr in mid_rules:
            ts.append(("LINEABOVE", (0, rr + 1), (-1, rr + 1), 0.50, BLACK))
    t.setStyle(TableStyle(ts))
    return t


def load_tables() -> dict:
    bf = pd.read_csv(RES / "binary_full_metrics_41889.csv").set_index("model")
    tf = pd.read_csv(RES / "three_class_full_metrics_41889.csv").set_index("model")
    ac = pd.read_csv(RES / "architecture_complexity.csv")
    cp = pd.read_csv(RES / "classical_paper_ds1_complexity_latency.csv")
    cl = pd.read_csv(RES / "controlled_cpu_latency.csv")
    pn = pd.read_csv(RES / "paper_ds1_binary_prauc_neural.csv").iloc[0]
    leg = pd.read_csv(RES / "real_legacy_multiseed3_ds2.csv")
    ia = pd.read_csv(RES / "real_paper_ds1_imbalance_ablation_2dcnn.csv")

    # TABLE I — Original dataset & experimental configuration (with added filtering, R-peak & non-V1 exclusions)
    t1_hdr = ["Parameter", "Configuration"]
    t1_rows = [
        ["Database", "MIT-BIH Arrhythmia Database [1], [11]"],
        ["ECG leads", "MLII and V1 (38 eligible records)"],
        ["Sampling frequency", "360 Hz (unfiltered raw voltage, mV)"],
        ["R-peak positions", "Ground-truth PhysioNet .atr annotations"],
        ["Beat window", "0.9 s (324 samples/lead: 108 pre, 216 post)"],
        ["Post-R buffer delay", "600 ms (216 / 360 s) + compute time"],
        ["Excluded (paced)", "102, 104, 107, 217 (4 records)"],
        ["Excluded (no V1)", "DS1: 114, 124; DS2: 100, 103, 117, 123 (6 recs)"],
        ["Training subset", "16 DS1 records (excl. validation)"],
        ["Validation records", "201, 203, 209, 223 (4 DS1 records)"],
        ["Test subset", "18 DS2 records (41,889 beats, 9.03 h)"],
        ["Tasks", "Binary (N vs. S+V); 3-Class (N vs. S vs. V)"],
    ]

    # TABLE II — Original beat counts per class (verified 100% exact)
    t2_hdr = ["Subset (Records)", "N", "S", "V", "Total"]
    t2_rows = [
        ["Training (16 DS1)", "33,661", "314", "2,582", "36,557"],
        ["Validation (4 DS1)", "8,826", "586", "1,116", "10,528"],
        ["Test / DS2 (18)", "36,872", "1,801", "3,216", "41,889"],
        ["<b>Total (38)</b>", "<b>79,359</b>", "<b>2,701</b>", "<b>6,914</b>", "<b>88,974</b>"],
    ]

    # TABLE III — Original models table expanded with exact layer dimensions, params/SVs/nodes, & training hyperparameters
    t3_hdr = ["Model", "Input Shape", "Exact Architecture / Layer Dimensions", "Complexity (Bin / 3C)", "Optimizer, Loss &amp; Key Hyperparameters"]
    t3_rows = [
        ["RBF-SVM", "648-D flat", "Radial-basis kernel + median imputer + z-scaler", "1,494 / 4,238 SVs", "C = 1.0, γ = scale; unwtd vs. balanced sel. on val"],
        ["Random Forest", "648-D flat", "200 CART trees + median imputer + z-scaler", "95,964 / 97,174 nodes", "max_feat = √648, min. leaf = 2, Gini impurity"],
        ["MLP", "648-D flat", "648 → 128 → 64 → out (ReLU) + imputer/scaler", "91,393 / 91,523 params", "Adam, lr = 10<sup>−3</sup>, L2 = 10<sup>−4</sup>, bs = 256, 60 iter"],
        ["2D-CNN (STFT)", "2 × 32 × 32", "4 conv blocks (16, 32, 64, 64; 3×3, BN, ReLU, Pool) + Drop(0.4) + FC", "60,674 / 60,739 params", "STFT (FFT 64, hop 16, Hann); AdamW, sqrt CE, ≤30 ep, pat. 6"],
        ["InceptionTime", "2 × 324 raw", "2 residual blocks × 3 modules (16 filt., bneck 16, k=39/19/9) + GAP + Drop(0.2)", "118,786 / 118,851 params", "AdamW, inv CE, noise σ = 0.01, ≤15 ep, pat. 4"],
        ["ResNet18-1D", "2 × 324 raw", "Stem k=7/s=2 (32 ch) + 4 stages × 2 BasicBlocks (32,64,128,256; k=3) + GAP", "964,226 / 964,483 params", "AdamW, inv CE, noise σ = 0.01, ≤20 ep, pat. 5"],
        ["BiLSTM", "324 × 2 raw", "2 bidir. LSTM layers (64 hidden/dir. = 128-D) + Drop(0.3) + FC", "134,402 / 134,531 params", "AdamW, sqrt CE, noise σ = 0.01, ≤15 ep, pat. 4"],
    ]

    # TABLE IV — Original 7-model Binary performance EXPANDED with Balanced Acc, per-class P/R/F1, ROC-AUC, PR-AUC
    cp_b = cp[cp.task == "binary"].set_index("model")
    auc_map = {
        "RBF-SVM": (f"{cp_b.loc['RBF_SVM','binary_roc_auc']:.3f}", f"{cp_b.loc['RBF_SVM','binary_pr_auc']:.3f}"),
        "Random Forest": (f"{cp_b.loc['Random_Forest','binary_roc_auc']:.3f}", f"{cp_b.loc['Random_Forest','binary_pr_auc']:.3f}"),
        "MLP": (f"{cp_b.loc['MLP','binary_roc_auc']:.3f}*", f"{cp_b.loc['MLP','binary_pr_auc']:.3f}*"),
        "2D-CNN (STFT)": (f"{pn['roc_auc']:.3f}*", f"{pn['pr_auc']:.3f}*"),
        "InceptionTime": ("—", "—"),
        "ResNet18-1D": ("—", "—"),
        "BiLSTM": ("—", "—"),
    }
    t4_hdr = ["Model", "Acc (%)", "BalAcc (%)", "Macro-F1 (%)", "N Prec (%)", "N Rec (%)", "N F1 (%)", "S+V Prec (%)", "S+V Rec (%)", "S+V F1 (%)", "ROC / PR-AUC"]
    order7 = ["RBF-SVM", "Random Forest", "MLP", "2D-CNN (STFT)", "InceptionTime", "ResNet18-1D", "BiLSTM"]
    t4_rows = []
    for m in order7:
        r = bf.loc[m]
        roc, pr = auc_map[m]
        is_cnn = (m == "2D-CNN (STFT)")
        is_mlp = (m == "MLP")
        is_inc = (m == "InceptionTime")
        t4_rows.append([
            "RF" if m == "Random Forest" else m,
            f"<b>{r.accuracy_pct:.2f}</b>" if is_cnn else f"{r.accuracy_pct:.2f}",
            f"<b>{r.balanced_accuracy_pct:.2f}</b>" if is_mlp else f"{r.balanced_accuracy_pct:.2f}",
            f"<b>{r.macro_f1_pct:.2f}</b>" if is_cnn else f"{r.macro_f1_pct:.2f}",
            f"{r.N_precision_pct:.2f}",
            f"<b>{r.N_recall_pct:.2f}</b>" if is_cnn else f"{r.N_recall_pct:.2f}",
            f"{r.N_f1_pct:.2f}",
            f"<b>{r.SV_precision_pct:.2f}</b>" if is_cnn else f"{r.SV_precision_pct:.2f}",
            f"<b>{r.SV_recall_pct:.2f}</b>" if is_inc else f"{r.SV_recall_pct:.2f}",
            f"<b>{r.SV_f1_pct:.2f}</b>" if is_cnn else f"{r.SV_f1_pct:.2f}",
            f"{roc} / {pr}",
        ])

    # TABLE V — Original 7-model Three-Class performance EXPANDED with Balanced Acc & COMPLETE per-class P/R/F1
    t5_hdr = ["Model", "Acc (%)", "BalAcc (%)", "Macro-F1 (%)", "N P / R / F1 (%)", "S P / R / F1 (%)", "V P / R / F1 (%)", "True S → N / S / V"]
    t5_rows = []
    for m in order7:
        r = tf.loc[m]
        is_cnn = (m == "2D-CNN (STFT)")
        is_res = (m == "ResNet18-1D")
        t5_rows.append([
            "RF" if m == "Random Forest" else m,
            f"<b>{r.accuracy_pct:.2f}</b>" if is_cnn else f"{r.accuracy_pct:.2f}",
            f"<b>{r.balanced_accuracy_pct:.2f}</b>" if is_res else f"{r.balanced_accuracy_pct:.2f}",
            f"<b>{r.macro_f1_pct:.2f}</b>" if is_cnn else f"{r.macro_f1_pct:.2f}",
            f"{r.N_precision_pct:.1f} / {r.N_recall_pct:.2f} / {r.N_f1_pct:.1f}",
            f"{r.S_precision_pct:.1f} / {'<b>' if is_cnn else ''}{r.S_recall_pct:.2f}{'</b>' if is_cnn else ''} / {r.S_f1_pct:.2f}",
            f"{r.V_precision_pct:.1f} / {'<b>' if is_res else ''}{r.V_recall_pct:.2f}{'</b>' if is_res else ''} / {r.V_f1_pct:.1f}",
            f"{int(r.cm_S_N):,} / {int(r.cm_S_S)} / {int(r.cm_S_V)}",
        ])

    # TABLE VI — NEW: Multi-seed (3 seeds: 42, 123, 2026) float32 repeatability check (Comment 3)
    def _ms(s, d=2):
        return f"{s.mean():.{d}f} ± {s.std():.{d}f}"
    t6_hdr = ["Model (Task)", "Acc (%)", "BalAcc (%)", "Macro-F1 (%)", "S or S+V Rec (%)", "S or S+V F1 (%)", "V Rec (%)", "ROC / PR-AUC", "Fit + DS2<br/>Pred. mean (s)"]
    t6_rows = []
    for task, tag in [("binary", "Bin"), ("three_class", "3C")]:
        for mk, lb in [("RBF_SVM", "RBF-SVM"), ("Random_Forest", "RF"), ("MLP", "MLP"), ("2D_CNN_STFT", "2D-CNN (STFT)")]:
            g = leg[(leg.task == task) & (leg.model == mk)]
            if task == "binary":
                t6_rows.append([
                    f"{lb} ({tag})", _ms(g.accuracy_pct), _ms(g.balanced_accuracy_pct), _ms(g.macro_f1_pct),
                    _ms(g.SV_rec), _ms(g.SV_f1), "—",
                    f"{g.roc_auc.mean():.3f} / {g.pr_auc.mean():.3f}", f"{g.train_seconds.mean():.1f}",
                ])
            else:
                t6_rows.append([
                    f"{lb} ({tag})", _ms(g.accuracy_pct), _ms(g.balanced_accuracy_pct), _ms(g.macro_f1_pct),
                    _ms(g.S_rec), _ms(g.S_f1), _ms(g.V_rec), "—", f"{g.train_seconds.mean():.1f}",
                ])

    # TABLE VII — NEW: Imbalance-handling & validation threshold-tuning experiments on 2D-CNN (STFT) (Reviewer bullet 1)
    ia_m = ia[ia.rr_mode == "none"]
    strat_order = [
        ("ce_unweighted", "Unweighted cross-entropy"),
        ("ce_sqrt", "Sqrt inverse-freq. CE (orig. loss)"),
        ("ce_inverse", "Inverse-frequency CE"),
        ("focal_g1", "Focal loss (γ = 1.0) [14]"),
        ("focal_g2", "Focal loss (γ = 2.0) [14]"),
        ("cb_focal", "Class-balanced focal loss [15]"),
        ("logit_adjusted", "Logit-adjusted CE [16]"),
        ("weighted_sampler", "Balanced mini-batch oversampling"),
        ("ecg_aug", "ECG waveform augmentation"),
        ("focal_g2_aug", "Focal (γ = 2.0) + ECG augmentation"),
    ]
    t7_hdr = ["Strategy (2D-CNN, Seed 42)", "Acc (%) [arg]", "MF1 (%) [arg]", "S P / R / F1 [argmax]", "MF1 (%) [tuned]", "S P / R / F1 [val.-tuned]", "Train (s)"]
    t7_rows = []
    for k, lb in strat_order:
        ra = ia_m[(ia_m.strategy == k) & (ia_m.decision_rule == "argmax")].iloc[0]
        rt = ia_m[(ia_m.strategy == k) & (ia_m.decision_rule == "val_tuned_unconstrained")].iloc[0]
        t7_rows.append([
            lb,
            f"{ra.accuracy_pct:.2f}",
            f"<b>{ra.macro_f1_pct:.2f}</b>" if k == "weighted_sampler" else f"{ra.macro_f1_pct:.2f}",
            f"{ra.S_precision_pct:.1f} / {ra.S_recall_pct:.2f} / {ra.S_f1_pct:.2f}",
            f"<b>{rt.macro_f1_pct:.2f}</b>" if k == "weighted_sampler" else f"{rt.macro_f1_pct:.2f}",
            f"{rt.S_precision_pct:.1f} / {rt.S_recall_pct:.2f} / {rt.S_f1_pct:.2f}",
            f"{ra.train_seconds:.1f}",
        ])

    # TABLE VIII — Complete size, MACs, fit + DS2 prediction time and CPU latency (all 7 models)
    c3_1 = cl[(cl.task == "three_class") & (cl.num_threads == 1) & (cl.batch_size == 1)].set_index("model")
    c3_128 = cl[(cl.task == "three_class") & (cl.num_threads == 1) & (cl.batch_size == 128)].set_index("model")
    cb_1 = cl[(cl.task == "binary") & (cl.num_threads == 1) & (cl.batch_size == 1)].set_index("model")
    cb_128 = cl[(cl.task == "binary") & (cl.num_threads == 1) & (cl.batch_size == 128)].set_index("model")
    p3 = cp[cp.task == "three_class"].set_index("model")
    pb = cp[cp.task == "binary"].set_index("model")
    ac3 = ac[ac.task == "three_class"].set_index("model")

    def _fops(v):
        return f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.1f}k"

    t8_hdr = [
        "Model", "MACs / Ops<br/>(3C)", "FP32 / Disk<br/>Bin (MB)", "FP32 / Disk<br/>3C (MB)",
        "Fit + DS2 Pred. mean<br/>Bin / 3C*", "Eq. (3) Mod.<br/>Bin / 3C", "B=1 Pre<br/>(ms)", "B=1 Mod<br/>(ms)",
        "B=1 E2E<br/>(ms, P95)", "Pre<br/>Share", "B=128 E2E<br/>Bin / 3C"
    ]
    t8_rows = [
        [
            "RBF-SVM", _fops(p3.loc["RBF_SVM", "ops_or_macs_per_beat"]),
            f"{pb.loc['RBF_SVM','raw_fp32_mb']:.2f} / 7.434", f"{p3.loc['RBF_SVM','raw_fp32_mb']:.2f} / 21.117",
            f"81.1 / 258.4", "0.520 / 1.978",
            f"{p3.loc['RBF_SVM','b1_t1_pre_ms']:.3f}", f"{p3.loc['RBF_SVM','b1_t1_mod_ms']:.3f}",
            f"{p3.loc['RBF_SVM','b1_t1_e2e_ms']:.3f} ({p3.loc['RBF_SVM','b1_t1_p95_ms']:.2f})",
            f"{p3.loc['RBF_SVM','b1_t1_pre_share_pct']:.1f}%",
            f"{pb.loc['RBF_SVM','b128_t1_e2e_ms']:.3f} / {p3.loc['RBF_SVM','b128_t1_e2e_ms']:.3f}",
        ],
        [
            "RF", _fops(p3.loc["Random_Forest", "ops_or_macs_per_beat"]),
            f"{pb.loc['Random_Forest','raw_fp32_mb']:.2f} / 7.417", f"{p3.loc['Random_Forest','raw_fp32_mb']:.2f} / 8.252",
            f"90.0 / 93.5", "0.012 / 0.011",
            f"{p3.loc['Random_Forest','b1_t1_pre_ms']:.3f}", f"{p3.loc['Random_Forest','b1_t1_mod_ms']:.3f}",
            f"{p3.loc['Random_Forest','b1_t1_e2e_ms']:.3f} ({p3.loc['Random_Forest','b1_t1_p95_ms']:.2f})",
            f"{p3.loc['Random_Forest','b1_t1_pre_share_pct']:.1f}%",
            f"{pb.loc['Random_Forest','b128_t1_e2e_ms']:.3f} / {p3.loc['Random_Forest','b128_t1_e2e_ms']:.3f}",
        ],
        [
            "<b>MLP (sklearn)</b>", _fops(ac3.loc["MLP", "macs_per_beat"]),
            f"0.35 / 1.421", f"0.35 / 1.424",
            f"18.4 / 20.2", "0.0024 / 0.0019",
            f"{c3_1.loc['MLP (sklearn)','preprocess_median_ms']:.3f}", f"{c3_1.loc['MLP (sklearn)','model_only_median_ms']:.3f}",
            f"<b>{c3_1.loc['MLP (sklearn)','end_to_end_median_ms']:.3f}</b> ({c3_1.loc['MLP (sklearn)','end_to_end_p95_ms']:.2f})",
            f"{c3_1.loc['MLP (sklearn)','preprocess_share_of_e2e_pct']:.1f}%",
            f"{cb_128.loc['MLP (sklearn)','end_to_end_median_ms']:.3f} / {c3_128.loc['MLP (sklearn)','end_to_end_median_ms']:.3f}",
        ],
        [
            "<b>2D-CNN (STFT)</b>", _fops(ac3.loc["2D-CNN (STFT)", "macs_per_beat"]),
            f"<b>0.23 / 0.241</b>", f"<b>0.23 / 0.242</b>",
            f"123.6 / 187.5", "0.285 / 0.159",
            f"{c3_1.loc['2D-CNN (STFT)','preprocess_median_ms']:.3f}", f"{c3_1.loc['2D-CNN (STFT)','model_only_median_ms']:.3f}",
            f"{c3_1.loc['2D-CNN (STFT)','end_to_end_median_ms']:.3f} ({c3_1.loc['2D-CNN (STFT)','end_to_end_p95_ms']:.2f})",
            f"{c3_1.loc['2D-CNN (STFT)','preprocess_share_of_e2e_pct']:.1f}%",
            f"{cb_128.loc['2D-CNN (STFT)','end_to_end_median_ms']:.3f} / {c3_128.loc['2D-CNN (STFT)','end_to_end_median_ms']:.3f}",
        ],
        [
            "InceptionTime", _fops(ac3.loc["InceptionTime", "macs_per_beat"]),
            f"0.46 / 0.494", f"0.46 / 0.494",
            "N/L† / N/L†", "2.236 / 2.090",
            f"{c3_1.loc['InceptionTime','preprocess_median_ms']:.3f}", f"{c3_1.loc['InceptionTime','model_only_median_ms']:.3f}",
            f"{c3_1.loc['InceptionTime','end_to_end_median_ms']:.3f} ({c3_1.loc['InceptionTime','end_to_end_p95_ms']:.2f})",
            f"{c3_1.loc['InceptionTime','preprocess_share_of_e2e_pct']:.1f}%",
            f"{cb_128.loc['InceptionTime','end_to_end_median_ms']:.3f} / {c3_128.loc['InceptionTime','end_to_end_median_ms']:.3f}",
        ],
        [
            "ResNet18-1D", _fops(ac3.loc["ResNet18-1D", "macs_per_beat"]),
            f"3.70 / 3.734", f"3.70 / 3.735",
            "N/L† / N/L†", "0.221 / 0.204",
            f"{c3_1.loc['ResNet18-1D','preprocess_median_ms']:.3f}", f"{c3_1.loc['ResNet18-1D','model_only_median_ms']:.3f}",
            f"{c3_1.loc['ResNet18-1D','end_to_end_median_ms']:.3f} ({c3_1.loc['ResNet18-1D','end_to_end_p95_ms']:.2f})",
            f"{c3_1.loc['ResNet18-1D','preprocess_share_of_e2e_pct']:.1f}%",
            f"{cb_128.loc['ResNet18-1D','end_to_end_median_ms']:.3f} / {c3_128.loc['ResNet18-1D','end_to_end_median_ms']:.3f}",
        ],
        [
            "BiLSTM", _fops(ac3.loc["BiLSTM", "macs_per_beat"]),
            f"0.51 / 0.519", f"0.51 / 0.519",
            "N/L† / N/L†", "0.758 / 0.733",
            f"{c3_1.loc['BiLSTM','preprocess_median_ms']:.3f}", f"{c3_1.loc['BiLSTM','model_only_median_ms']:.3f}",
            f"{c3_1.loc['BiLSTM','end_to_end_median_ms']:.3f} ({c3_1.loc['BiLSTM','end_to_end_p95_ms']:.2f})",
            f"{c3_1.loc['BiLSTM','preprocess_share_of_e2e_pct']:.1f}%",
            f"{cb_128.loc['BiLSTM','end_to_end_median_ms']:.3f} / {c3_128.loc['BiLSTM','end_to_end_median_ms']:.3f}",
        ],
    ]

    # TABLE IX — ESP32-S3 on-device validation (best 2D-CNN first, then MLP)
    t9_hdr = ["Model / Mode", "Pre (ms)", "Inf (ms)", "E2E (ms)", "RAM / Flash", "FP32–INT8<br/>Agreement", "PC<br/>Agreement", "Subset Acc.<br/>/ Recalls"]
    pend = "[PENDING:<br/>COM6 capture]"
    t9_rows = [
        ["<b>2D-CNN (STFT) FP32</b>", pend, pend, pend, pend, pend, pend, pend],
        ["<b>2D-CNN (STFT) INT8</b>", pend, pend, pend, pend, pend, pend, pend],
        ["MLP FP32", pend, pend, pend, pend, pend, pend, pend],
        ["MLP INT8", pend, pend, pend, pend, pend, pend, pend],
    ]

    return dict(
        t1=(t1_hdr, t1_rows), t2=(t2_hdr, t2_rows), t3=(t3_hdr, t3_rows),
        t4=(t4_hdr, t4_rows), t5=(t5_hdr, t5_rows), t6=(t6_hdr, t6_rows),
        t7=(t7_hdr, t7_rows), t8=(t8_hdr, t8_rows), t9=(t9_hdr, t9_rows),
    )


# Original 12 references [1]-[12] preserved verbatim (duplicate [N] [N] removed, [11] DOI space fixed)
# + missing [13] ANSI/AAMI EC57 (already cited on p.2 of original!) + [14]-[16] for imbalance losses requested by reviewer.
REFS = [
    "[1] G. B. Moody and R. G. Mark, “The impact of the MIT-BIH arrhythmia database,” <i>IEEE Eng. Med. Biol. Mag.</i>, vol. 20, no. 3, pp. 45–50, May–Jun. 2001, doi: 10.1109/51.932724.",
    "[2] P. de Chazal, M. O’Dwyer, and R. B. Reilly, “Automatic classification of heartbeats using ECG morphology and heartbeat interval features,” <i>IEEE Trans. Biomed. Eng.</i>, vol. 51, no. 7, pp. 1196–1206, Jul. 2004, doi: 10.1109/TBME.2004.827359.",
    "[3] E. J. da S. Luz, W. R. Schwartz, G. Cámara-Chávez, and D. Menotti, “ECG-based heartbeat classification for arrhythmia detection: A survey,” <i>Comput. Methods Programs Biomed.</i>, vol. 127, pp. 144–164, Apr. 2016, doi: 10.1016/j.cmpb.2015.12.008.",
    "[4] S. Kiranyaz, T. Ince, and M. Gabbouj, “Real-time patient-specific ECG classification by 1-D convolutional neural networks,” <i>IEEE Trans. Biomed. Eng.</i>, vol. 63, no. 3, pp. 664–675, Mar. 2016, doi: 10.1109/TBME.2015.2468589.",
    "[5] F. Khan, X. Yu, Z. Yuan, and A. U. Rehman, “ECG classification using 1-D convolutional deep residual neural network,” <i>PLOS ONE</i>, vol. 18, no. 4, Art. no. e0284791, Apr. 2023, doi: 10.1371/journal.pone.0284791.",
    "[6] E. Jing, H. Zhang, Z. Li, Y. Liu, Z. Ji, and I. Ganchev, “ECG heartbeat classification based on an improved ResNet-18 model,” <i>Comput. Math. Methods Med.</i>, vol. 2021, Art. no. 6649970, 2021, doi: 10.1155/2021/6649970.",
    "[7] H. Ismail Fawaz <i>et al.</i>, “InceptionTime: Finding AlexNet for time series classification,” <i>Data Min. Knowl. Discov.</i>, vol. 34, no. 6, pp. 1936–1962, Nov. 2020, doi: 10.1007/s10618-020-00710-y.",
    "[8] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, Las Vegas, NV, USA, Jun. 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.",
    "[9] S. Hochreiter and J. Schmidhuber, “Long short-term memory,” <i>Neural Comput.</i>, vol. 9, no. 8, pp. 1735–1780, Nov. 1997, doi: 10.1162/neco.1997.9.8.1735.",
    "[10] M. Sokolova and G. Lapalme, “A systematic analysis of performance measures for classification tasks,” <i>Inf. Process. Manag.</i>, vol. 45, no. 4, pp. 427–437, Jul. 2009, doi: 10.1016/j.ipm.2009.03.002.",
    "[11] A. L. Goldberger <i>et al.</i>, “PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals,” <i>Circulation</i>, vol. 101, no. 23, pp. e215–e220, Jun. 2000, doi: 10.1161/01.CIR.101.23.e215.",
    "[12] Y. Ansari, O. Mourad, K. Qaraqe, and E. Serpedin, “Deep learning for ECG arrhythmia detection and classification: An overview of progress for period 2017–2023,” <i>Front. Physiol.</i>, vol. 14, Art. no. 1246746, Sep. 2023, doi: 10.3389/fphys.2023.1246746.",
    "[13] Association for the Advancement of Medical Instrumentation, <i>Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms</i>, ANSI/AAMI EC57:2012, Arlington, VA, USA, 2012.",
    "[14] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, “Focal loss for dense object detection,” in <i>Proc. IEEE Int. Conf. Comput. Vis. (ICCV)</i>, Venice, Italy, Oct. 2017, pp. 2980–2988, doi: 10.1109/ICCV.2017.324.",
    "[15] Y. Cui, M. Jia, T.-Y. Lin, Y. Song, and S. Belongie, “Class-balanced loss based on effective number of samples,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, Long Beach, CA, USA, Jun. 2019, pp. 9268–9277, doi: 10.1109/CVPR.2019.00949.",
    "[16] A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, and S. Kumar, “Long-tail learning via logit adjustment,” in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2021.",
]


def get_prose() -> dict:
    """Original submitted prose preserved faithfully, with targeted surgical edits for reviewer comments."""
    return {
        "abstract": (
            "<i>Abstract</i>—Electrocardiogram (ECG) arrhythmia classification is important for continuous cardiac monitoring, "
            "particularly in wearable and resource-constrained environments. This study compares seven machine learning (ML) "
            "and deep learning (DL) models under a controlled, record-wise inter-patient split of the Massachusetts Institute "
            "of Technology–Beth Israel Hospital (MIT-BIH) Arrhythmia Database (38 recordings; 41,889 held-out DS2 test beats) "
            "for binary classification of normal and abnormal heartbeats and three-class classification of normal (N), "
            "supraventricular ectopic (S), and ventricular ectopic (V) beats using ground-truth PhysioNet R-peak annotations. "
            "Two-lead segments from Modified Lead II (MLII) and V1 contain 324 samples per lead (0.9 s at 360 Hz), imposing "
            "a 600 ms post-R buffering delay. In the primary seed-42 benchmark, a two-dimensional convolutional neural network "
            "(2D-CNN) on short-time Fourier transform (STFT) spectrograms attains 78.34% binary and 56.17% three-class macro-F1 "
            "(60,674/60,739 parameters; 0.233 MB raw FP32 / 0.241–0.242 MB saved), while the multilayer perceptron (MLP) "
            "attains the highest binary balanced accuracy (80.39%). Paired single-thread x86 CPU timing including preprocessing "
            "gives median streaming latencies of 0.78 ms/beat for 2D-CNN (21.4% STFT overhead) and 0.59 ms/beat for MLP. "
            "Three-class S sensitivity remains critically low across all seven models (0.00%–7.55%), and imbalance-loss and "
            "threshold-tuning experiments yield only modest gains. An ESP32-S3 deployment and INT8 evaluation protocol is "
            "specified; raw COM6 validation is pending, so no on-device performance claim is made. Isolated morphology-only "
            "models are not suitable for standalone clinical deployment."
        ),
        "keywords": (
            "Keywords—ECG arrhythmia classification, MIT-BIH Arrhythmia Database, binary classification, three-class "
            "classification, computational efficiency, end-to-end latency, class imbalance, inter-patient evaluation."
        ),

        # Section I — Original verbatim + minimal scoping clarifications (Comments 1, 2, 4)
        "s1_p1": (
            "Electrocardiogram (ECG) analysis plays an important role in cardiac monitoring by providing information about the "
            "electrical activity of the heart and supporting the detection of abnormal heart rhythms. Automated heartbeat "
            "classification can assist in analyzing long-duration ECG recordings and identifying potentially abnormal cardiac "
            "activity. The MIT-BIH Arrhythmia Database is widely used to develop and evaluate automated ECG classification "
            "methods [1]. Traditional approaches have employed ECG morphology and heartbeat interval features to distinguish "
            "different heartbeat categories [2]. Subsequent research has explored machine learning (ML) and deep learning (DL) "
            "techniques to improve automated arrhythmia classification [3]."
        ),
        "s1_p2": (
            "Deep learning architectures offer different approaches to extracting informative patterns from ECG signals. "
            "One-dimensional convolutional neural networks (1D-CNNs) can learn temporal features directly from ECG waveforms [4]. "
            "Residual networks have also been investigated for ECG classification [5], [6], while InceptionTime provides a "
            "convolutional architecture designed for time-series classification [7]. ResNet architectures build on the residual "
            "learning framework [8], and long short-term memory (LSTM) networks are designed to model sequential dependencies [9]. "
            "These approaches motivate the comparison of conventional ML methods with different DL architectures for ECG "
            "heartbeat classification."
        ),
        "s1_p3": (
            "Despite these developments, reliable ECG heartbeat classification remains challenging because of class imbalance "
            "and computational constraints. Normal (N) beats can substantially outnumber supraventricular ectopic (S) and "
            "ventricular ectopic (V) beats, potentially allowing a model to achieve high overall accuracy while performing poorly "
            "on minority classes. Therefore, accuracy alone does not adequately represent clinical classification performance, "
            "making complementary metrics such as balanced accuracy, macro-F1 score, precision–recall area under the curve "
            "(PR-AUC), sensitivity, specificity, and per-class precision, recall, and F1-score essential for evaluation [10]. "
            "Furthermore, models considered for resource-constrained cardiac monitoring must balance predictive performance with "
            "limited memory and compute budgets, making parameter count, clearly defined model size, training time, and complete "
            "end-to-end central processing unit (CPU) latency (including preprocessing) necessary evaluation criteria."
        ),
        "s1_p4": (
            "The objective of this study is to compare seven ML and DL models for <i>isolated</i> binary and three-class ECG "
            "heartbeat classification using the MIT-BIH Arrhythmia Database under ground-truth R-peak annotations (rather than a "
            "standalone, end-to-end arrhythmia detection system). The evaluated models are radial basis function support vector "
            "machine (RBF-SVM), Random Forest (RF), multilayer perceptron (MLP), a two-dimensional convolutional neural network "
            "(2D-CNN), InceptionTime, ResNet18-1D, and bidirectional long short-term memory (BiLSTM). The experiments use Modified "
            "Lead II (MLII) and precordial lead V1, with 324 samples per lead representing a 0.9-s heartbeat window at a sampling "
            "frequency of 360 Hz. Binary classification distinguishes N beats from abnormal beats comprising S and V, while "
            "three-class classification distinguishes N, S, and V beats separately. A consistent record-wise inter-patient data "
            "partition is used, and imbalance handling is restricted to the training data. Alongside the primary seven-model "
            "benchmark, we report per-class precision/recall/F1, balanced accuracy, binary PR-AUC, per-record generalization, "
            "multi-seed repeatability checks, imbalance-handling and threshold-tuning ablations, and end-to-end x86 CPU "
            "latency measurements including preprocessing. The best-performing 2D-CNN is selected for first deployment on an "
            "ESP32-S3 microcontroller, followed by the MLP, using identical exported preprocessing and weights; on-device "
            "results remain explicitly pending until raw COM6 serial captures are available."
        ),

        # Section II — Original verbatim (fixed missing period!) + targeted positioning paragraph (Comment 5)
        "s2a_p1": (
            "De Chazal <i>et al.</i> [2] proposed an ECG heartbeat classification approach using morphological features and "
            "heartbeat interval information. Their work demonstrated the usefulness of combining waveform morphology with temporal "
            "features to distinguish heartbeat categories. However, feature-based methods depend on the quality of the extracted "
            "features and their ability to represent different heartbeat classes."
        ),
        "s2a_p2": (
            "da Silva Luz <i>et al.</i> [3] presented a survey of ECG-based heartbeat classification methods for arrhythmia "
            "detection. Their review covered different approaches to automated classification and highlighted the development of "
            "machine learning techniques for ECG analysis. This work provides an overview of the methodological progress in ECG "
            "classification and the challenges involved in developing reliable automated systems."
        ),
        "s2a_p3": (
            "Kiranyaz <i>et al.</i> [4] investigated one-dimensional convolutional neural networks (1D-CNNs) for real-time "
            "patient-specific ECG classification. Their approach learned features directly from ECG signals, reducing dependence "
            "on manually engineered features. Khan <i>et al.</i> [5] developed a one-dimensional convolutional deep residual neural "
            "network for ECG classification and investigated synthetic minority oversampling to address class imbalance. Jing "
            "<i>et al.</i> [6] proposed an improved ResNet-18 model for ECG heartbeat classification. These studies demonstrate the "
            "potential of convolutional and residual architectures for learning discriminative ECG features, although their results "
            "must be interpreted according to their respective datasets and evaluation protocols."
        ),
        "s2a_p4": (
            "Fawaz <i>et al.</i> [7] introduced InceptionTime, a deep learning architecture designed for time-series classification "
            "that uses multiple convolutional filters to capture patterns at different temporal scales. He <i>et al.</i> [8] "
            "introduced the residual learning framework, which supports the training of deeper neural networks through shortcut "
            "connections. Hochreiter and Schmidhuber [9] proposed long short-term memory (LSTM), a recurrent neural network "
            "architecture designed to learn long-range dependencies in sequential data. These methods provide the foundations for "
            "evaluating InceptionTime, residual networks, and bidirectional LSTM (BiLSTM) models for ECG heartbeat classification."
        ),
        "s2a_p5": (
            "Sokolova and Lapalme [10] systematically analyzed performance measures for classification tasks and discussed the "
            "importance of selecting suitable metrics for evaluating classifiers. Their work supports the use of complementary "
            "measures rather than relying exclusively on accuracy. This is particularly relevant to ECG classification, where "
            "normal beats substantially outnumber supraventricular and ventricular ectopic beats, potentially concealing poor "
            "minority-class detection. To address severe imbalance during training, focal loss [14], class-balanced loss [15], "
            "and logit-adjusted cross-entropy [16] have also been proposed as alternatives to inverse-frequency weighting."
        ),
        "s2b_p1": (
            "Previous studies have explored different architectures and feature representations for ECG classification, but "
            "comparisons across studies are difficult because of differences in preprocessing, heartbeat definitions, lead "
            "selections, class distributions, data partitions, and evaluation metrics [3], [12]. Moreover, high classification "
            "accuracy does not necessarily indicate effective minority-class detection or low computational cost."
        ),
        "s2b_p2": (
            "Beyond existing inter-patient MIT-BIH studies—which typically report a single architecture family, incorporate "
            "pre- and post-beat RR intervals [2], or report model-only inference timing—this controlled comparison contributes "
            "three specific elements under one fixed 38-record, two-lead (41,889-beat DS2) protocol: (i) a unified head-to-head "
            "benchmark across <i>both</i> classical ML (RBF-SVM, RF, MLP) and four distinct DL paradigms (2D-CNN on STFT, "
            "InceptionTime, ResNet18-1D, BiLSTM) on identical raw waveform segments without RR features, isolating what single-beat "
            "morphology alone can achieve; (ii) quantitative failure diagnostics of S-class collapse (per-class P/R/F1, error "
            "routing, multi-seed sensitivity, imbalance/threshold ablations, and per-record skew); and (iii) fair end-to-end "
            "single-thread x86 CPU latency decomposition separating preprocessing (including STFT) from model inference "
            "alongside parameter counts, MACs, raw FP32 weights, serialized disk size, and post-R buffering delay. An "
            "ESP32-S3 validation protocol is additionally specified without claiming unmeasured edge performance."
        ),

        # Section III — Original prose preserved + surgical Comments 2, 3, 4 additions
        "s3_intro": (
            "This study presents a comparative framework for isolated binary and three-class ECG heartbeat classification using "
            "seven machine learning and deep learning models. The MIT-BIH Arrhythmia Database was used to extract two-lead ECG "
            "signals, segment individual heartbeats around ground-truth annotations, and map annotations into normal (N), "
            "supraventricular ectopic (S), and ventricular ectopic (V) classes. To prevent patient data leakage, the dataset was "
            "partitioned by record into training, validation, and held-out test sets. The models were evaluated using "
            "imbalance-aware classification metrics and end-to-end computational efficiency measures [1], [3], [10]."
        ),
        "s3a_p1": (
            "The MIT-BIH Arrhythmia Database [1], [11], containing 48 half-hour two-lead recordings sampled at 360 Hz, was used "
            "to compare classical ML and DL models for ECG arrhythmia classification. Records 102, 104, 107, and 217 were excluded "
            "because they contain paced rhythms. To maintain a uniform two-lead configuration (MLII and V1), six additional "
            "recordings lacking lead V1 were excluded: records 114 and 124 from DS1 (3,488 N/S/V beats: 3,355 N, 43 S, 90 V) and "
            "records 100, 103, 117, and 123 from DS2 (7,405 N/S/V beats: 7,365 N, 36 S, 4 V), leaving 38 eligible recordings. "
            "<i>Signal filtering:</i> No external bandpass, baseline-wander, or notch filter was applied prior to segmentation; "
            "raw calibrated PhysioNet voltage signals (mV) were extracted directly so all seven models operated on identical "
            "unfiltered inputs, followed solely by training-set normalization described in Section III-B."
        ),
        "s3a_p2": (
            "Each annotated beat was represented by a 0.9 s window (108 samples [300 ms] before and 216 samples [600 ms] from "
            "the annotation onward: [<i>n</i><sub><i>i</i></sub> − 108, <i>n</i><sub><i>i</i></sub> + 216)), giving a 2 × 324 input. "
            "Segments extending beyond recording boundaries were discarded, and no resampling of the test or validation classes "
            "was performed. Annotation symbols were mapped to normal (N: N, L, R, e, j), supraventricular ectopic (S: A, a, J, S), "
            "and ventricular ectopic (V: V, E) classes following ANSI/AAMI EC57 [13]; fusion (F) and paced or unclassifiable (Q) "
            "beats were excluded. Two tasks were defined: three-class classification (N, S, V) and binary classification (N versus "
            "S + V). Table I summarizes the configuration and Table II lists the exact class counts."
        ),
        "s3a_p3": (
            "Data were partitioned by record following the inter-patient DS1/DS2 scheme of de Chazal <i>et al.</i> [2]. Within "
            "DS1, records 201, 203, 209, and 223 formed the validation set (4 records) and the remaining 16 DS1 records formed the "
            "training set; the 18 eligible DS2 records were held out for testing (total duration 9.03 h). Record identifiers were "
            "verified to be disjoint across subsets (noting the standard de Chazal split caveat that DS1 record 201 and DS2 record "
            "202 originate from the same subject). Note an important consequence of this fixed record split: 586 of the 900 DS1 "
            "S-class beats (65.11%) fall into the four validation records, leaving only 314 S-class beats (0.86%; N:S ratio = "
            "107.2:1) in training versus 1,801 in DS2 (a 5.74× test-to-train ratio). The validation set was used solely for model "
            "selection, and the test set was never used for fitting or tuning. Class weights were derived strictly from training "
            "labels and applied during training only."
        ),
        "s3a_p4": (
            "<i>Isolated Classification Scope and Buffering Delay:</i> The evaluated pipeline performs <i>isolated heartbeat "
            "classification relying on ground-truth PhysioNet R-peak annotations</i> rather than a standalone, end-to-end "
            "arrhythmia detection system; a full clinical pipeline would additionally require an automated QRS detector whose "
            "missed or shifted peaks can further degrade sensitivity. Furthermore, because constructing each beat window requires "
            "216 samples <i>after</i> the R-peak at 360 Hz, any real-time streaming implementation incurs a mandatory minimum "
            "post-R-peak <b>buffering delay of 600 ms</b> (216 / 360 s) before inference can begin. Consequently, total beat "
            "decision latency from R-peak occurrence is <i>t</i><sub>stream</sub> = 600 ms + <i>t</i><sub>pre</sub> + "
            "<i>t</i><sub>mod</sub>, showing that algorithmic windowing—not millisecond-scale model inference—dominates "
            "real-time reporting latency."
        ),
        "s3a_figtext": (
            "Tables I and II summarize the dataset distribution and experimental setup. After excluding four paced and six non-V1 "
            "records, record-wise splitting produced 36,557 training, 10,528 validation, and 41,889 test beats (88,974 total "
            "beats; all row and column sums verified exact). Fig. 1 illustrates the end-to-end workflow including the timed "
            "inference boundary, Fig. 2 shows representative two-lead waveforms and STFT spectrograms for N, S, and V beats, "
            "and Fig. 3 depicts the 324-sample beat window around an annotated position <i>n</i><sub><i>i</i></sub>."
        ),

        "s3b_p1": (
            "Seven models were evaluated (Table III). The classical models—RBF-SVM, RF, and MLP—received each segment flattened "
            "into a 648-dimensional vector (no RR-interval features), with median imputation and standardization fitted strictly "
            "on the training set. For each classical model and task, unweighted and class-weighted versions were trained, and the "
            "one with the higher validation macro-F1 was evaluated on DS2."
        ),
        "s3b_p2": (
            "The DL models were a 2D-CNN on short-time Fourier transform (STFT) spectrograms of the two leads, plus "
            "InceptionTime [7], a one-dimensional ResNet18-1D [6], [8], and a BiLSTM [9] on the raw 2 × 324 waveform (with "
            "per-lead z-score normalization fitted on training data). For the 2D-CNN, each normalized lead was converted to a "
            "magnitude spectrogram using a Hann window, a Fast Fourier Transform (FFT) size of 64, and a hop length of 16 samples "
            "(48-sample overlap, non-centered, yielding 33 × 17 bins per lead), compressed via log(1 + |<i>X</i>|), resized to "
            "32 × 32 by bilinear interpolation, and normalized with training-set spectrogram statistics; the two leads were stacked "
            "into a 2 × 32 × 32 input (cached in float16 in the primary seed-42 run and computed in float32 in the multi-seed "
            "repeatability runs)."
        ),
        "s3b_p3": (
            "For full reproducibility, complete layer dimensions are listed in Table III. The 2D-CNN used four convolutional "
            "blocks (16, 32, 64, and 64 channels; 3 × 3 kernels, padding 1, no bias) with batch normalization, rectified linear "
            "unit (ReLU) activation, and 2 × 2 max pooling (after blocks 1–3), followed by adaptive average pooling (1 × 1), "
            "dropout (<i>p</i> = 0.4), and a linear layer (64 → <i>C</i>). InceptionTime used two residual blocks of three "
            "Inception modules each (six modules total; 16 filters per branch, bottleneck size 16, kernel sizes 39, 19, and 9, "
            "plus a max-pool 1 × 1 branch), global average pooling, dropout (0.2), and a linear head (64 → <i>C</i>). "
            "ResNet18-1D used a stem convolution (kernel 7, stride 2, 32 channels, max-pool stride 2) followed by four residual "
            "stages of two BasicBlocks each (32, 64, 128, and 256 channels; kernel size 3; stride 2 downsampling on stages 2–4), "
            "adaptive average pooling, and a linear head (256 → <i>C</i>). The BiLSTM processed 324 time steps of two lead values "
            "through two bidirectional layers of 64 hidden units per direction (128-D concatenated final hidden state), dropout "
            "(0.3), and a linear head (128 → <i>C</i>)."
        ),

        "s3c_p1": (
            "The DL models were trained on CPU with batch size 128, AdamW (initial learning rate 10<sup>−3</sup>, weight decay "
            "10<sup>−4</sup>), and class-weighted cross-entropy loss, using square-root inverse-frequency weights for 2D-CNN and "
            "BiLSTM (three-class [0.602, 6.230, 2.172]; binary [0.737, 2.512]) and inverse-frequency weights for InceptionTime "
            "and ResNet18-1D (three-class [0.362, 38.808, 4.720]; binary [0.543, 6.312]). Maximum epochs and early-stopping "
            "patience, monitored on validation macro-F1, are listed in Table III. For 2D-CNN, ReduceLROnPlateau halved the "
            "learning rate after two epochs without validation macro-F1 improvement. Training-only Gaussian noise (σ = 0.01) was "
            "added to waveforms for InceptionTime, ResNet18-1D, and BiLSTM. The checkpoint with highest validation macro-F1 was "
            "selected. In the primary seven-model comparison, the random seed was fixed at 42. To quantify initialization and "
            "training variance, the four computationally tractable models (RBF-SVM, RF, MLP, and 2D-CNN) were additionally "
            "repeated across three fixed random seeds ({42, 123, 2026}) in float32, reporting mean ± SD. Extending this repeat "
            "to InceptionTime (~247 s per training epoch), ResNet18-1D, and BiLSTM (~1,003 s per epoch) exceeded our 2-vCPU "
            "compute budget; these per-epoch rates are profiling measurements, not total training times."
        ),
        "s3c_p2": (
            "Performance was assessed using overall accuracy, <i>balanced accuracy</i> (unweighted mean of per-class recalls), "
            "macro-F1, weighted F1, class-wise precision, recall (sensitivity), and F1-score, plus binary ROC-AUC and PR-AUC "
            "(average precision) where continuous score outputs were available [10]–[12]. For class <i>c</i>:"
        ),
        "s3c_eq_after": (
            "where Precision<sub><i>c</i></sub> = TP<sub><i>c</i></sub> / (TP<sub><i>c</i></sub> + FP<sub><i>c</i></sub>), "
            "Macro-F1 = (1/<i>K</i>) ∑ F1<sub><i>c</i></sub>, and Balanced Accuracy = (1/<i>K</i>) ∑ Recall<sub><i>c</i></sub> "
            "give rare S and V classes equal weight with N. In the binary task, abnormal recall refers to the combined S + V class. "
            "We also evaluate per-record performance across all 18 DS2 test records to quantify patient-level generalization. "
            "Finally, to test whether alternative imbalance techniques resolve S-class collapse on the exact same DS1/DS2 split, "
            "we perform a 10-strategy 2D-CNN ablation comparing unweighted CE, sqrt/inverse CE, focal loss (γ = 1, 2) [14], "
            "class-balanced focal loss [15], logit-adjusted CE [16], balanced mini-batch oversampling, ECG waveform augmentation, "
            "and focal+augmentation, evaluated under both default argmax and validation-tuned probability multipliers."
        ),

        "s3d_p1": (
            "Efficiency was assessed via training time (s), clearly distinguished model-size metrics, algorithmic complexity "
            "(MACs/ops plus trainable parameters for neural networks, support vectors for RBF-SVM, and tree nodes for RF), and "
            "CPU inference latency per heartbeat. Model-only latency was defined as"
        ),
        "s3d_eq_after": (
            "where <i>t</i><sub>test</sub> is prediction time (s) and <i>N</i><sub>test</sub> is test beat count, giving ms/beat. "
            "Because Eq. (3) excludes preprocessing (imputation/scaling for classical models and STFT for 2D-CNN), we conducted "
            "a controlled end-to-end CPU benchmark measuring <i>both</i> preprocessing (<i>t</i><sub>pre</sub>) and model forward "
            "pass (<i>t</i><sub>mod</sub>) separately and jointly (<i>t</i><sub>e2e</sub> = <i>t</i><sub>pre</sub> + "
            "<i>t</i><sub>mod</sub>)."
        ),
        "s3d_p2": (
            "<i>Exact Timing Protocol and Environment:</i> All controlled benchmarks ran strictly single-threaded "
            "(OMP/MKL/OpenBLAS/PyTorch threads = 1) using monotonic high-resolution timers on a Linux x86_64 (kernel 6.1.158+) "
            "cloud virtual machine with an Intel Xeon CPU @ 2.60 GHz (2 logical CPUs, 3.85 GB RAM, no GPU), Python 3.11.2, "
            "PyTorch 2.15.0, scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1, and joblib 1.6.0. Both streaming (batch size "
            "<i>B</i> = 1) and batched (<i>B</i> = 128) modes were timed: for neural models and sklearn MLP, 25–50 warm-up "
            "passes and 100–300 timed repetitions at <i>B</i> = 1 (5 warm-up, 15–30 repeats at <i>B</i> = 128); for isolated "
            "5-stage STFT profiling, 50 warm-up / 500 repeats at <i>B</i> = 1 (10 / 80 at <i>B</i> = 128); for fitted RBF-SVM "
            "and RF, 15 warm-up and 80 (SVM) or 40 (RF) repeats at <i>B</i> = 1 (3 warm-up, 12–20 repeats at <i>B</i> = 128). "
            "We report median and 95th-percentile (P95) ms/beat across all seven models for statistical consistency. Model "
            "size is reported separately as (i) raw FP32 parameter/weight memory (MB) and (ii) serialized disk artifact size "
            "(MB, .pt or .joblib files, which include optimizer state for sklearn MLP and imputer/scaler metadata). Reported "
            "training seconds in Tables VI and VIII use the same definition: the 3-seed mean elapsed time for model setup, "
            "fitting, and the DS2 prediction pass, excluding metric computation; this is not an inference-only latency "
            "measurement."
        ),

        # Section IV — Results & Discussion
        "s4_intro": (
            "All seven models were evaluated on the held-out DS2 test set of 41,889 beats (36,872 N, 1,801 S, 3,216 V) using the "
            "two-lead configuration. All confusion matrices were recomputed from the saved predictions: every binary matrix sums to [36,872 N, "
            "5,017 S+V] = 41,889 and every three-class matrix sums to [36,872 N, 1,801 S, 3,216 V] = 41,889, matching Tables IV "
            "and V to two decimal places (&lt; 10<sup>−6</sup>% recomputation discrepancy)."
        ),
        "s4a_p1": (
            "Table IV presents the complete binary classification performance (N versus S+V) across all seven models, including "
            "accuracy, balanced accuracy, macro-F1, per-class precision, recall, and F1-score, plus ROC-AUC and PR-AUC. The "
            "2D-CNN (STFT) achieved the highest overall accuracy (92.45%), macro-F1 (78.34%), abnormal precision (80.28%), "
            "abnormal F1 (60.87%), and PR-AUC (0.677 in the score-logged float32 checkpoint). However, evaluating "
            "<i>balanced accuracy</i> changes the ranking: MLP attained the highest balanced accuracy (80.39%; S+V recall "
            "80.17%), closely followed by InceptionTime (79.42%; highest abnormal sensitivity 81.34%), compared with 73.69% for "
            "2D-CNN (STFT)."
        ),
        "s4a_p2": (
            "As shown in Fig. 4, the binary 2D-CNN (STFT) confusion matrix shows 36,268 correctly classified normal beats and "
            "2,459 correctly classified abnormal beats, with 604 normal beats misclassified as abnormal (false positives) and "
            "2,558 abnormal beats misclassified as normal (false negatives). While this corresponds to 92.45% accuracy and "
            "98.36% normal sensitivity, it misses 50.99% of abnormal beats. Fig. 5 compares aggregate metrics (accuracy, balanced "
            "accuracy, macro-F1) alongside abnormal (S+V) precision, sensitivity, and F1 across all seven models, confirming the "
            "precision–recall trade-off between 2D-CNN (high precision, conservative recall) and MLP/InceptionTime (high recall, "
            "lower precision of 33.0%–36.0%)."
        ),

        "s4b_p1": (
            "Table V reports the complete three-class (N/S/V) performance with per-class precision, recall, F1-score, and exact "
            "error routing of the 1,801 true S beats. Fig. 6 plots aggregate metrics alongside a per-class precision/recall/F1 "
            "heatmap, and Fig. 7 shows the 2D-CNN (STFT) confusion matrix together with the fate of all 1,801 true S beats across "
            "every model. The 2D-CNN (STFT) achieved the highest accuracy (87.21%) and macro-F1 (56.17%; N F1 = 92.9%, V F1 = "
            "68.0%, S F1 = 7.63%), while ResNet18-1D achieved the highest balanced accuracy (59.89%) and V-class sensitivity "
            "(92.23%). Random Forest obtained 89.55% N sensitivity and 83.80% V sensitivity but failed to detect any S beats "
            "(0/1,801 = 0.00%). Across all seven models, S-beat sensitivity remained critically low, ranging from <b>0.00% to "
            "7.55%</b>, with S precision of only 0.0%–7.7% and S F1 of 0.00%–7.63%—meaning 92.4%–100.0% of true S beats "
            "were missed."
        ),
        "s4b_p2": (
            "<i>Why Class Weighting Failed to Resolve S-Class Collapse:</i> Three verified technical factors explain why standard "
            "inverse-frequency and square-root class weights did not prevent S-class failure: "
            "(1) <i>Severe training-set scarcity:</i> Because 586 of the 900 DS1 S beats (65.11%) lie in validation records, "
            "training contained only 314 S beats (0.86%; N:S = 107.2:1)—insufficient diversity to generalize to 1,801 unseen DS2 "
            "S beats across different patients. "
            "(2) <i>Physiological QRS similarity without RR-interval context:</i> Supraventricular ectopic beats conduct through "
            "the normal His–Purkinje pathway and therefore resemble normal beats morphologically. Direct measurement on DS2 "
            "(41,889 beats) confirms near-identical same-record MLII QRS Pearson correlation between N (median 0.995, IQR "
            "0.988–0.997) and S (median 0.993, IQR 0.988–0.996; single-feature S-vs.-N ROC-AUC = <b>0.562</b>, near chance), "
            "contrasted with aberrant V beats (median 0.620; V-vs.-N ROC-AUC = <b>0.988</b>). Without inter-beat timing "
            "(where pre-RR ratio reaches ROC-AUC 0.690 and pause ratio 0.742), 64.5%–97.9% of true S beats are absorbed into N "
            "(Fig. 7b). "
            "(3) <i>Gradient amplification without separability:</i> Multiplying the loss of 314 overlapping S beats by up to "
            "38.8× (inverse) or 6.2× (sqrt) amplifies noisy boundary updates and floods predictions with false alarms "
            "(894–4,762 false S beats across the six class-weighted/neural models emitting S detections, i.e., 12.0–127.7 false "
            "positives per true positive; RF emitted 2 FP and 0 TP) without supplying the missing rhythm cue."
        ),
        "s4b_p3": (
            "<i>Multi-Seed Repeatability (Seeds {42, 123, 2026}):</i> Table VI reports 3-seed mean ± SD results for "
            "RBF-SVM, RF, MLP, and 2D-CNN (STFT) using the legacy float32 STFT recomputation protocol (15-epoch cap, "
            "patience 4). RBF-SVM is deterministic (SD = 0.00%) and matches Tables IV–V identically. RF shows tight stability "
            "(±0.46 pp binary, ±0.47 pp 3-class macro-F1; S recall 0.00 ± 0.00%). Neural models exhibit larger seed "
            "variance—especially MLP (3-class macro-F1 39.40 ± 3.82%; binary abnormal recall 76.14 ± 13.22%) and 2D-CNN "
            "(3-class macro-F1 50.89 ± 2.41%, S recall 3.61 ± 0.29%; V recall 72.26 ± 14.01%). The primary seed-42 "
            "checkpoint in Tables IV–V is a distinct FP32 model trained with FP16-cached STFT inputs and the original "
            "30-epoch cap/patience-6 schedule; its three-class macro-F1 (56.17%) and S recall (7.55%) are respectively "
            "2.19 and 13.41 sample-SD units above the legacy 3-seed means. These checkpoint, cache-precision, and schedule "
            "differences must not be conflated, and the primary checkpoint should not be interpreted as a typical float32 "
            "repeat. Crucially, low S recall (0.00%–4.89%) persists across every legacy seed, indicating systematic S-class "
            "collapse within the tested protocol rather than a single-seed artifact."
        ),
        "s4b_p4": (
            "<i>Imbalance-Handling and Threshold-Tuning Experiments:</i> Table VII and Fig. 8(b) summarize 10 imbalance strategies "
            "evaluated on 2D-CNN (STFT) under the exact same DS1/DS2 split (seed 42, float32). With default argmax, focal loss "
            "(γ = 1, 2), class-balanced focal loss, logit adjustment, and ECG waveform augmentation leave S recall at "
            "0.06%–5.94% (S F1 0.11%–6.24%); inverse-frequency CE reaches 6.11% S recall and 8.57% S F1. Balanced "
            "mini-batch oversampling reaches the highest argmax macro-F1 (59.60%; "
            "S precision 28.5%, S recall 5.61%, S F1 9.37%). Applying validation-based probability threshold tuning improves S F1 "
            "across nearly all losses—peaking at <b>19.48%</b> (S recall 17.38%, unweighted CE) and <b>18.94%</b> (S recall "
            "14.05%, macro-F1 <b>62.80%</b>, balanced sampler; exploratory checks adding 5 pre/post RR features with tuning "
            "reached 16.92% S F1, 38.7% S precision). Thus, imbalance losses and threshold calibration help noticeably but "
            "cannot achieve clinically reliable S sensitivity from isolated morphology with 314 training S beats."
        ),
        "s4b_p5": (
            "<i>Per-Record Generalization Across DS2:</i> Pooled test metrics mask severe patient-level skew. Across the 18 "
            "held-out DS2 records (Fig. 8a, representative float32 2D-CNN), median record accuracy is <b>95.7%</b> (range "
            "22.5%–99.9%) and median macro-F1 is <b>53.4%</b> (range 12.4%–66.7%). However, at least one S beat is detected in "
            "only <b>2 of the 13</b> S-bearing records. Critically, record <b>232</b> alone contains 1,382 of all 1,801 DS2 "
            "S beats (<b>76.74%</b>; record 222 adds 209 = 11.60%); on record 232, accuracy collapses to <b>22.5%</b> (4/1,382 "
            "S detected; MLP falls to 0.3% accuracy, 0/1,382 S detected). Even on clinically benign records without S beats, "
            "false S predictions inflate alarm rates, reinforcing that isolated morphology classifiers require clinician review "
            "and rhythm context."
        ),

        "s4c_p1": (
            "Table VIII consolidates complete complexity units, MACs/ops, clearly separated raw FP32 parameter memory vs. "
            "serialized disk size (MB), training time (fit + DS2 prediction), Eq. (3) model-only latency, and controlled "
            "single-thread x86 CPU end-to-end latency (preprocessing + model forward pass) for all seven models. Fig. 9 "
            "visualizes the stacked latency breakdown at <i>B</i> = 1 (streaming) and <i>B</i> = 128 (batched) alongside the "
            "five-stage STFT profile."
        ),
        "s4c_p2": (
            "Including preprocessing substantially alters single-beat rankings relative to the Eq. (3) model-only numbers: "
            "for <b>2D-CNN (STFT)</b> at <i>B</i> = 1 (three-class), preprocessing adds a median 0.168 ms (mean 0.188 ms; "
            "<b>21.4%</b> of the 0.783 ms median / 0.841 ms mean end-to-end latency; P95 = 1.19 ms; binary median 0.734 ms E2E, "
            "0.165 ms / 22.5% preprocessing share). In isolated 5-stage STFT profiling (<i>B</i> = 1, 500 repeats, total median "
            "0.084 ms stage sum / 0.099 ms joint), 2-lead STFT magnitude accounts for <b>63%</b> (0.053 ms) and 32 × 32 bilinear "
            "resize for <b>24%</b> (0.020 ms); at <i>B</i> = 128, resize becomes the largest preprocessing stage (<b>51%</b> vs. "
            "39% STFT), and total end-to-end latency drops to 0.305 ms/beat (10.9% preprocessing share). For <b>MLP (sklearn)</b>, "
            "imputation and scaling consume <b>59.0%</b> of <i>B</i> = 1 latency (0.586 ms median E2E; P95 = 0.69 ms; dropping to "
            "0.014 ms/beat at <i>B</i> = 128, or 0.015 ms/beat median [0.0024 ms at <i>B</i> = 128] in pure NumPy FP32 without "
            "scikit-learn dispatch overhead). "
            "<b>Random Forest</b> shows the sharpest batching gap: 7.92 ms/beat at <i>B</i> = 1 due to per-call Python/tree "
            "dispatch across 200 trees (97,174 nodes), dropping nearly 97× to 0.082 ms/beat at <i>B</i> = 128. Meanwhile, raw "
            "1D DL models spend &lt; 0.7% on preprocessing but remain compute-bound (ResNet18-1D: 1.74 ms, 14.63M MACs; "
            "InceptionTime: 2.94 ms, 38.05M MACs; BiLSTM: 3.76 ms, 42.80M MACs at <i>B</i> = 1)."
        ),
        "s4c_p3": (
            "Model-size definitions also reveal substantial serialization overhead: sklearn MLP requires only 0.35 MB of raw "
            "FP32 weights (91,523 params) vs. 1.42 MB pickled with Adam moment vectors, and RBF-SVM doubles from 10.51 MB FP32 "
            "(4,238 support vectors × 648) to 21.12 MB FP64 pickled on disk. Neural 2D-CNN (STFT) remains the smallest overall "
            "artifact (0.233 MB raw FP32; 0.241–0.242 MB saved, 60,674–60,739 params), while MLP requires the fewest MACs "
            "(91.3k vs. 3.24M for 2D-CNN, 35.5× lower). Crucially, because all timings were recorded on a 2.60 GHz Xeon "
            "cloud-VM CPU without embedded profiling, these values characterize <i>x86 analytical efficiency only</i> and "
            "do <b>not</b> establish edge-device readiness; microcontroller latency, RAM heap, quantization impact, and power "
            "consumption remain unmeasured pending the ESP32-S3 COM6 validation specified in Section IV-E."
        ),

        "s4d_p1": (
            "Fig. 10 formalizes the multi-objective trade-off between predictive performance (macro-F1 and balanced accuracy, "
            "rather than headline accuracy alone), <i>serialized disk size</i>, and end-to-end streaming x86 CPU latency across "
            "all seven models. No single architecture dominates every criterion, and conclusions depend on the size definition. "
            "In the serialized-size <i>(size, macro-F1)</i> plane, 2D-CNN (STFT) is the only evaluated model on the frontier in "
            "both tasks (0.24 MB; 78.34% binary and 56.17% three-class macro-F1). When evaluated by binary balanced accuracy "
            "(Fig. 10b), three models form the serialized-size frontier: 2D-CNN (0.24 MB, 73.69%), InceptionTime (0.49 MB, "
            "79.42%), and MLP (1.42 MB, 80.39%). If raw FP32 parameter memory is used instead, however, MLP (0.349 MB, "
            "80.39%) dominates InceptionTime (0.458 MB, 79.42%) on binary balanced accuracy, so MLP's serialized joblib "
            "overhead materially affects the frontier. In the <i>(B = 1 end-to-end latency, three-class macro-F1)</i> plane "
            "(Fig. 10c), MLP (0.59 ms, 43.21%) and 2D-CNN (0.78 ms, 56.17%) form the frontier; shifting from model-only "
            "(hollow markers) to end-to-end timing (solid markers) visibly narrows the speed margin between MLP and 2D-CNN. "
            "By contrast, BiLSTM (3.76 ms), RBF-SVM (21.12 MB serialized), and InceptionTime (38.05M MACs) are dominated on "
            "three-class macro-F1 within this benchmark."
        ),
        "s4d_p2": (
            "<i>Key Limitations and Clinical Implications:</i> Four boundaries govern interpretation of these results. First, "
            "because S-class sensitivity is critically low (0.00%–7.55%; missing &gt; 92% of S beats, and dropping to 22.5% "
            "accuracy on S-dominant record 232), <b>none of the evaluated isolated-beat models is suitable for standalone "
            "clinical arrhythmia screening or autonomous alarming</b>; high overall accuracy (up to 92.45% binary, 87.21% "
            "three-class) must not be conflated with clinical reliability. Second, segmentation relies on ground-truth R-peak "
            "annotations rather than an automated QRS detector, and requires a 600 ms post-R window (minimum buffering delay). "
            "Third, multi-seed float32 re-runs covered the four tractable models; three-seed re-training of the heaviest neural "
            "models (InceptionTime, ResNet18-1D, BiLSTM) and binary PR-AUC for models without saved probability logs remain "
            "future additions. Fourth, record 201 (DS1) and record 202 (DS2) share a subject in the standard de Chazal split, "
            "six non-V1 records and F/Q beats were excluded, and no physical embedded hardware benchmark was performed. "
            "Section IV-E instead specifies a reproducible ESP32-S3 protocol with 2D-CNN evaluated before MLP; all on-device "
            "entries remain pending until raw COM6 logs are available."
        ),

        "s4e_p1": (
            "<i>On-Device Validation (ESP32-S3; Pending Raw COM6 Capture):</i> To test whether the x86 findings transfer "
            "to a microcontroller, the best-performing 2D-CNN (STFT) is prioritized for first evaluation, followed by the "
            "lower-compute MLP. The deployment uses an ESP32-S3 at 240 MHz, PlatformIO/Arduino, <i>-O3</i> optimization, and "
            "<i>esp_timer_get_time</i> for preprocessing (<i>t</i><sub>pre</sub>) and inference (<i>t</i><sub>inf</sub>) "
            "timing, with end-to-end latency defined as <i>t</i><sub>e2e</sub> = <i>t</i><sub>pre</sub> + "
            "<i>t</i><sub>inf</sub>. The 2D-CNN firmware implements the exact 64-point FFT/hop-16 STFT, 33 × 17 → 32 × 32 "
            "bilinear resize, log(1 + |<i>X</i>|) compression, and training-fitted spectrogram normalization before its "
            "folded FP32 or INT8 network; the MLP firmware uses the same 648-D standardization and exported FP32 or INT8 "
            "weights. A fixed stratified DS2 subset (20 beats/class, seed 20261210) is embedded for paired on-device/PC "
            "checks, while activation scales for INT8 are calibrated on training data only. The protocol uses 20 warm-up "
            "passes and three timed repeats per beat for 2D-CNN (50 and five for MLP), followed by at least three independent "
            "reset runs per model. Each raw capture is delimited by BENCHMARK_START and BENCHMARK_DONE sentinel lines."
        ),
        "s4e_p2": (
            "Table IX reports median and P95 latency, working-RAM arena and free heap, model flash bytes, FP32/INT8 agreement, "
            "PC agreement, and embedded-subset class recalls. The subset is a deployment check, not a replacement for the "
            "full 41,889-beat DS2 evaluation, and no power measurement is claimed without an external meter. All entries are "
            "deliberately marked <b>[PENDING: COM6 capture]</b>: the preparation sandbox has no USB serial device, physical "
            "ESP32-S3, or COM6 toolchain, so no on-device value has been estimated or fabricated. Consequently, the results "
            "above establish x86 analytical efficiency only; the 600 ms post-R buffering delay remains dominant and no "
            "“real-time,” “edge-ready,” or clinical-deployment claim is made."
        ),

        # Section V — Original concise Conclusion preserved with moderated claims
        "s5_p1": (
            "This study evaluated seven ML and DL models for isolated binary and three-class ECG heartbeat classification using "
            "two-lead (MLII, V1) 0.9-s segments, ground-truth R-peak annotations, and record-wise inter-patient splitting on the "
            "MIT-BIH Arrhythmia Database. Models were compared using imbalance-aware classification metrics, parameter/model-size "
            "definitions, training time, and controlled end-to-end x86 CPU latency including preprocessing. On the primary "
            "seed-42 benchmark, the 2D-CNN (STFT) achieved the highest macro-F1 (78.34% binary, 56.17% three-class) with the "
            "smallest saved size (0.241–0.242 MB) and 0.78 ms/beat median streaming end-to-end latency (including 21.4% STFT "
            "preprocessing), whereas MLP achieved the highest binary balanced accuracy (80.39%) and lowest CPU latency "
            "(0.59 ms/beat). However, critically low sensitivity for supraventricular ectopic (S) beats (0.00%–7.55% across all "
            "seven models; confirmed across 3 seeds and 10 imbalance-handling strategies), severe per-record skew (76.7% of DS2 "
            "S beats in record 232), and the mandatory 600 ms post-R buffering delay remain major barriers to clinical deployment. "
            "The 2D-CNN was selected for first ESP32-S3 deployment because of its macro-F1 and compact serialized size, with "
            "the MLP second; all on-device entries remain pending raw COM6 capture rather than inferred from x86 timings."
        ),
        "s5_p2": (
            "Future work will focus on integrating causal inter-beat RR-interval context and record-stratified validation to "
            "improve S-beat detection, coupling classification with automated real-time QRS detection, applying model compression "
            "and quantization, and validating performance on independent external ECG databases and physical wearable or "
            "microcontroller hardware. The immediate deployment step is to execute the specified ESP32-S3 COM6 protocol and "
            "replace every pending table entry with values recomputed from raw serial logs."
        ),
    }


def _img_flow(fname: str, width_pt: float) -> Image:
    p = FIG / fname
    with PILImage.open(p) as im:
        w, h = im.size
    img = Image(str(p), width=width_pt, height=width_pt * (h / w))
    img.hAlign = "CENTER"
    return img


def _top_tbl(roman, title_tc, hdr, rows, widths, st, aligns, note="", font_sz=6.35, mid_rules=None, pad_v=1.35):
    items = [
        safe_p(f"TABLE {roman}", st["tnum"]),
        safe_p(small_caps_markup(title_tc, 7.8, 6.2), st["tcap"]),
        ieee_table(hdr, rows, widths, st, aligns=aligns, font_sz=font_sz, mid_rules=mid_rules, pad_v=pad_v),
    ]
    if note:
        items.append(safe_p(note, st["tnote"]))
    return VStack(items, CW)


def _top_fig(fname, w_mm, cap, st):
    return VStack([_img_flow(fname, w_mm * mm), safe_p(cap, st["fcap"])], CW)


def _build_pdf_floats(T: dict, st: dict) -> dict[int, list[VStack]]:
    title_block = VStack([
        safe_p(
            "Balancing Classification Performance and<br/>"
            "Computational Efficiency in ECG<br/>"
            "Arrhythmia Classification",
            st["title"],
        ),
        Spacer(1, 20),  # Blank double-blind author space matching 02J41Q8G (1).pdf
    ], CW)

    # Side-by-side TABLE I & TABLE II (strict IEEE top float on p.2, compact & readable!)
    t1_box = VStack([
        safe_p("TABLE I", st["tnum"]),
        safe_p(small_caps_markup("Dataset and Experimental Configuration", 7.6, 6.0), st["tcap"]),
        ieee_table(T["t1"][0], T["t1"][1], [29 * mm, 64 * mm], st, aligns=["L", "L"], font_sz=6.05, pad_v=1.0),
    ], 93 * mm)
    t2_box = VStack([
        safe_p("TABLE II", st["tnum"]),
        safe_p(small_caps_markup("Number of Beats per Class (Verified Exact)", 7.6, 6.0), st["tcap"]),
        ieee_table(T["t2"][0], T["t2"][1], [28 * mm, 14 * mm, 12.5 * mm, 13.5 * mm, 15.4 * mm],
                   st, aligns=["L", "R", "R", "R", "R"], font_sz=6.2, mid_rules=[3], pad_v=1.55),
        safe_p("Note: All 38 MLII + V1 records are disjoint across subsets; 65.11% of DS1 S beats (586/900) "
               "fall in validation, leaving 314 S training beats (N:S = 107.2:1) vs. 1,801 in DS2 (5.74× test/train ratio).", st["tnote"]),
    ], 83.4 * mm)
    t1_t2_pair = Table([[t1_box, "", t2_box]], colWidths=[93 * mm, 5.0 * mm, 83.4 * mm])
    t1_t2_pair.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    t1_t2_stack = VStack([t1_t2_pair], CW)

    fig1 = _top_fig(
        "fig1_workflow_pipeline.png", 145.0,
        "Fig. 1. Controlled ECG heartbeat classification workflow: record and lead eligibility (38 MLII + V1 records), "
        "ground-truth R-peak beat segmentation (108 pre-R + 216 post-R samples = 0.9 s at 360 Hz), record-wise DS1/DS2 "
        "partition, end-to-end timed inference boundary, and evaluation metrics.",
        st,
    )

    # Side-by-side Fig. 2 & Fig. 3 on p.3!
    f2_box = VStack([
        _img_flow("fig2_authentic_stft_waveforms.jpg", 98 * mm),
        safe_p("Fig. 2. Representative two-lead ECG waveforms (MLII, V1) and STFT log-magnitude spectrograms for N, S, and V beats.", st["fcap"]),
    ], 99 * mm)
    f3_box = VStack([
        _img_flow("fig2_authentic_segmentation.png", 76 * mm),
        safe_p("Fig. 3. Two-lead ECG heartbeat segmentation around an annotated R-peak position n<sub>i</sub> (108 pre-R = 300 ms; 216 post-R = 600 ms buffer).", st["fcap"]),
    ], 77.4 * mm)
    f2_f3_pair = Table([[f2_box, "", f3_box]], colWidths=[99 * mm, 5.0 * mm, 77.4 * mm])
    f2_f3_pair.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    f2_f3_stack = VStack([f2_f3_pair], CW)

    t3 = _top_tbl(
        "III", "Models, Input Shapes, Complete Layer Dimensions, Complexity Units, and Training Hyperparameters",
        T["t3"][0], T["t3"][1],
        [23 * mm, 19 * mm, 63 * mm, 28 * mm, CW - 133 * mm],
        st, ["L", "C", "L", "C", "L"],
        note="All DL models trained with AdamW (lr = 10<sup>−3</sup>, weight decay = 10<sup>−4</sup>, batch size = 128); early stopping monitored validation macro-F1. "
             "BN = batch normalization; GAP = global/adaptive average pooling; FC = fully connected layer; bneck = bottleneck; bs = batch size; pat. = patience. "
             "Classical SVM/RF/MLP used median imputation and z-scaling fitted on training data only.",
        font_sz=6.05, pad_v=1.15,
    )

    t4 = _top_tbl(
        "IV", "Binary Classification Performance (N vs. S+V) on Held-Out DS2 (N = 41,889 Beats, Seed 42)",
        T["t4"][0], T["t4"][1],
        [23.5 * mm, 13.5 * mm, 15 * mm, 16 * mm, 14 * mm, 14 * mm, 13.5 * mm, 15.5 * mm, 15 * mm, 14.5 * mm, CW - 154.5 * mm],
        st, ["L", "C", "C", "C", "C", "C", "C", "C", "C", "C", "C"],
        note="Class supports: 36,872 N and 5,017 abnormal (S+V). Bold highlights column best. All metrics verified against confusion matrices (&lt; 10<sup>−6</sup>% discrepancy). "
             "*ROC-AUC and PR-AUC (average precision) for MLP (re-fit Acc 81.65%) and 2D-CNN (float32 checkpoint, Acc 91.68%) computed from score-logged runs; "
             "the other columns use the primary FP32 model with FP16-cached STFT inputs. “—” denotes checkpoints without saved continuous probability outputs (no values interpolated).",
        font_sz=6.05, pad_v=1.15,
    )

    # Side-by-side Fig. 4 & Fig. 5 on p.4!
    f4_box = VStack([
        _img_flow("fig4a_binary_2dcnn_cm.png", 49 * mm),
        safe_p("Fig. 4. Binary confusion matrix for 2D-CNN (STFT) on DS2 (N = 41,889; exact counts and row percentages).", st["fcap"]),
    ], 51 * mm)
    f5_box = VStack([
        _img_flow("fig3_binary_performance.png", 124 * mm),
        safe_p("Fig. 5. Binary classification results across all seven models on DS2: (a) accuracy, balanced accuracy, and macro-F1; "
               "(b) abnormal (S+V) precision, sensitivity (recall), and F1-score (n = 5,017).", st["fcap"]),
    ], 125.4 * mm)
    f4_f5_pair = Table([[f4_box, "", f5_box]], colWidths=[51 * mm, 5.0 * mm, 125.4 * mm])
    f4_f5_pair.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    f4_f5_stack = VStack([f4_f5_pair], CW)

    t5 = _top_tbl(
        "V", "Three-Class Classification Performance (N / S / V) on Held-Out DS2 — Complete Per-Class Metrics (Seed 42)",
        T["t5"][0], T["t5"][1],
        [23 * mm, 13.5 * mm, 15 * mm, 16 * mm, 29 * mm, 29 * mm, 29 * mm, CW - 154.5 * mm],
        st, ["L", "C", "C", "C", "C", "C", "C", "C"],
        note="Class supports: 36,872 N, 1,801 S, 3,216 V (total 41,889; 9.03 h). Per-class columns report Precision / Recall (Sensitivity) / F1-score (%). "
             "Last column shows exact confusion-matrix routing of the 1,801 true S beats (sum = 1,801 on every row). Bold marks best accuracy, balanced accuracy, macro-F1, S recall, and V recall. "
             "Primary checkpoint = seed-42 FP32 model with FP16-cached STFT inputs (30-epoch cap, patience 6); Table VI uses a distinct legacy float32 STFT schedule.",
        font_sz=6.05, pad_v=1.15,
    )

    fig6 = _top_fig(
        "fig5_three_class_metrics_heatmap.png", 150.0,
        "Fig. 6. Three-class results of all seven models on DS2: (a) accuracy, balanced accuracy, and macro-F1; "
        "(b) complete per-class precision, recall (sensitivity), and F1-score heatmap highlighting systematic S-class collapse (dashed box).",
        st,
    )

    fig7 = _top_fig(
        "fig6_s_class_error_and_cm.png", 146.0,
        "Fig. 7. (a) Three-class confusion matrix of 2D-CNN (STFT) on DS2 (counts sum to 41,889; row percentages shown). "
        "(b) Fate of all 1,801 true S-class beats across all seven models, with total true positives (TP) and false S alarms (FP).",
        st,
    )

    t6 = _top_tbl(
        "VI", "Multi-Seed Repeatability on DS2 — Legacy Float32 STFT (Seeds {42, 123, 2026}, Mean ± SD)",
        T["t6"][0], T["t6"][1],
        [28 * mm, 19.5 * mm, 19.5 * mm, 19.5 * mm, 20.5 * mm, 20 * mm, 18.5 * mm, 21.5 * mm, CW - 167 * mm],
        st, ["L", "C", "C", "C", "C", "C", "C", "C", "R"],
        note="Mean ± SD across seeds {42, 123, 2026} on the exact DS1/DS2 split. Legacy float32 STFT repeat (15-epoch cap, patience 4); "
             "Tables IV–V instead use the distinct primary FP32 model with FP16-cached STFT inputs (30-epoch cap, patience 6). Primary 3C MF1 56.17% and S recall 7.55% are +2.19 and +13.41 sample SD from the legacy means. "
             "Last column = 3-seed mean elapsed setup + fit + DS2 prediction seconds (excluding metric computation), identical to Table VIII. "
             "Heavy 1D models were not repeated across seeds on the 2-vCPU budget (InceptionTime ~247 s/epoch; BiLSTM ~1,003 s/epoch, each a per-epoch profile, not total training time).",
        font_sz=6.0, mid_rules=[4], pad_v=1.12,
    )

    t7 = _top_tbl(
        "VII", "Imbalance-Handling and Validation Threshold-Tuning Ablation on 2D-CNN (STFT) — DS2 (Seed 42, Float32)",
        T["t7"][0], T["t7"][1],
        [44 * mm, 15.5 * mm, 15.5 * mm, 31.5 * mm, 16 * mm, 33.5 * mm, CW - 156 * mm],
        st, ["L", "C", "C", "C", "C", "C", "R"],
        note="Same DS1/DS2 split (314 training S beats, 0 RR features). [arg] = default argmax; [val.-tuned] = probability multipliers selected strictly on DS1 validation macro-F1. "
             "Per-class S columns report Precision / Recall / F1 (%). Balanced mini-batch oversampling + threshold tuning yields the highest macro-F1 (62.80%).",
        font_sz=5.95, pad_v=1.08,
    )

    fig8 = _top_fig(
        "fig_origrev_per_record_imbal.png", 149.0,
        "Fig. 8. (a) Per-record accuracy and macro-F1 across all 18 held-out DS2 records for representative float32 2D-CNN (STFT), "
        "showing collapse on record 232 (1,382 S beats = 76.7% of DS2 S support; 22.5% accuracy). "
        "(b) S-class F1-score across 10 imbalance-handling strategies under default argmax versus validation-tuned thresholds.",
        st,
    )

    t8 = _top_tbl(
        "VIII", "Model Size, MACs, Fit + DS2 Prediction Time, and End-to-End Single-Thread x86 CPU Latency (All Seven Models)",
        T["t8"][0], T["t8"][1],
        [21.5 * mm, 14 * mm, 17.5 * mm, 18 * mm, 16.5 * mm, 16.5 * mm, 11.5 * mm, 12 * mm, 18.5 * mm, 10.5 * mm, CW - 156.5 * mm],
        st, ["L", "C", "C", "C", "C", "C", "R", "R", "C", "R", "C"],
        note="Controlled latency: Intel Xeon @ 2.60 GHz cloud VM, 1 thread; median (and P95) ms/beat reported for 3-class at B = 1 and both tasks at B = 128 (medians of Pre and Mod are non-additive; paired means satisfy t<sub>pre</sub> + t<sub>mod</sub> = t<sub>e2e</sub>). "
             "FP32 = raw parameter/weight tensor memory; Disk = original saved .pt/.joblib file size. *Fit + DS2 prediction seconds are 3-seed means under the identical definition used in Table VI (model setup/fitting + DS2 prediction pass, excluding metric computation). "
             "†N/L = complete fit wall-clock totals not logged. Separate single-epoch profiling measured ~247 s/epoch (InceptionTime) and ~1,003 s/epoch (BiLSTM); these are not total training times. On-device latency/RAM/INT8/power remain unmeasured pending Section IV-E.",
        font_sz=5.72, pad_v=1.2,
    )

    t9 = _top_tbl(
        "IX", "ESP32-S3 On-Device Validation — 2D-CNN First, Then MLP (No Values Imputed)",
        T["t9"][0], T["t9"][1],
        [30 * mm, 20.5 * mm, 20.5 * mm, 20.5 * mm, 22 * mm, 22 * mm, 17 * mm, CW - 152.5 * mm],
        st, ["L", "C", "C", "C", "C", "C", "C", "C"],
        note="Median (and P95) ms/beat will be recomputed from raw COM6 logs at 240 MHz: t_pre = STFT/preprocessing, t_inf = network inference, t_e2e = t_pre + t_inf. "
             "RAM/Flash = working arena + free heap / model bytes. Agreement = FP32 vs. INT8 and on-device FP32 vs. PC FP32 predictions on the same fixed stratified DS2 subset (20 beats/class, seed 20261210). "
             "Subset accuracy/recalls are a deployment check only, not full-DS2 performance. Power is not measured without an external meter.",
        font_sz=5.65, pad_v=1.15,
    )

    fig9 = _top_fig(
        "fig_origrev_latency_7models.png", 151.0,
        "Fig. 9. Controlled single-thread x86 CPU end-to-end latency (three-class, median ms/beat; % preprocessing shown in parentheses) "
        "across all seven models at (a) streaming B = 1 and (b) batched B = 128. (c) Isolated 5-stage 2D-CNN STFT preprocessing breakdown "
        "(500 repeats at B = 1; 80 repeats at B = 128).",
        st,
    )

    fig10 = _top_fig(
        "fig_origrev_pareto_7models.png", 162.0,
        "Fig. 10. Formal multi-objective Pareto trade-off plots across all seven models: (a) binary macro-F1 vs. serialized disk size, "
        "(b) binary balanced accuracy vs. serialized disk size (3-model frontier; raw-FP32 MLP/InceptionTime reversal discussed in text), and (c) three-class macro-F1 vs. B = 1 single-thread x86 CPU latency "
        "(hollow circles = model-only; solid markers = end-to-end including preprocessing).",
        st,
    )

    return {
        1: [title_block],
        2: [t1_t2_stack, fig1],
        3: [f2_f3_stack, t3],
        4: [t4, f4_f5_stack],
        5: [t5, fig6],
        6: [fig7, t6],
        7: [t7, fig8],
        8: [t8, fig9],
        9: [fig10, t9],
        10: [],
    }


def _make_story(T: dict, P: dict, st: dict) -> list[Flowable]:
    def h1(roman: str, title: str):
        prefix = f"{roman}.&nbsp;&nbsp;" if roman else ""
        return safe_p(f"{prefix}{small_caps_markup(title, 9.6, 7.5)}", st["h1"])

    def h2(letter: str, title: str):
        return safe_p(f"{letter}.&nbsp;&nbsp;{title}", st["h2"])

    def eq_row(lhs: str, num: str):
        t = Table([[safe_p(lhs, st["eq"]), safe_p(f"({num})", st["eq_num"])]],
                  colWidths=[COL_W - 8.5 * mm, 8.5 * mm])
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ]))
        return t

    story = [
        safe_p(P["abstract"], st["abs"]),
        safe_p(P["keywords"], st["kw"]),

        h1("I", "Introduction"),
        safe_p(P["s1_p1"], st["body"]),
        safe_p(P["s1_p2"], st["body"]),
        safe_p(P["s1_p3"], st["body"]),
        safe_p(P["s1_p4"], st["body"]),

        h1("II", "Related Work"),
        h2("A", "Literature Review"),
        safe_p(P["s2a_p1"], st["body"]),
        safe_p(P["s2a_p2"], st["body"]),
        safe_p(P["s2a_p3"], st["body"]),
        safe_p(P["s2a_p4"], st["body"]),
        safe_p(P["s2a_p5"], st["body"]),
        h2("B", "Related Research and Controlled Contribution"),
        safe_p(P["s2b_p1"], st["body"]),
        safe_p(P["s2b_p2"], st["body"]),

        h1("III", "Methodology"),
        safe_p(P["s3_intro"], st["body"]),
        h2("A", "Dataset, Segmentation, and Tasks"),
        safe_p(P["s3a_p1"], st["body"]),
        safe_p(P["s3a_p2"], st["body"]),
        safe_p(P["s3a_p3"], st["body"]),
        safe_p(P["s3a_p4"], st["body"]),
        safe_p(P["s3a_figtext"], st["body"]),

        h2("B", "Models"),
        safe_p(P["s3b_p1"], st["body"]),
        safe_p(P["s3b_p2"], st["body"]),
        safe_p(P["s3b_p3"], st["body"]),

        h2("C", "Training and Evaluation"),
        safe_p(P["s3c_p1"], st["body"]),
        safe_p(P["s3c_p2"], st["body"]),
        eq_row("Recall<sub><i>c</i></sub> = TP<sub><i>c</i></sub> / (TP<sub><i>c</i></sub> + FN<sub><i>c</i></sub>)", "1"),
        eq_row("F1<sub><i>c</i></sub> = 2 × (Precision<sub><i>c</i></sub> × Recall<sub><i>c</i></sub>) / (Precision<sub><i>c</i></sub> + Recall<sub><i>c</i></sub>)", "2"),
        safe_p(P["s3c_eq_after"], st["body_noindent"]),

        h2("D", "Computational Efficiency"),
        safe_p(P["s3d_p1"], st["body"]),
        eq_row("<i>t</i><sub>beat</sub> = (<i>t</i><sub>test</sub> / <i>N</i><sub>test</sub>) × 1000", "3"),
        safe_p(P["s3d_eq_after"], st["body_noindent"]),
        safe_p(P["s3d_p2"], st["body"]),

        h1("IV", "Results and Discussion"),
        safe_p(P["s4_intro"], st["body"]),
        h2("A", "Binary Classification Analysis"),
        safe_p(P["s4a_p1"], st["body"]),
        safe_p(P["s4a_p2"], st["body"]),

        h2("B", "Three-Class Classification Analysis"),
        safe_p(P["s4b_p1"], st["body"]),
        safe_p(P["s4b_p2"], st["body"]),
        safe_p(P["s4b_p3"], st["body"]),
        safe_p(P["s4b_p4"], st["body"]),
        safe_p(P["s4b_p5"], st["body"]),

        h2("C", "Computational Efficiency"),
        safe_p(P["s4c_p1"], st["body"]),
        safe_p(P["s4c_p2"], st["body"]),
        safe_p(P["s4c_p3"], st["body"]),

        h2("D", "Performance–Efficiency Trade-Off and Limitations"),
        safe_p(P["s4d_p1"], st["body"]),
        safe_p(P["s4d_p2"], st["body"]),

        h2("E", "On-Device Validation (ESP32-S3; Pending Raw COM6 Capture)"),
        safe_p(P["s4e_p1"], st["body"]),
        safe_p(P["s4e_p2"], st["body"]),

        h1("V", "Conclusion"),
        safe_p(P["s5_p1"], st["body"]),
        safe_p(P["s5_p2"], st["body"]),

        h1("", "References"),
    ]
    for rf in REFS:
        story.append(safe_p(rf, st["ref"]))
    return story


class IEEEDocTemplate(BaseDocTemplate):
    def __init__(self, filename, float_map, last_col_bottom_extra=0.0, max_pages=12, **kw):
        super().__init__(filename, **kw)
        self.float_map = float_map
        self.max_pages = max_pages
        pts = []
        for pg in range(1, max_pages + 1):
            floats = float_map.get(pg, [])
            gap_between = 2.8 * mm
            gap_below = (2.0 * mm if pg == 1 else 3.5 * mm) if floats else 0.0
            total_fh = sum(f.height for f in floats) + max(0, len(floats) - 1) * gap_between
            col_top = PH - MT - total_fh - gap_below
            col_bot = MB + (last_col_bottom_extra if pg == max_pages else 0.0)
            col_h = max(col_top - col_bot, 40.0)
            f_left = Frame(ML, col_bot, COL_W, col_h, 0, 0, 0, 0, id=f"p{pg}_L")
            f_right = Frame(ML + COL_W + GUTTER, col_bot, COL_W, col_h, 0, 0, 0, 0, id=f"p{pg}_R")

            def _mk(fl_list, gb):
                def _draw(canv, doc):
                    y = PH - MT
                    for fi, fl in enumerate(fl_list):
                        y -= fl.height
                        fl.drawOn(canv, ML, y)
                        if fi < len(fl_list) - 1:
                            y -= gb
                return _draw

            pts.append(PageTemplate(id=f"pg{pg}", frames=[f_left, f_right], onPage=_mk(floats, gap_between)))
        self.addPageTemplates(pts)

    def handle_pageBegin(self):
        super().handle_pageBegin()
        self._nextPageTemplateIndex = min(self.page + 1, self.max_pages) - 1


def build_pdf(T: dict, P: dict, out_path: Path) -> int:
    st = make_styles()
    float_map = _build_pdf_floats(T, st)
    doc = IEEEDocTemplate(
        str(out_path), float_map, pagesize=A4,
        leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
        title=PAPER_TITLE, author="", subject="IEEE Conference Double-Blind Manuscript", creator="",
        max_pages=12,
    )
    doc.build(_make_story(T, P, st), canvasmaker=IEEEBlankCanvas)
    n_pages = doc.page

    # Auto-balance last page columns
    import pymupdf
    dc = pymupdf.open(str(out_path))
    lp = dc[-1]
    mid_x = PW / 2.0
    max_yl = max_yr = 0.0
    for b in lp.get_text("blocks"):
        if b[6] != 0:
            continue
        x0, y0, x1, y1 = b[:4]
        if x0 < mid_x - 20 and x1 > mid_x + 20:
            continue
        if x1 <= mid_x + 8:
            max_yl = max(max_yl, y1)
        elif x0 >= mid_x - 8:
            max_yr = max(max_yr, y1)
    dc.close()

    fl_last = float_map.get(n_pages, [])
    gb = 2.8 * mm
    gbelow = 3.5 * mm if fl_last else 0.0
    top_y = MT + sum(f.height for f in fl_last) + max(0, len(fl_last) - 1) * gb + gbelow
    used_l = max(0.0, max_yl - top_y)
    used_r = max(0.0, max_yr - top_y)
    avail = (PH - MB) - top_y
    if used_l > used_r + 25.0:
        extra_bot = max(0.0, avail - (0.5 * (used_l + used_r) + 18.0))
        for scale in (1.0, 0.88, 0.75, 0.55, 0.0):
            doc2 = IEEEDocTemplate(
                str(out_path), float_map, last_col_bottom_extra=extra_bot * scale, pagesize=A4,
                leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
                title=PAPER_TITLE, author="", subject="IEEE Conference Double-Blind Manuscript", creator="",
                max_pages=n_pages,
            )
            doc2.build(_make_story(T, P, st), canvasmaker=IEEEBlankCanvas)
            if doc2.page == n_pages:
                break
    return n_pages


def _add_runs(p, html_txt: str, font_size: float = 9.8, base_bold=False, base_italic=False):
    txt = html_txt.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")
    tokens = re.split(r"(<b>|</b>|<i>|</i>|<sub>|</sub>|<sup>|</sup>|<br/>)", txt)
    b = it = sub = sup = False
    for tok in tokens:
        if tok == "<b>": b = True
        elif tok == "</b>": b = False
        elif tok == "<i>": it = True
        elif tok == "</i>": it = False
        elif tok == "<sub>": sub = True
        elif tok == "</sub>": sub = False
        elif tok == "<sup>": sup = True
        elif tok == "</sup>": sup = False
        elif tok == "<br/>": p.add_run().add_break()
        elif tok:
            r = p.add_run(tok)
            r.bold = base_bold or b
            r.italic = base_italic or it
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = RGBColor(0, 0, 0)
            if sub: r.font.subscript = True
            if sup: r.font.superscript = True


def _set_cols(sec, n: int, space_mm: float = 5.0):
    sp = sec._sectPr
    for old in sp.findall(f'{{{sp.nsmap["w"]}}}cols'):
        sp.remove(old)
    tw = int(round(space_mm * 56.6929))
    sp.append(parse_xml(f'<w:cols {nsdecls("w")} w:num="{n}" w:space="{tw}" w:equalWidth="1"/>'))


def _cfg_sec(sec):
    sec.page_width = Mm(210.0); sec.page_height = Mm(297.0)
    sec.left_margin = Mm(14.3); sec.right_margin = Mm(14.3)
    sec.top_margin = Mm(16.5); sec.bottom_margin = Mm(17.5)
    sec.header_distance = Mm(0); sec.footer_distance = Mm(0)


def build_docx(T: dict, P: dict, out_path: Path):
    d = docx.Document()
    cp = d.core_properties
    cp.author = ""; cp.last_modified_by = ""; cp.title = PAPER_TITLE
    cp.subject = "IEEE Conference Proceedings Double-Blind Manuscript"; cp.comments = ""; cp.keywords = ""

    s0 = d.sections[0]; _cfg_sec(s0); _set_cols(s0, 1)
    tp = d.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(20)
    tp.paragraph_format.line_spacing = Pt(27.0)
    r = tp.add_run(PAPER_TITLE)
    r.font.name = "Times New Roman"; r.font.size = Pt(24); r.bold = False; r.font.color.rgb = RGBColor(0, 0, 0)

    def cols(n: int):
        sc = d.add_section(WD_SECTION.CONTINUOUS); _cfg_sec(sc); _set_cols(sc, n, 5.0)

    def body(txt, sz=9.6, indent=3.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=1.4, before=0.0, bold=False, italic=False):
        p = d.add_paragraph(); p.alignment = align
        p.paragraph_format.first_line_indent = Mm(indent)
        p.paragraph_format.space_before = Pt(before); p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.line_spacing = Pt(sz * 1.14)
        _add_runs(p, txt, sz, bold, italic)

    def h1(roman, title):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(9); p.paragraph_format.space_after = Pt(3.5); p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{roman}.  {title}" if roman else title)
        r.font.name = "Times New Roman"; r.font.size = Pt(10); r.font.small_caps = True; r.font.color.rgb = RGBColor(0, 0, 0)

    def h2(letter, title):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(1.8); p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{letter}.  {title}")
        r.font.name = "Times New Roman"; r.font.size = Pt(10); r.italic = True; r.font.color.rgb = RGBColor(0, 0, 0)

    def tbl(roman, cap, hdrs, rows, note="", wide=True, fsz=6.3):
        if wide: cols(1)
        pn = d.add_paragraph(); pn.alignment = WD_ALIGN_PARAGRAPH.CENTER; pn.paragraph_format.space_before = Pt(5); pn.paragraph_format.space_after = Pt(0.4); pn.paragraph_format.keep_with_next = True
        rn = pn.add_run(f"TABLE {roman}"); rn.font.name = "Times New Roman"; rn.font.size = Pt(8); rn.font.color.rgb = RGBColor(0, 0, 0)
        pc = d.add_paragraph(); pc.alignment = WD_ALIGN_PARAGRAPH.CENTER; pc.paragraph_format.space_after = Pt(2.2); pc.paragraph_format.keep_with_next = True
        rc = pc.add_run(cap); rc.font.name = "Times New Roman"; rc.font.size = Pt(8); rc.font.small_caps = True; rc.font.color.rgb = RGBColor(0, 0, 0)
        tb = d.add_table(rows=1 + len(rows), cols=len(hdrs)); tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        tb._tbl.tblPr.append(parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:insideH w:val="single" w:sz="2" w:space="0" w:color="666666"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        ))
        for ci, h in enumerate(hdrs):
            cell = tb.rows[0].cells[ci]
            cell._tc.get_or_add_tcPr().append(parse_xml(
                f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders>'
            ))
            p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1.5); p.paragraph_format.space_after = Pt(1.5)
            _add_runs(p, h, fsz, base_bold=True)
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                p = tb.rows[ri + 1].cells[ci].paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(1.1); p.paragraph_format.space_after = Pt(1.1)
                _add_runs(p, str(val), fsz - 0.1)
        if note:
            np_ = d.add_paragraph(); np_.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            np_.paragraph_format.space_before = Pt(1.4); np_.paragraph_format.space_after = Pt(4.5)
            _add_runs(np_, note, 6.6, base_italic=True)
        if wide: cols(2)

    def fig(fname, w_mm, cap, wide=True):
        if wide: cols(1)
        fp = d.add_paragraph(); fp.alignment = WD_ALIGN_PARAGRAPH.CENTER; fp.paragraph_format.space_before = Pt(5); fp.paragraph_format.space_after = Pt(1.8)
        fp.add_run().add_picture(str(FIG / fname), width=Mm(w_mm))
        cp_ = d.add_paragraph(); cp_.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; cp_.paragraph_format.space_after = Pt(4.5)
        _add_runs(cp_, cap, 7.9)
        if wide: cols(2)

    cols(2)
    body(P["abstract"], sz=8.9, after=4.0, bold=True)
    body(P["keywords"], sz=8.9, after=5.2, bold=True, italic=True)

    h1("I", "Introduction")
    body(P["s1_p1"]); body(P["s1_p2"]); body(P["s1_p3"]); body(P["s1_p4"])

    h1("II", "Related Work")
    h2("A", "Literature Review")
    body(P["s2a_p1"]); body(P["s2a_p2"]); body(P["s2a_p3"]); body(P["s2a_p4"]); body(P["s2a_p5"])
    h2("B", "Related Research and Controlled Contribution")
    body(P["s2b_p1"]); body(P["s2b_p2"])

    h1("III", "Methodology")
    body(P["s3_intro"])
    h2("A", "Dataset, Segmentation, and Tasks")
    body(P["s3a_p1"]); body(P["s3a_p2"]); body(P["s3a_p3"])
    tbl("I", "Dataset and Experimental Configuration", *T["t1"], wide=False, fsz=6.5)
    tbl("II", "Number of Beats per Class (Verified Exact)", *T["t2"], wide=False, fsz=6.6)
    body(P["s3a_p4"]); body(P["s3a_figtext"])
    fig("fig1_workflow_pipeline.png", 160, "Fig. 1. Controlled ECG heartbeat classification workflow including end-to-end timed inference boundary.")
    fig("fig2_authentic_stft_waveforms.jpg", 148, "Fig. 2. Representative two-lead ECG waveforms and STFT log-magnitude spectrograms for N, S, and V beats.")
    fig("fig2_authentic_segmentation.png", 84, "Fig. 3. Two-lead ECG heartbeat segmentation around an annotated R-peak position n<sub>i</sub> (108 pre-R, 216 post-R = 600 ms).", wide=False)

    h2("B", "Models")
    body(P["s3b_p1"]); body(P["s3b_p2"]); body(P["s3b_p3"])
    tbl("III", "Models, Input Shapes, Complete Layer Dimensions, Complexity Units, and Training Hyperparameters", *T["t3"],
        note="All DL models trained with AdamW (lr = 10<sup>−3</sup>, weight decay = 10<sup>−4</sup>, bs = 128). Classical models used training-fitted median imputation and z-scaling.")

    h2("C", "Training and Evaluation")
    body(P["s3c_p1"]); body(P["s3c_p2"])
    body("Recall<sub><i>c</i></sub> = TP<sub><i>c</i></sub> / (TP<sub><i>c</i></sub> + FN<sub><i>c</i></sub>)        (1)", indent=0, align=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=2)
    body("F1<sub><i>c</i></sub> = 2 × (Precision<sub><i>c</i></sub> × Recall<sub><i>c</i></sub>) / (Precision<sub><i>c</i></sub> + Recall<sub><i>c</i></sub>)        (2)", indent=0, align=WD_ALIGN_PARAGRAPH.CENTER, before=1, after=2)
    body(P["s3c_eq_after"], indent=0)

    h2("D", "Computational Efficiency")
    body(P["s3d_p1"])
    body("<i>t</i><sub>beat</sub> = (<i>t</i><sub>test</sub> / <i>N</i><sub>test</sub>) × 1000        (3)", indent=0, align=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=2)
    body(P["s3d_eq_after"], indent=0); body(P["s3d_p2"])

    h1("IV", "Results and Discussion")
    body(P["s4_intro"])
    h2("A", "Binary Classification Analysis")
    tbl("IV", "Binary Classification Performance (N vs. S+V) on Held-Out DS2 (N = 41,889 Beats, Seed 42)", *T["t4"], fsz=6.0,
        note="*ROC-AUC and PR-AUC for MLP (re-fit Acc 81.65%) and 2D-CNN (score-logged float32 checkpoint, Acc 91.68%); other columns use the primary FP32 model with FP16-cached STFT inputs. “—” = no saved probability outputs.")
    body(P["s4a_p1"])
    fig("fig4a_binary_2dcnn_cm.png", 70, "Fig. 4. Binary confusion matrix for 2D-CNN (STFT) on DS2 (N = 41,889).", wide=False)
    body(P["s4a_p2"])
    fig("fig3_binary_performance.png", 158, "Fig. 5. Binary classification results across all seven models on DS2.")

    h2("B", "Three-Class Classification Analysis")
    tbl("V", "Three-Class Classification Performance (N / S / V) on Held-Out DS2 — Complete Per-Class Metrics (Seed 42)", *T["t5"], fsz=6.1,
        note="Supports: 36,872 N, 1,801 S, 3,216 V. Per-class entries are Precision / Recall / F1 (%). Primary checkpoint = seed-42 FP32 model with FP16-cached STFT inputs (30-epoch cap, patience 6); Table VI uses a distinct legacy float32 STFT schedule.")
    body(P["s4b_p1"])
    fig("fig5_three_class_metrics_heatmap.png", 158, "Fig. 6. Three-class results of all seven models and per-class precision, recall, and F1 heatmap.")
    fig("fig6_s_class_error_and_cm.png", 156, "Fig. 7. (a) Three-class confusion matrix of 2D-CNN (STFT). (b) Fate of all 1,801 true S-class beats across all seven models.")
    body(P["s4b_p2"])
    tbl("VI", "Multi-Seed Repeatability on DS2 — Legacy Float32 STFT (Seeds {42, 123, 2026}, Mean ± SD)", *T["t6"], fsz=6.0,
        note="Legacy float32 STFT repeat: 15-epoch cap, patience 4. Primary 3C MF1 56.17% and S recall 7.55% are +2.19 and +13.41 sample SD from the legacy means. Last column = 3-seed mean setup + fit + DS2 prediction seconds, identical to Table VIII. Heavy 1D models were not repeated (InceptionTime ~247 s/epoch; BiLSTM ~1,003 s/epoch; per-epoch profiles only).")
    body(P["s4b_p3"])
    tbl("VII", "Imbalance-Handling and Validation Threshold-Tuning Ablation on 2D-CNN (STFT) — DS2 (Seed 42, Float32)", *T["t7"], fsz=6.0)
    fig("fig_origrev_per_record_imbal.png", 158, "Fig. 8. (a) Per-record DS2 performance for 2D-CNN (STFT). (b) Imbalance & threshold-tuning ablation S-class F1.")
    body(P["s4b_p4"]); body(P["s4b_p5"])

    h2("C", "Computational Efficiency")
    tbl("VIII", "Model Size, MACs, Fit + DS2 Prediction Time, and End-to-End Single-Thread x86 CPU Latency (All Seven Models)", *T["t8"], fsz=5.6,
        note="Latency: Intel Xeon @ 2.60 GHz cloud VM, 1 thread; median (P95) ms/beat. FP32 = raw weight memory; Disk = saved artifact. *Fit + DS2 prediction seconds are 3-seed means, identical to Table VI. †N/L = total fit wall-clock not logged; ~247 s/epoch (InceptionTime) and ~1,003 s/epoch (BiLSTM) are separate per-epoch profiles. On-device results pending Section IV-E.")
    fig("fig_origrev_latency_7models.png", 160, "Fig. 9. Controlled single-thread x86 CPU end-to-end latency across all seven models and 5-stage STFT breakdown.")
    body(P["s4c_p1"]); body(P["s4c_p2"]); body(P["s4c_p3"])

    h2("D", "Performance–Efficiency Trade-Off and Limitations")
    fig("fig_origrev_pareto_7models.png", 160, "Fig. 10. Formal multi-objective Pareto trade-off plots across all seven models.")
    body(P["s4d_p1"]); body(P["s4d_p2"])

    h2("E", "On-Device Validation (ESP32-S3; Pending Raw COM6 Capture)")
    body(P["s4e_p1"])
    tbl("IX", "ESP32-S3 On-Device Validation — 2D-CNN First, Then MLP (No Values Imputed)", *T["t9"], fsz=5.5,
        note="Median (P95) ms/beat will be recomputed from raw COM6 logs at 240 MHz. Subset (20 beats/class, seed 20261210) checks are not full-DS2 performance. Power is not measured without an external meter.")
    body(P["s4e_p2"])

    h1("V", "Conclusion")
    body(P["s5_p1"]); body(P["s5_p2"])

    h1("", "References")
    for rf in REFS:
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Mm(5.0); p.paragraph_format.first_line_indent = Mm(-5.0)
        p.paragraph_format.space_after = Pt(1.5); p.paragraph_format.line_spacing = Pt(9.0)
        _add_runs(p, rf, 7.9)

    d.save(str(out_path))


def _tex_esc(s: str, convert_cites: bool = True) -> str:
    s = s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ").replace("<br/>", " ")
    s = re.sub(r"<b>(.*?)</b>", r"\\textbf{\1}", s)
    s = re.sub(r"<i>(.*?)</i>", r"\\textit{\1}", s)
    s = re.sub(r"<sub>(.*?)</sub>", r"$_{\\mathrm{\1}}$", s)
    s = re.sub(r"<sup>(.*?)</sup>", r"$^{\\mathrm{\1}}$", s)
    s = s.replace("%", "\\%").replace("&", "\\&").replace("_", "\\_")
    s = s.replace("$\\_{\\", "$_{\\")
    if convert_cites:
        def _rr(m):
            a, b = int(m.group(1)), int(m.group(2))
            if 1 <= a <= b <= len(REFS):
                return "\\cite{" + ",".join(f"b{k}" for k in range(a, b + 1)) + "}"
            return m.group(0)
        s = re.sub(r"\[(\d+)\][–-]\[(\d+)\]", _rr, s)
        s = re.sub(r"\[(\d+)\](?:,\s*\[(\d+)\])+", lambda m: "\\cite{" + ",".join(f"b{n}" for n in re.findall(r"\d+", m.group(0))) + "}", s)
        s = re.sub(r"\[(\d{1,2})\](?![:\]])", lambda m: f"\\cite{{b{m.group(1)}}}" if 1 <= int(m.group(1)) <= len(REFS) else m.group(0), s)
    rep = {
        "±": "$\\pm$", "×": "$\\times$", "Δ": "$\\Delta$", "→": "$\\rightarrow$",
        "≤": "$\\leq$", "≥": "$\\geq$", "−": "$-$", "—": "---", "–": "--",
        "“": "``", "”": "''", "’": "'", "τ": "$\\tau$", "α": "$\\alpha$",
        "γ": "$\\gamma$", "σ": "$\\sigma$", "√": "$\\sqrt{}$", "†": "$\\dagger$",
        "‡": "$\\ddagger$", "∑": "$\\sum$", "…": "\\ldots{}",
    }
    for k, v in rep.items():
        s = s.replace(k, v)
    return s


def build_tex(T: dict, P: dict, out_path: Path):
    def tex_tbl(label, cap, hdrs, rows, spec, note="", star=True):
        env = "table*" if star else "table"
        lines = [
            f"\\begin{{{env}}}[!t]", "\\centering",
            f"\\caption{{{_tex_esc(cap, False)}}}", f"\\label{{{label}}}",
            "\\scriptsize", "\\setlength{\\tabcolsep}{2.8pt}",
            f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
            " & ".join(f"\\textbf{{{_tex_esc(h, False)}}}" for h in hdrs) + " \\\\",
            "\\midrule",
        ]
        for r in rows:
            lines.append(" & ".join(_tex_esc(str(v)) for v in r) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        if note:
            lines.append(f"\\par\\vspace{{2pt}}\\footnotesize\\textit{{{_tex_esc(note, False)}}}")
        lines.append(f"\\end{{{env}}}\n")
        return "\n".join(lines)

    abs_clean = re.sub(r"^<i>Abstract</i>—", "", P["abstract"])
    kw_clean = re.sub(r"^Keywords—", "", P["keywords"])
    parts = [
        "% Official IEEE Conference Proceedings LaTeX Source (IEEEtran.cls)",
        "% Surgical revision of 02J41Q8G preserving structure; retitled per Step 5(c).",
        "\\documentclass[conference,a4paper]{IEEEtran}",
        "\\IEEEoverridecommandlockouts",
        "\\usepackage{cite,amsmath,amssymb,amsfonts,graphicx,booktabs,textcomp}",
        "\\begin{document}",
        f"\\title{{{PAPER_TITLE}}}",
        "% Blank double-blind author block (uncomment template below for camera-ready):",
        "\\author{\\IEEEauthorblockN{\\phantom{Anonymous}}\\IEEEauthorblockA{\\phantom{Affiliation}}}",
        "% \\author{\\IEEEauthorblockN{1\\textsuperscript{st} Given Name Surname}",
        "% \\IEEEauthorblockA{\\textit{Dept.}, \\textit{Institution}, City, Country \\\\ email@example.com}}",
        "\\maketitle",
        "\\begin{abstract}", _tex_esc(abs_clean), "\\end{abstract}",
        "\\begin{IEEEkeywords}", _tex_esc(kw_clean, False), "\\end{IEEEkeywords}\n",

        "\\section{Introduction}",
        _tex_esc(P["s1_p1"]) + "\n", _tex_esc(P["s1_p2"]) + "\n", _tex_esc(P["s1_p3"]) + "\n", _tex_esc(P["s1_p4"]) + "\n",

        "\\section{Related Work}",
        "\\subsection{Literature Review}",
        _tex_esc(P["s2a_p1"]) + "\n", _tex_esc(P["s2a_p2"]) + "\n", _tex_esc(P["s2a_p3"]) + "\n",
        _tex_esc(P["s2a_p4"]) + "\n", _tex_esc(P["s2a_p5"]) + "\n",
        "\\subsection{Related Research and Controlled Contribution}",
        _tex_esc(P["s2b_p1"]) + "\n", _tex_esc(P["s2b_p2"]) + "\n",

        "\\section{Methodology}",
        _tex_esc(P["s3_intro"]) + "\n",
        "\\subsection{Dataset, Segmentation, and Tasks}",
        _tex_esc(P["s3a_p1"]) + "\n", _tex_esc(P["s3a_p2"]) + "\n", _tex_esc(P["s3a_p3"]) + "\n",
        tex_tbl("tab:cfg", "Dataset and Experimental Configuration", *T["t1"], "ll", star=False),
        tex_tbl("tab:counts", "Number of Beats per Class (Verified Exact)", *T["t2"], "lrrrr", star=False),
        _tex_esc(P["s3a_p4"]) + "\n", _tex_esc(P["s3a_figtext"]) + "\n",
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.88\\textwidth]{figures/fig1_workflow_pipeline.png}\\caption{Controlled ECG heartbeat classification workflow including end-to-end timed inference boundary.}\\label{fig:wf}\\end{figure*}\n",
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.80\\textwidth]{figures/fig2_authentic_stft_waveforms.jpg}\\caption{Representative two-lead ECG waveforms and STFT spectrograms for N, S, and V beats.}\\label{fig:stft}\\end{figure*}\n",
        "\\begin{figure}[!t]\\centering\\includegraphics[width=0.95\\columnwidth]{figures/fig2_authentic_segmentation.png}\\caption{Two-lead ECG heartbeat segmentation around annotated R-peak position $n_i$ (108 pre-R, 216 post-R = 600 ms).}\\label{fig:seg}\\end{figure}\n",

        "\\subsection{Models}",
        _tex_esc(P["s3b_p1"]) + "\n", _tex_esc(P["s3b_p2"]) + "\n", _tex_esc(P["s3b_p3"]) + "\n",
        tex_tbl("tab:models", "Models, Input Shapes, Complete Layer Dimensions, Complexity Units, and Training Hyperparameters", *T["t3"], "lclcl"),

        "\\subsection{Training and Evaluation}",
        _tex_esc(P["s3c_p1"]) + "\n", _tex_esc(P["s3c_p2"]),
        "\\begin{equation}\\mathrm{Recall}_c = \\frac{\\mathrm{TP}_c}{\\mathrm{TP}_c + \\mathrm{FN}_c}\\end{equation}",
        "\\begin{equation}\\mathrm{F1}_c = 2\\,\\frac{\\mathrm{Precision}_c \\times \\mathrm{Recall}_c}{\\mathrm{Precision}_c + \\mathrm{Recall}_c}\\end{equation}",
        "\\noindent " + _tex_esc(P["s3c_eq_after"]) + "\n",

        "\\subsection{Computational Efficiency}",
        _tex_esc(P["s3d_p1"]),
        "\\begin{equation}t_{\\mathrm{beat}} = \\frac{t_{\\mathrm{test}}}{N_{\\mathrm{test}}} \\times 1000\\end{equation}",
        "\\noindent " + _tex_esc(P["s3d_eq_after"]) + "\n", _tex_esc(P["s3d_p2"]) + "\n",

        "\\section{Results and Discussion}",
        _tex_esc(P["s4_intro"]) + "\n",
        "\\subsection{Binary Classification Analysis}",
        tex_tbl("tab:bin", "Binary Classification Performance (N vs. S+V) on Held-Out DS2 (N = 41,889 Beats, Seed 42)", *T["t4"], "lcccccccccc",
                note="*ROC-AUC/PR-AUC for MLP and 2D-CNN from score-logged float32 runs (2D-CNN Acc 91.68%); other columns use the primary FP32 model with FP16-cached STFT inputs. --- = no saved probability outputs."),
        _tex_esc(P["s4a_p1"]) + "\n",
        "\\begin{figure}[!t]\\centering\\includegraphics[width=0.80\\columnwidth]{figures/fig4a_binary_2dcnn_cm.png}\\caption{Binary confusion matrix for 2D-CNN (STFT) on DS2 (N = 41,889).}\\label{fig:bincm}\\end{figure}\n",
        _tex_esc(P["s4a_p2"]) + "\n",
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.86\\textwidth]{figures/fig3_binary_performance.png}\\caption{Binary classification results across all seven models on DS2.}\\label{fig:binbar}\\end{figure*}\n",

        "\\subsection{Three-Class Classification Analysis}",
        tex_tbl("tab:3c", "Three-Class Classification Performance (N / S / V) on Held-Out DS2 --- Complete Per-Class Metrics (Seed 42)", *T["t5"], "lccccccc",
                note="Supports: 36,872 N, 1,801 S, 3,216 V. Primary checkpoint = seed-42 FP32 model with FP16-cached STFT inputs (30-epoch cap, patience 6); Table VI uses a distinct legacy float32 STFT schedule."),
        _tex_esc(P["s4b_p1"]) + "\n",
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.86\\textwidth]{figures/fig5_three_class_metrics_heatmap.png}\\caption{Three-class results of all seven models and per-class precision, recall, and F1 heatmap.}\\label{fig:3cheat}\\end{figure*}\n",
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.85\\textwidth]{figures/fig6_s_class_error_and_cm.png}\\caption{(a) Three-class confusion matrix of 2D-CNN (STFT). (b) Fate of all 1,801 true S-class beats across all seven models.}\\label{fig:3ccm}\\end{figure*}\n",
        _tex_esc(P["s4b_p2"]) + "\n",
        tex_tbl("tab:mseed", "Multi-Seed Repeatability on DS2 --- Legacy Float32 STFT (Seeds {42, 123, 2026}, Mean +/- SD)", *T["t6"], "lcccccccr",
                note="Legacy float32 STFT: 15-epoch cap, patience 4. Primary 3C MF1 56.17% and S recall 7.55% are +2.19 and +13.41 sample SD from legacy means. Last column = 3-seed mean setup + fit + DS2 prediction seconds, identical to Table VIII. Heavy models were not repeated; per-epoch profiles are not total training times."),
        _tex_esc(P["s4b_p3"]) + "\n",
        tex_tbl("tab:imbal", "Imbalance-Handling and Validation Threshold-Tuning Ablation on 2D-CNN (STFT) --- DS2 (Seed 42, Float32)", *T["t7"], "lcccccr"),
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.86\\textwidth]{figures/fig_origrev_per_record_imbal.png}\\caption{(a) Per-record DS2 performance for 2D-CNN (STFT). (b) Imbalance and threshold-tuning ablation S-class F1.}\\label{fig:imbal}\\end{figure*}\n",
        _tex_esc(P["s4b_p4"]) + "\n", _tex_esc(P["s4b_p5"]) + "\n",

        "\\subsection{Computational Efficiency}",
        tex_tbl("tab:eff", "Model Size, MACs, Fit + DS2 Prediction Time, and End-to-End Single-Thread x86 CPU Latency (All Seven Models)", *T["t8"], "lcccccrr crc".replace(" ", ""),
                note="Latency: Intel Xeon @ 2.60 GHz cloud VM, 1 thread; median (P95) ms/beat. FP32 = raw weight memory; Disk = saved artifact. *Fit + DS2 prediction seconds are 3-seed means, identical to Table VI. N/L = total fit wall-clock not logged; ~247 s/epoch (InceptionTime) and ~1,003 s/epoch (BiLSTM) are separate per-epoch profiles. On-device results pending Section IV-E."),
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.88\\textwidth]{figures/fig_origrev_latency_7models.png}\\caption{Controlled single-thread x86 CPU end-to-end latency across all seven models and 5-stage STFT breakdown.}\\label{fig:lat}\\end{figure*}\n",
        _tex_esc(P["s4c_p1"]) + "\n", _tex_esc(P["s4c_p2"]) + "\n", _tex_esc(P["s4c_p3"]) + "\n",

        "\\subsection{Performance--Efficiency Trade-Off and Limitations}",
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.88\\textwidth]{figures/fig_origrev_pareto_7models.png}\\caption{Formal multi-objective Pareto trade-off plots across all seven models.}\\label{fig:pareto}\\end{figure*}\n",
        _tex_esc(P["s4d_p1"]) + "\n", _tex_esc(P["s4d_p2"]) + "\n",

        "\\subsection{On-Device Validation (ESP32-S3; Pending Raw COM6 Capture)}",
        _tex_esc(P["s4e_p1"]) + "\n",
        tex_tbl("tab:esp32", "ESP32-S3 On-Device Validation --- 2D-CNN First, Then MLP (No Values Imputed)", *T["t9"], "lccccccc",
                note="Median (P95) ms/beat will be recomputed from raw COM6 logs at 240 MHz. Subset checks are not full-DS2 performance. Power is not measured without an external meter."),
        _tex_esc(P["s4e_p2"]) + "\n",

        "\\section{Conclusion}",
        _tex_esc(P["s5_p1"]) + "\n", _tex_esc(P["s5_p2"]) + "\n",

        f"\\begin{{thebibliography}}{{{len(REFS)}}}",
    ]
    for i, rf in enumerate(REFS, 1):
        body_r = re.sub(r"^\[\d+\]\s*", "", rf)
        parts.append(f"\\bibitem{{b{i}}} {_tex_esc(body_r, False)}")
    parts += ["\\end{thebibliography}", "\\end{document}"]
    out_path.write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    T = load_tables()
    P = get_prose()
    pdf_p = OUT_DIR / "conference_paper_esp32_revised.pdf"
    docx_p = OUT_DIR / "conference_paper_esp32_revised.docx"
    tex_p = OUT_DIR / "conference_paper_esp32_revised.tex"
    npages = build_pdf(T, P, pdf_p)
    build_docx(T, P, docx_p)
    build_tex(T, P, tex_p)
    print(f"Built ESP32 IEEE PDF:  {pdf_p} ({pdf_p.stat().st_size/1024:.1f} KB, {npages} pages)")
    print(f"Built ESP32 IEEE DOCX: {docx_p} ({docx_p.stat().st_size/1024:.1f} KB)")
    print(f"Built ESP32 IEEE TEX:  {tex_p} ({tex_p.stat().st_size/1024:.1f} KB)")
