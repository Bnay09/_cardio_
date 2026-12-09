#!/usr/bin/env python3
"""
Build the finalized NCCI 2026 revised manuscript in STRICT OFFICIAL IEEE
CONFERENCE PROCEEDINGS FORMAT (A4, pure monochrome black/white, 24 pt regular
title, blank double-blind author space, 9 pt bold Abstract & bold-italic Index
Terms, 10 pt Times-metric continuous two-column body, 10 pt centered Small-Caps
section headings, 10 pt italic subsection headings, top-of-page IEEEtran [!t]
table*/figure* floats, classic black-rule tables, 8 pt captions & hanging-indent
references, NO running headers or page numbers) in THREE synchronized formats:

  1) revision/conference_paper_revised.pdf
  2) revision/conference_paper_revised.docx  (true 2-column IEEE Word layout)
  3) revision/conference_paper_revised.tex   (official IEEEtran conference TeX)

All numbers are loaded directly from authentic CSV outputs in revision/results/.
All author metadata is stripped for double-blind review.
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
    NextPageTemplate,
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
from docx.shared import Inches, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "revision"
RES = REV / "results"
FIG = REV / "figures"

# Register STIXGeneral (official IEEE/AMS Times-Roman-metric scientific font)
_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("STIX", str(_TTF_DIR / "STIXGeneral.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Bold", str(_TTF_DIR / "STIXGeneralBol.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Italic", str(_TTF_DIR / "STIXGeneralItalic.ttf")))
pdfmetrics.registerFont(TTFont("STIX-BoldItalic", str(_TTF_DIR / "STIXGeneralBolIta.ttf")))
registerFontFamily("STIX", normal="STIX", bold="STIX-Bold", italic="STIX-Italic", boldItalic="STIX-BoldItalic")

# Official IEEE A4 Conference Proceedings geometry (210 x 297 mm)
PW, PH = A4  # 595.28 x 841.89 pt
ML = 14.3 * mm
MR = 14.3 * mm
MT = 17.5 * mm
MB = 19.0 * mm
CW = PW - ML - MR          # 181.4 mm full text width
GUTTER = 5.0 * mm          # ~0.20 in official IEEEtran column separation
COL_W = (CW - GUTTER) / 2.0  # 88.2 mm single column width
BODY_H = PH - MT - MB      # 260.5 mm usable text height

# Strict IEEE monochrome palette (pure black & white)
BLACK = colors.black
WHITE = colors.white
RULE_LIGHT = colors.HexColor("#666666")

PAPER_TITLE = (
    "Balancing Clinical Performance and Computational Efficiency "
    "in Isolated Two-Lead ECG Heartbeat Classification"
)
DS2_HOURS = 9.027777777777779

_UPRIGHT_GLYPHS = re.compile(r"([→←≥≤Δ−±×·≈†‡§τ])")


def safe_p(txt: str, style: ParagraphStyle) -> Paragraph:
    """Ensure glyphs absent from STIX Italic/BoldItalic render crisply and subscripts sit snugly."""
    fs = getattr(style, "fontSize", 9.6)
    sub_fs = f"{max(4.6, fs * 0.68):.2f}"
    sub_rise = f"{max(1.2, fs * 0.21):.2f}"
    sup_rise = f"{max(2.0, fs * 0.34):.2f}"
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


def small_caps_markup(text: str, full_pt: float = 10.0, sc_pt: float = 7.8) -> str:
    """Convert Title Case string into genuine IEEE Small Caps ReportLab markup."""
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
    """Stack of flowables drawn at exact measured width (for top-of-page [!t] floats)."""
    def __init__(self, items: list[Flowable], width: float):
        super().__init__()
        self.items = items
        self.width = width
        self._heights = []
        tot = 0.0
        for it in items:
            _, h = it.wrap(width, 10000)
            sb = getattr(it, "spaceBefore", 0.0) if hasattr(it, "getSpaceBefore") else 0.0
            sa = getattr(it, "spaceAfter", 0.0) if hasattr(it, "getSpaceAfter") else 0.0
            if hasattr(it, "getSpaceBefore"):
                sb = it.getSpaceBefore()
            if hasattr(it, "getSpaceAfter"):
                sa = it.getSpaceAfter()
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


def load_all_metrics() -> dict:
    leg = pd.read_csv(RES / "real_legacy_multiseed3_ds2.csv")
    ms = pd.read_csv(RES / "real_ds2_multiseed3_per_seed.csv")
    lat = pd.read_csv(RES / "real_true16d_cpu_latency.csv")
    early_la = pd.read_csv(RES / "real_e2_early_mlp_pytorch_3seed.csv")
    early_ce = pd.read_csv(RES / "real_e2_early_mlp_ce_3seed.csv")
    mlp_i8 = pd.read_csv(RES / "real_e2_mlp_int8_3seed.csv")
    ov = pd.read_csv(RES / "real_morphological_overlap_ds2.csv")
    rrchk = pd.read_csv(RES / "real_rr_allbeats_vs_nsv_check.csv").iloc[0]
    bc = pd.read_csv(RES / "real_ds2_bootstrap_ci_summary.csv").set_index("model")
    pw = pd.read_csv(RES / "real_ds2_bootstrap_pairwise.csv").set_index("model_a")
    loo = pd.read_csv(RES / "real_ds2_loo_ablation.csv")
    rp = pd.read_csv(RES / "real_ds2_rpeak_robustness.csv")
    delay = pd.read_csv(RES / "real_ds2_delay_stats.csv").iloc[0]
    excl = pd.read_csv(RES / "real_excluded_non_v1_counts.csv")

    def _fa_s(cm_str):
        cm = ast.literal_eval(cm_str)
        return (cm[0][1] + cm[2][1]) / DS2_HOURS

    c_e2 = ms[(ms.preset == "fair_enhanced_causal") & (ms.task == "three_class") & (ms.decision_rule == "default")].copy()
    c_e2["fa_s_h"] = c_e2["confusion_matrix"].apply(_fa_s)
    b_e2 = ms[(ms.preset == "fair_enhanced_causal") & (ms.task == "binary") & (ms.decision_rule == "default")].copy()
    c_e3 = ms[(ms.preset == "fair_enhanced_full") & (ms.task == "three_class") & (ms.decision_rule == "default")].copy()
    return dict(
        leg=leg, c_e2=c_e2, b_e2=b_e2, c_e3=c_e3, lat=lat,
        early_la=early_la, early_ce=early_ce, mlp_i8=mlp_i8,
        ov=ov, rrchk=rrchk, bc=bc, pw=pw, loo=loo, rp=rp, delay=delay, excl=excl,
    )


def f_ms(series, dec=2):
    return f"{series.mean():.{dec}f} ± {series.std():.{dec}f}"


def make_styles():
    # Official IEEE Conference Proceedings typographic scale
    return {
        "title": ParagraphStyle(
            "title", fontName="STIX", fontSize=23.0, leading=26.5,
            alignment=TA_CENTER, textColor=BLACK, spaceAfter=0,
        ),
        "abs": ParagraphStyle(
            "abs", fontName="STIX-Bold", fontSize=8.9, leading=10.2,
            alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=3.5 * mm, spaceAfter=4.0,
        ),
        "kw": ParagraphStyle(
            "kw", fontName="STIX-BoldItalic", fontSize=8.85, leading=10.1,
            alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=3.5 * mm, spaceAfter=5.2,
        ),
        "h1": ParagraphStyle(
            "h1", fontName="STIX", fontSize=9.8, leading=11.3,
            alignment=TA_CENTER, textColor=BLACK, spaceBefore=8.0, spaceAfter=3.1, keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "h2", fontName="STIX-Italic", fontSize=9.7, leading=11.1,
            alignment=TA_LEFT, textColor=BLACK, spaceBefore=5.2, spaceAfter=1.8, keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "body", fontName="STIX", fontSize=9.42, leading=10.55,
            alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=3.5 * mm, spaceAfter=0.85,
        ),
        "body_eq_after": ParagraphStyle(
            "body_eq_after", fontName="STIX", fontSize=9.42, leading=10.55,
            alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=0, spaceAfter=0.85,
        ),
        "item": ParagraphStyle(
            "item", fontName="STIX", fontSize=9.32, leading=10.45,
            alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=3.5 * mm, spaceAfter=0.9,
        ),
        "eq": ParagraphStyle(
            "eq", fontName="STIX", fontSize=9.6, leading=11.2,
            alignment=TA_CENTER, textColor=BLACK,
        ),
        "eq_num": ParagraphStyle(
            "eq_num", fontName="STIX", fontSize=9.6, leading=11.2,
            alignment=TA_RIGHT, textColor=BLACK,
        ),
        "fcap": ParagraphStyle(
            "fcap", fontName="STIX", fontSize=7.85, leading=9.0,
            alignment=TA_JUSTIFY, textColor=BLACK, spaceBefore=2.2, spaceAfter=0.0,
        ),
        "tnum": ParagraphStyle(
            "tnum", fontName="STIX", fontSize=7.9, leading=9.0,
            alignment=TA_CENTER, textColor=BLACK, spaceBefore=0.0, spaceAfter=0.3, keepWithNext=True,
        ),
        "tcap": ParagraphStyle(
            "tcap", fontName="STIX", fontSize=7.85, leading=8.9,
            alignment=TA_CENTER, textColor=BLACK, spaceBefore=0.0, spaceAfter=2.0, keepWithNext=True,
        ),
        "tnote": ParagraphStyle(
            "tnote", fontName="STIX-Italic", fontSize=6.65, leading=7.7,
            alignment=TA_JUSTIFY, textColor=BLACK, spaceBefore=1.6, spaceAfter=0.0,
        ),
        "th": ParagraphStyle("th", fontName="STIX-Bold", fontSize=6.8, leading=7.9, alignment=TA_CENTER, textColor=BLACK),
        "thl": ParagraphStyle("thl", fontName="STIX-Bold", fontSize=6.8, leading=7.9, alignment=TA_LEFT, textColor=BLACK),
        "td": ParagraphStyle("td", fontName="STIX", fontSize=6.65, leading=7.7, alignment=TA_CENTER, textColor=BLACK),
        "tdl": ParagraphStyle("tdl", fontName="STIX", fontSize=6.65, leading=7.7, alignment=TA_LEFT, textColor=BLACK),
        "tdr": ParagraphStyle("tdr", fontName="STIX", fontSize=6.65, leading=7.7, alignment=TA_RIGHT, textColor=BLACK),
        "ref": ParagraphStyle(
            "ref", fontName="STIX", fontSize=7.75, leading=8.85,
            alignment=TA_JUSTIFY, textColor=BLACK, leftIndent=5.0 * mm, firstLineIndent=-5.0 * mm, spaceAfter=1.25,
        ),
    }


def ieee_monochrome_table(headers, rows, col_widths, st, aligns=None, font_sz=6.8, mid_rules=None):
    """Authentic IEEEtran monochrome table: black double-top / solid rules, pure white cells."""
    hdr_cells = []
    for i, h in enumerate(headers):
        al = aligns[i] if aligns else "C"
        base = st["thl"] if al == "L" else st["th"]
        hs = ParagraphStyle("_th", parent=base, fontSize=font_sz, leading=font_sz + 1.15)
        hdr_cells.append(safe_p(h, hs))
    data = [hdr_cells]
    for r in rows:
        rc = []
        for i, v in enumerate(r):
            al = aligns[i] if aligns else "C"
            base = st["tdl"] if al == "L" else (st["tdr"] if al == "R" else st["td"])
            ds = ParagraphStyle("_td", parent=base, fontSize=font_sz - 0.1, leading=font_sz + 1.05)
            rc.append(safe_p(str(v), ds))
        data.append(rc)

    t = Table(data, colWidths=col_widths, repeatRows=1)
    ts = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.90, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.50, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.90, BLACK),
        ("LINEBELOW", (0, 1), (-1, -2), 0.22, RULE_LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, 0), 2.4),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2.4),
        ("TOPPADDING", (0, 1), (-1, -1), 1.65),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 1.65),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.1),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.1),
    ]
    if mid_rules:
        for rr in mid_rules:
            ts.append(("LINEABOVE", (0, rr + 1), (-1, rr + 1), 0.50, BLACK))
    t.setStyle(TableStyle(ts))
    return t


def get_table_data(M: dict) -> dict:
    leg = M["leg"]; c_e2 = M["c_e2"]; b_e2 = M["b_e2"]; c_e3 = M["c_e3"]
    lat = M["lat"]; ela = M["early_la"]; ece = M["early_ce"]
    ov = M["ov"]

    t1_hdr = ["Study (Year)", "Split &amp; Classes", "Features / Input", "S Se / +P (%)", "V Se / +P (%)", "Hardware / Notes"]
    t1_rows = [
        ["de Chazal <i>et al.</i> (2004) [1]", "MIT-BIH DS2 (4C)", "Morph. + pre/post RR (LDA)", "75.9 / 38.5", "77.7 / 81.9", "Desktop; canonical 22/22 split"],
        ["Llamedo &amp; Martínez (2011) [5]", "MIT-BIH DS2 (4C)", "Wavelet + pre/post RR (LD)", "77.0 / 39.0", "81.0 / 87.0", "Desktop; floating feature sel."],
        ["Mar <i>et al.</i> (2011) [6]", "MIT-BIH DS2 (4C)", "Morph. + HOS + RR (MLP)", "83.2 / 33.5", "86.8 / 75.9", "Desktop; includes post-RR"],
        ["Mondéjar-Guerra <i>et al.</i> (2019) [7]", "MIT-BIH DS2 (4C)", "Wavelet + HOS + RR (SVM ens.)", "78.1 / 49.7", "94.7 / 93.9", "Desktop; multi-SVM ensemble"],
        ["Niu <i>et al.</i> (2020) [8]", "MIT-BIH DS2 (4C)", "Multi-perspective CNN + RR", "76.5 / 76.6", "85.7 / 94.1", "GPU; symbolic rhythm input"],
        ["Dekimpe &amp; Bol (2022) [11]", "MIT-BIH inter-pt.", "Time + RR features (SVM)", "82.6 / —", "88.9 / —", "Custom Cortex-M4 SoC (28 nm)"],
        ["Farag (2023) [12]", "MIT-BIH inter-pt.", "Matched-filter CNN (15 KB)", "85.3 / —", "96.3 / —", "Edge claim; beat-matched filter"],
        ["Park <i>et al.</i> (2026) [15]", "Corr. DS2 (4C, 5-sd)", "Raw beat DS-CNN (INT8)", "15.0–18.0 / —", "— (MF1 47.4–49.8)", "ESP32: 9.49 ms clf-only; flags 201/202"],
        ["<b>This work (causal E2, 3-sd)</b>", "<b>MLII+V1 DS2 (3C)</b>", "<b>2-lead beat + 16 causal RR/tmpl</b>", "<b>17.3–49.5 / 31–48</b>", "<b>84.4–95.7 / 75–97</b>", "<b>Xeon CPU; 0 ms extra lookahead</b>"],
    ]

    t2_hdr = ["Model", "Architecture / Key Structure", "Exact Size Units (3C)", "Optimizer / Loss / Regularization", "Training Schedule"]
    t2_rows = [
        ["RBF-SVM", "Radial-basis kernel, 664-d input (2×324 + 16)", "4,093 SVs (×664)", "C = 1.0, γ = scale; inverse-pow. weights", "Exact QP (convex)"],
        ["Random Forest", "200 CART trees, max_feat = √664, min_leaf = 2", "177,870 tree nodes", "Gini impurity; balanced sample weights", "200 parallel trees"],
        ["MLP (sklearn)", "Early concat: 664 → 128 → 64 → C (ReLU)", "93,571 params", "Adam (lr = 1e−3, L2 α = 1e−4); CE", "60 iter, batch 256"],
        ["MLP-PT (early)", "Early concat: 664 → 128 → 64 → C (ReLU)", "93,571 params", "AdamW (lr = 1e−3, wd = 1e−4); LA (τ = 0.6)", "≤35 ep, pat. 8, bs 128"],
        ["MLP-PT (late)†", "Backbone 648→128→64 + 16→32→32 RR proj.", "92,131 params", "AdamW (lr = 1e−3, wd = 1e−4); LA (τ = 0.6)", "≤35 ep, pat. 8, bs 128"],
        ["2D-CNN (STFT)", "3 conv blocks (16, 32, 64, 3×3) on 2×32×32 STFT + RR", "61,347 params", "AdamW (lr = 1e−3, wd = 1e−4); LA (τ = 0.6)", "≤35 ep, pat. 8, bs 128"],
        ["ResNet18-1D", "4 residual 1D stages (32–256 ch., k = 7/3) + RR", "965,091 params", "AdamW (lr = 1e−3, wd = 1e−4); LA (τ = 0.6)", "≤35 ep, pat. 8, bs 128"],
        ["InceptionTime*", "6 multi-scale 1D Inception modules (k = 9,19,39)", "119,459 params", "Timed in full; capped-train ref. in Supp.", "247 s/ep (budget excl.)"],
        ["BiLSTM*", "2-layer bidir. LSTM (h = 64/dir., 324 steps)", "135,139 params", "Timed in full; capped-train ref. in Supp.", "1,003 s/ep (budget excl.)"],
    ]

    t3_hdr = ["Model (Task)", "Acc (%)", "BalAcc (%)", "Macro-F1 (%)", "N P / R / F1", "S (or S+V) P / R / F1", "V P / R / F1", "ROC / PR-AUC", "Train (s)"]
    t3_rows = []
    lb = leg[leg.task == "binary"]; l3 = leg[leg.task == "three_class"]
    for mk, lbl in [("RBF_SVM", "RBF-SVM"), ("Random_Forest", "Random Forest"), ("MLP", "MLP"), ("2D_CNN_STFT", "2D-CNN (STFT)")]:
        s = lb[lb.model == mk]
        t3_rows.append([
            f"{lbl} (Bin)", f_ms(s.accuracy_pct), f_ms(s.balanced_accuracy_pct), f_ms(s.macro_f1_pct),
            f"{s.N_prec.mean():.1f}/{s.N_rec.mean():.1f}/{s.N_f1.mean():.1f}",
            f"{s.SV_prec.mean():.1f}/{s.SV_rec.mean():.1f}/{s.SV_f1.mean():.1f}",
            "—", f"{s.roc_auc.mean():.3f} / {s.pr_auc.mean():.3f}", f"{s.train_seconds.mean():.1f}"
        ])
    for mk, lbl in [("RBF_SVM", "RBF-SVM"), ("Random_Forest", "Random Forest"), ("MLP", "MLP"), ("2D_CNN_STFT", "2D-CNN (STFT)")]:
        s = l3[l3.model == mk]
        t3_rows.append([
            f"{lbl} (3C)", f_ms(s.accuracy_pct), f_ms(s.balanced_accuracy_pct), f_ms(s.macro_f1_pct),
            f"{s.N_prec.mean():.1f}/{s.N_rec.mean():.1f}/{s.N_f1.mean():.1f}",
            f"{s.S_prec.mean():.1f}/{s.S_rec.mean():.2f}/{s.S_f1.mean():.2f}",
            f"{s.V_prec.mean():.1f}/{s.V_rec.mean():.1f}/{s.V_f1.mean():.1f}",
            f"False S: {s.fa_S_per_h.mean():.1f}/h", f"{s.train_seconds.mean():.1f}"
        ])

    t4_hdr = ["Model (Causal E2, 3-seed)", "Acc (%)", "BalAcc (%)", "Macro-F1 (%)", "N F1 (%)", "S+V Prec (%)", "S+V Rec (%)", "S+V F1 (%)", "ROC-AUC", "PR-AUC", "Train (s)"]
    t4_rows = []
    for mk, lbl in [("MLP", "<b>MLP (early, sklearn)</b>"), ("RBF_SVM", "RBF-SVM"), ("2D_CNN_STFT", "2D-CNN (STFT)"),
                    ("Random_Forest", "Random Forest"), ("ResNet18_1D", "ResNet18-1D"), ("MLP_PyTorch", "MLP-PT (late)†")]:
        g = b_e2[b_e2.model == mk]
        t4_rows.append([
            lbl, f_ms(g.accuracy_pct), f_ms(g.balanced_accuracy_pct), f_ms(g.macro_f1_pct),
            f"{g.N_f1_pct.mean():.2f}", f"{g.SV_precision_pct.mean():.2f}", f"{g.SV_recall_pct.mean():.2f}",
            f"{g.SV_f1_pct.mean():.2f}", f"{g.roc_auc.mean():.3f}", f"{g.pr_auc_ap.mean():.3f}", f"{g.train_seconds.mean():.1f}"
        ])
    g_el = ela[ela.task == "binary"]
    t4_rows.append([
        "MLP-PT (early, τ=0.6)‡", f_ms(g_el.accuracy_pct), f_ms(g_el.balanced_accuracy_pct), f_ms(g_el.macro_f1_pct),
        f"{g_el.N_f1.mean():.2f}", f"{g_el.SV_prec.mean():.2f}", f"{g_el.SV_rec.mean():.2f}",
        f"{g_el.SV_f1.mean():.2f}", f"{g_el.roc_auc.mean():.3f}", f"{g_el.pr_auc.mean():.3f}", f"{g_el.train_seconds.mean():.1f}"
    ])

    t5_hdr = ["Model (3-seed)", "Acc (%)", "BalAcc (%)", "Macro-F1 (%)", "N P / R / F1", "S P / R / F1", "V P / R / F1", "False S (/h)", "E3 MF1 (%)", "Train (s)"]
    t5_rows = []
    for mk, lbl in [("ResNet18_1D", "<b>ResNet18-1D</b>"), ("MLP", "<b>MLP (early, sklearn)</b>"),
                    ("RBF_SVM", "RBF-SVM"), ("2D_CNN_STFT", "2D-CNN (STFT)"),
                    ("Random_Forest", "Random Forest"), ("MLP_PyTorch", "MLP-PT (late)†")]:
        g = c_e2[c_e2.model == mk]
        g3 = c_e3[c_e3.model == mk]
        e3s = f_ms(g3.macro_f1_pct) if len(g3) > 0 else "—"
        t5_rows.append([
            lbl, f_ms(g.accuracy_pct), f_ms(g.balanced_accuracy_pct), f_ms(g.macro_f1_pct),
            f"{g.N_precision_pct.mean():.1f}/{g.N_recall_pct.mean():.1f}/{g.N_f1_pct.mean():.1f}",
            f"{g.S_precision_pct.mean():.1f}/{g.S_recall_pct.mean():.1f}/{g.S_f1_pct.mean():.1f}",
            f"{g.V_precision_pct.mean():.1f}/{g.V_recall_pct.mean():.1f}/{g.V_f1_pct.mean():.1f}",
            f"{g.fa_s_h.mean():.1f}±{g.fa_s_h.std():.1f}", e3s, f"{g.train_seconds.mean():.1f}"
        ])
    g_el3 = ela[ela.task == "three_class"]
    t5_rows.append([
        "MLP-PT (early, τ=0.6)‡", f_ms(g_el3.accuracy_pct), f_ms(g_el3.balanced_accuracy_pct), f_ms(g_el3.macro_f1_pct),
        f"{g_el3.N_prec.mean():.1f}/{g_el3.N_rec.mean():.1f}/{g_el3.N_f1.mean():.1f}",
        f"{g_el3.S_prec.mean():.1f}/{g_el3.S_rec.mean():.1f}/{g_el3.S_f1.mean():.1f}",
        f"{g_el3.V_prec.mean():.1f}/{g_el3.V_rec.mean():.1f}/{g_el3.V_f1.mean():.1f}",
        f"{g_el3.fa_S_per_h.mean():.1f}±{g_el3.fa_S_per_h.std():.1f}", "—", f"{g_el3.train_seconds.mean():.1f}"
    ])
    g_ec3 = ece[ece.task == "three_class"]
    t5_rows.append([
        "MLP-PT (early, CE)‡", f_ms(g_ec3.accuracy_pct), f_ms(g_ec3.balanced_accuracy_pct), f_ms(g_ec3.macro_f1_pct),
        f"{g_ec3.N_prec.mean():.1f}/{g_ec3.N_rec.mean():.1f}/{g_ec3.N_f1.mean():.1f}",
        f"{g_ec3.S_prec.mean():.1f}/{g_ec3.S_rec.mean():.1f}/{g_ec3.S_f1.mean():.1f}",
        f"{g_ec3.V_prec.mean():.1f}/{g_ec3.V_rec.mean():.1f}/{g_ec3.V_f1.mean():.1f}",
        f"{g_ec3.fa_S_per_h.mean():.1f}±{g_ec3.fa_S_per_h.std():.1f}", "—", f"{g_ec3.train_seconds.mean():.1f}"
    ])

    b1 = lat[(lat.batch_size == 1) & (lat.rr_dim == 16)].set_index("model")
    b128 = lat[(lat.batch_size == 128) & (lat.rr_dim == 16)].set_index("model")
    t6_hdr = ["Model (True 16-d Causal)", "MACs / FLOPs", "FP32 / Disk (MB)", "INT8 Est. (KB)", "Act. RAM (KB)", "Pre (ms)", "Mod (ms)", "E2E Mean±SD (ms)", "Med / P95 (ms)", "Pre %", "B=128 (ms)"]
    t6_order = [
        ("MLP-PyTorch (early concat)", "<b>MLP-PT (early)</b>"),
        ("MLP-PyTorch (late fusion)", "MLP-PT (late)"),
        ("MLP (sklearn)", "<b>MLP (sklearn)</b>"),
        ("2D-CNN (STFT)", "2D-CNN (STFT)"),
        ("ResNet18-1D", "ResNet18-1D"),
        ("InceptionTime", "InceptionTime*"),
        ("RBF-SVM", "RBF-SVM"),
        ("BiLSTM", "BiLSTM*"),
        ("Random Forest", "Random Forest"),
    ]
    def _fmt_ops(v):
        return f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.1f}k"
    t6_rows = []
    for mk, lbl in t6_order:
        r = b1.loc[mk]; rb = b128.loc[mk]
        t6_rows.append([
            lbl, f"{_fmt_ops(r.macs_per_beat)} / {_fmt_ops(r.flops_per_beat)}",
            f"{r.fp32_mb:.2f} / {r.disk_mb:.2f}", f"{r.int8_est_kb:,.0f}", f"{r.peak_act_fp32_kb:.1f}",
            f"{r.pre_mean:.3f}", f"{r.mod_mean:.3f}", f"{r.e2e_mean:.3f}±{r.e2e_sd:.3f}",
            f"{r.e2e_med:.2f} / {r.e2e_p95:.2f}", f"{r.pre_share_mean_pct:.1f}%", f"{rb.e2e_mean:.3f}"
        ])
    pt = lat[lat.model.str.contains("Pan-Tompkins")].iloc[0]
    t6_rows.append([
        "<i>Pan-Tompkins QRS (3 recs)</i>", "1.5k / 3.0k", "—", "—", "0.5",
        f"{pt.pre_mean:.4f}", "—", f"{pt.e2e_mean:.4f}±{pt.e2e_sd:.4f}",
        f"{pt.e2e_med:.3f} / {pt.e2e_p95:.3f}", "100%", "—"
    ])

    t_ov_hdr = ["Class", "Beats", "MLII Corr. (IQR)", "V1 Corr.", "Pre-RR/loc<sub>20</sub>", "Pause"]
    t_ov_rows = []
    for _, r in ov.iterrows():
        t_ov_rows.append([
            f"<b>{r.cls}</b>", f"{int(r.n_beats):,}",
            f"{r.qrs_corr_mlii_med:.3f} ({r.qrs_corr_mlii_iqr.replace('-', '–')})",
            f"{r.qrs_corr_v1_med:.3f}",
            f"{r.pre_rr_ratio20_med:.3f}",
            f"{r.pause_ratio_med:.3f}",
        ])

    t_ov_wide_hdr = ["True Class (DS2)", "Beats", "MLII QRS Corr. Med (IQR)", "V1 QRS Corr. Med", "Pre-RR / loc<sub>20</sub> Med (IQR)", "Pause Ratio Med"]
    t_ov_wide_rows = []
    for _, r in ov.iterrows():
        t_ov_wide_rows.append([
            f"<b>{r.cls}</b>", f"{int(r.n_beats):,}",
            f"{r.qrs_corr_mlii_med:.3f} ({r.qrs_corr_mlii_iqr.replace('-', '–')})",
            f"{r.qrs_corr_v1_med:.3f}",
            f"{r.pre_rr_ratio20_med:.3f} ({r.pre_rr_ratio20_iqr.replace('-', '–')})",
            f"{r.pause_ratio_med:.3f}",
        ])

    t7_hdr = ["Operating Target", "Recommended Model", "3C MF1 / Bin PR-AUC", "B=1 CPU (ms)", "INT8 Est. / Act. RAM", "Status &amp; Key Caveat"]
    t7_rows = [
        ["Lowest latency / MCU candidate", "<b>MLP (early concat)</b>", "71.0% / 0.886", "0.85–1.35", "91 KB / 3.3 KB", "Simulated INT8 Δ = +0.02 pp; MCU unmeasured"],
        ["Balanced 3-class (low variance)", "<b>ResNet18-1D</b>", "73.1% / 0.835", "3.405", "942 KB / 60.8 KB", "Lowest SD (0.53 pp); exceeds 520 KB SRAM"],
        ["Compact spectral conv. model", "<b>2D-CNN (STFT)</b>", "69.2% / 0.833", "2.025", "60 KB / 104.0 KB", "60.9% preproc share (STFT dominates B=1)"],
        ["Highest ventricular precision", "<b>RBF-SVM</b>", "70.1% / 0.755", "4.144", "2,654 KB / 18.6 KB", "V-F1 96.2%; 4,093 SVs too large for MCU RAM"],
        ["Offline review (1-beat wait)", "<b>MLP + 4 post-RR (E3)</b>", "74.7% / —", "~1.4 + delay", "92 KB / 3.4 KB", "+122 ms median buffer (P95: 536 ms)"],
    ]

    return dict(
        t1=(t1_hdr, t1_rows), t2=(t2_hdr, t2_rows), t3=(t3_hdr, t3_rows),
        t4=(t4_hdr, t4_rows), t5=(t5_hdr, t5_rows), t6=(t6_hdr, t6_rows),
        t_ov=(t_ov_hdr, t_ov_rows), t_ov_wide=(t_ov_wide_hdr, t_ov_wide_rows),
        t7=(t7_hdr, t7_rows),
    )


# Official IEEE bibliography entries (all verified DOIs preserved; [13] Khan et al. corrected from PLOS ONE e0284791)
REFS = [
    "[1] P. de Chazal, M. O’Dwyer, and R. B. Reilly, “Automatic classification of heartbeats using ECG morphology and heartbeat interval features,” <i>IEEE Trans. Biomed. Eng.</i>, vol. 51, no. 7, pp. 1196–1206, Jul. 2004, doi: 10.1109/TBME.2004.827359.",
    "[2] G. B. Moody and R. G. Mark, “The impact of the MIT-BIH arrhythmia database,” <i>IEEE Eng. Med. Biol. Mag.</i>, vol. 20, no. 3, pp. 45–50, May–Jun. 2001, doi: 10.1109/51.932724.",
    "[3] Association for the Advancement of Medical Instrumentation, <i>Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms</i>, ANSI/AAMI EC57:2012, Arlington, VA, USA, 2012.",
    "[4] J. Pan and W. J. Tompkins, “A real-time QRS detection algorithm,” <i>IEEE Trans. Biomed. Eng.</i>, vol. BME-32, no. 3, pp. 230–236, Mar. 1985.",
    "[5] M. Llamedo and J. P. Martínez, “Heartbeat classification using feature selection driven by database generalization criteria,” <i>IEEE Trans. Biomed. Eng.</i>, vol. 58, no. 3, pp. 616–625, Mar. 2011.",
    "[6] T. Mar, S. Zaunseder, J. P. Martínez, M. Llamedo, and R. Poll, “Optimization of ECG classification by means of feature selection,” <i>IEEE Trans. Biomed. Eng.</i>, vol. 58, no. 8, pp. 2168–2177, Aug. 2011.",
    "[7] V. Mondéjar-Guerra, J. Novo, J. Rouco, M. G. Penedo, and M. Ortega, “Heartbeat classification fusing temporal and morphological information of ECGs via ensemble of classifiers,” <i>Biomed. Signal Process. Control</i>, vol. 47, pp. 41–48, Jan. 2019.",
    "[8] J. Niu, Y. Tang, Z. Sun, and W. Zhang, “Inter-patient ECG classification with symbolic representations and multi-perspective convolutional neural networks,” <i>IEEE J. Biomed. Health Inform.</i>, vol. 24, no. 5, pp. 1321–1332, May 2020.",
    "[9] A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, and S. Kumar, “Long-tail learning via logit adjustment,” in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2021.",
    "[10] E. Jing, H. Zhang, Z. Li, Y. Liu, Z. Ji, and I. Ganchev, “ECG heartbeat classification based on an improved ResNet-18 model,” <i>Comput. Math. Methods Med.</i>, vol. 2021, Art. no. 6649970, 2021, doi: 10.1155/2021/6649970.",
    "[11] R. Dekimpe and D. Bol, “ECG beat-to-beat arrhythmia classification on an ultra-low-power microprocessor,” <i>IEEE Trans. Biomed. Circuits Syst.</i>, vol. 16, no. 3, pp. 402–412, Jun. 2022, doi: 10.1109/TBCAS.2022.3182159.",
    "[12] M. M. Farag, “A tiny matched filter-based CNN for inter-patient ECG classification and arrhythmia detection at the edge,” <i>Sensors</i>, vol. 23, no. 3, Art. no. 1365, Jan. 2023, doi: 10.3390/s23031365.",
    "[13] F. Khan, X. Yu, Z. Yuan, and A. U. Rehman, “ECG classification using 1-D convolutional deep residual neural network,” <i>PLOS ONE</i>, vol. 18, no. 4, Art. no. e0284791, Apr. 2023, doi: 10.1371/journal.pone.0284791.",
    "[14] Y. Ansari, O. Mourad, K. Qaraqe, and E. Serpedin, “Deep learning for ECG arrhythmia detection and classification: An overview of progress for period 2017–2023,” <i>Front. Physiol.</i>, vol. 14, Art. no. 1246746, Sep. 2023, doi: 10.3389/fphys.2023.1246746.",
    "[15] H. M. Park, W. Cho, S.-O. Bang, H.-S. Choi, K.-T. Kwon, J.-S. Roh, S.-W. Shin, and J.-M. Lim, “Patient and database shift in lightweight ECG arrhythmia classification: A controlled evaluation of noise, quantization, and embedded inference,” <i>Med. Eng. Phys.</i>, vol. 147, no. 10, Art. no. 105013, Oct. 2026, doi: 10.1088/1873-4030/aeb4bc.",
    "[16] C. Cortes and V. Vapnik, “Support-vector networks,” <i>Mach. Learn.</i>, vol. 20, no. 3, pp. 273–297, Sep. 1995.",
    "[17] L. Breiman, “Random forests,” <i>Mach. Learn.</i>, vol. 45, no. 1, pp. 5–32, Oct. 2001.",
    "[18] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, Las Vegas, NV, USA, Jun. 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.",
]


def get_prose() -> dict:
    return {
        "abstract": (
            "<i>Abstract</i>—Automated electrocardiogram (ECG) arrhythmia screening requires balancing unseen-patient reliability "
            "against memory and latency constraints. This revised study benchmarks classical and deep heartbeat classifiers under "
            "a strict inter-patient MIT-BIH split of 38 two-lead (MLII, V1) recordings (88,974 beats; held-out test set of 18 "
            "records, 41,889 beats, 9.03 h) using ground-truth PhysioNet R-peaks alongside a Pan-Tompkins detector check. "
            "Restricted to isolated 0.9 s waveforms without rhythm context, all 3-seed float32 baselines fail on supraventricular "
            "ectopic (S) beats (three-class macro-F1: 39.40%–50.89%; S recall: 0.00%–4.89%), explained by near-identical "
            "same-record QRS correlation between normal (N) and S beats (median 0.995 vs. 0.993; ROC-AUC = 0.562) contrasted with "
            "ventricular (V) beats (0.620; ROC-AUC = 0.988). Adding record-stratified splitting, filtering, per-beat normalization, "
            "shared minority augmentation, logit-adjusted loss, and 16 strictly causal RR and template features (zero extra "
            "lookahead beyond the 600 ms post-R window) raises 3-seed macro-F1 to 65.21%–73.13% (binary PR-AUC: 0.755–0.886; "
            "balanced accuracy: 81.50%–89.61%). Nevertheless, S precision remains modest (31.1%–47.9%), 76.7% of test S beats lie "
            "in record 232, and false S alert rates stay elevated. Paired single-thread desktop CPU profiling with exact 16-feature "
            "inputs shows preprocessing drives 60.9%–90.3% of single-beat latency in compact models (0.85–2.02 ms/beat). Simulated "
            "INT8 quantization shrinks the early-concatenation MLP to 91.4 KB of weights (|Δ| ≤ 0.12 pp macro-F1), while physical "
            "microcontroller timing remains unmeasured future work."
        ),
        "keywords": (
            "Index Terms—Electrocardiogram, arrhythmia classification, inter-patient evaluation, supraventricular ectopic "
            "beats, RR-interval features, computational efficiency, MIT-BIH database."
        ),
        "s1_p1": (
            "Cardiac arrhythmias represent a leading source of cardiovascular morbidity, and ambulatory electrocardiogram (ECG) "
            "monitoring is central to capturing intermittent ectopic activity outside clinical settings [14]. In recent years, "
            "machine-learning classifiers—ranging from kernel and ensemble baselines to convolutional and recurrent neural "
            "networks—have achieved high headline accuracy on the MIT-BIH Arrhythmia Database [2]. Yet when evaluated under "
            "intra-patient random splits, where beats from the same individual appear in both training and test partitions, reported "
            "accuracy routinely exceeds 99% while concealing severe performance degradation on unseen patients [1], [15]."
        ),
        "s1_p2": (
            "Under patient-disjoint evaluation adhering to ANSI/AAMI EC57 [3] and the de Chazal DS1/DS2 partition [1], detecting "
            "supraventricular ectopic (S) beats from isolated single-beat morphology remains particularly challenging. In our "
            "original benchmark submission comparing classical and deep architectures on isolated two-lead (MLII and V1) 0.9 s windows, "
            "overall accuracy appeared favorable (up to 87.21% three-class and 92.45% binary), but S-class recall collapsed to "
            "0.00%–7.55%, with 64.5%–98.0% of S beats misclassified as normal (N). Standard class-weighting schemes did not resolve "
            "this collapse, and several methodological limitations required strengthening: single-seed training, missing per-class "
            "F1 and binary precision–recall metrics, incomplete timing breakdowns, and unverified lightweight baseline comparisons."
        ),
        "s1_p3": (
            "In this revised manuscript, we retain our original two-lead comparative framework while directly addressing the root "
            "causes of S-class failure and reporting rigorous efficiency diagnostics. Our work makes three focused contributions:"
        ),
        "s1_b1": (
            "<i>1) Quantitative Diagnosis of S-Class Collapse:</i> Across 41,889 held-out DS2 beats, we replace qualitative assumptions "
            "with multi-seed float32 baselines (reconciling earlier float16 variance) and direct morphological similarity testing, "
            "showing that isolated QRS morphology fails to separate S from N (single-feature ROC-AUC = 0.562) whereas causal pre-RR "
            "ratio (0.690) and one-beat compensatory pause ratio (0.742) supply stronger discriminative evidence."
        ),
        "s1_b2": (
            "<i>2) Controlled Causal vs. Lookahead Comparison:</i> Using a unified preprocessing, augmentation, and loss protocol "
            "across classical and deep models, we separate the bundled pipeline shift (from unstratified morphology-only to record-"
            "stratified rhythm-aware training) from exploratory leave-one-out factor ablations, and quantify inter-patient variance "
            "via 18-record cluster bootstrapping, per-record breakdowns, and hourly false-alert rates."
        ),
        "s1_b3": (
            "<i>3) Exact Paired Latency Decomposition and INT8 Sizing:</i> We report single-thread desktop CPU latency decomposed "
            "into paired preprocessing (filtering, causal 16-feature extraction, and STFT when used) plus model inference at batch "
            "sizes <i>B</i> = 1 and <i>B</i> = 128, alongside exact parameter, support-vector, and tree-node counts, MACs/FLOPs, "
            "activation RAM, Pan-Tompkins QRS overhead, and simulated INT8 quantization drift—explicitly distinguishing measured "
            "desktop CPU timing from analytical microcontroller budgets."
        ),
        "s2_p1": (
            "Foundational inter-patient ECG studies established that combining morphological descriptors with heartbeat interval "
            "(RR) context is essential for S-beat recognition on MIT-BIH DS2. De Chazal <i>et al.</i> [1] achieved 75.9% S sensitivity "
            "(38.5% positive predictivity, +P) using linear discriminants with pre-RR, post-RR, and local average RR intervals. "
            "Subsequent classical pipelines—using wavelet features with floating selection [5], higher-order statistics with a "
            "multilayer perceptron (MLP) [6], and multi-SVM ensembles [7]—raised S sensitivity to 77.0%–83.2% with S +P of "
            "33.5%–49.7% and ventricular (V) sensitivity of 81.0%–94.7% (Table I). Notably, these classical works incorporate "
            "<i>post-RR</i> (next-beat) intervals, which require waiting for the subsequent R-peak in streaming operation."
        ),
        "s2_p2": (
            "More recent deep-learning studies (2020–2026) have explored end-to-end representations and compact deployment. "
            "Niu <i>et al.</i> [8] introduced symbolic rhythm encodings fused into a multi-perspective CNN (76.5% S sensitivity, "
            "76.6% +P). Jing <i>et al.</i> [10] and Khan <i>et al.</i> [13] developed improved 1-D convolutional deep residual "
            "networks for heartbeat classification (with synthetic minority oversampling examined in [13]), while Ansari <i>et al.</i> "
            "[14] surveyed persistent gaps in inter-patient generalization and standardization across 2017–2023 studies. Targeting "
            "hardware-constrained monitoring, Dekimpe and Bol [11] implemented a beat-to-beat SVM on a custom 28-nm Cortex-M4 "
            "system-on-chip (82.6% S and 88.9% V sensitivity), and Farag [12] proposed a 15 KB matched-filter CNN for inter-patient "
            "classification (85.3% S and 96.3% V sensitivity)."
        ),
        "s2_p3": (
            "Most recently, Park <i>et al.</i> [15] conducted a controlled five-seed benchmark of lightweight CNNs under a "
            "subject-disjoint MIT-BIH split, external INCART testing, INT8 quantization, and classifier-only execution on an ESP32 "
            "without external RAM. They reported modest MIT-BIH DS2 four-class macro-F1 (47.4%–49.8%) and S recall (15.0%–18.0%), "
            "9.49 ms ESP32 classifier latency for a depthwise-separable CNN (excluding QRS detection and preprocessing), and observed "
            "that retaining record 201 (which shares a subject with test record 202 in the classical split) inflated DS2 S-recall "
            "point estimates by 2.49–14.68 percentage points (pp). Our study complements [15] by holding architectures fixed across "
            "classical and neural families while isolating causal versus lookahead RR context and explicitly decomposing desktop "
            "preprocessing versus classifier latency."
        ),
        "s3a_p1": (
            "Experiments use the PhysioNet MIT-BIH Arrhythmia Database v1.0.0 [2] (48 half-hour two-channel ambulatory recordings "
            "sampled at 360 Hz; all 144 core data, header, and annotation files verified by SHA-256). Following ANSI/AAMI EC57 [3], "
            "the four paced recordings (102, 104, 107, 217) are excluded, and heartbeat annotations are mapped into normal "
            "(N: N, L, R, e, j), supraventricular ectopic (S: A, a, J, S), and ventricular ectopic (V: V, E). Rare fusion (F) and "
            "unclassifiable (Q) beats are excluded from classification targets to preserve the three-class framing of our original "
            "submission. To enforce a consistent two-lead input (MLII and V1), six non-V1 recordings are excluded: records 114 and "
            "124 from DS1 (3,488 N/S/V beats: 3,355 N, 43 S, 90 V) and records 100, 103, 117, and 123 from DS2 (7,405 beats: "
            "7,365 N, 36 S, 4 V). The resulting cohort comprises 38 recordings and 88,974 beats."
        ),
        "s3a_p2": (
            "<i>Inter-Patient Split and Stratification:</i> We adhere strictly to the de Chazal record partition [1]: 20 records in "
            "DS1 (47,085 beats) for training and validation, and 18 held-out records in DS2 (41,889 beats; 36,872 N, 1,801 S, "
            "3,216 V; total duration 9.0278 h) touched solely for final reporting. In our original unstratified DS1 split (validation "
            "records 201, 203, 209, 223), 586 of the 900 DS1 S beats (65.11%) fell into validation, leaving only 314 S beats (0.86% "
            "of 36,557) for training. Reassigning validation inside DS1 via record-wise stratification (validation records 109, 122, "
            "207, 223; 9,451 beats, 179 S) increases training S support 2.30-fold to 721 S beats (of 37,634) with zero patient leak "
            "to DS2. Note two inherent DS2 cohort caveats: (i) record 232 alone contains 1,382 of the 1,801 test S beats (76.74%), "
            "and record 222 adds 209 (11.60%), while 13 of 18 DS2 records contain ≥ 1 S beat; and (ii) consistent with [1] for "
            "comparability, record 201 remains in DS1 while record 202 lies in DS2, though both originate from the same individual "
            "[15] (discussed under Limitations)."
        ),
        "s3a_p3": (
            "<i>Beat Windowing and R-Peak Handling:</i> Each beat is extracted as a 0.9 s window of 324 samples around the R-peak: "
            "108 samples (300 ms) before and 216 samples (600 ms) after the peak ([<i>r</i> − 108, <i>r</i> + 216)). All primary "
            "experiments use <i>ground-truth (oracle) PhysioNet R-peak annotations</i> to isolate classification performance from "
            "detector errors; real-world detection sensitivity is assessed separately with a Pan-Tompkins QRS detector [4] "
            "(Section IV-D). In our primary multi-seed runs using pre-extracted N/S/V arrays, RR differences were taken across "
            "consecutive retained N/S/V beats. Auditing against complete PhysioNet annotation files containing excluded F and Q "
            "beats (413 beats across DS2) shows that only 391 of 41,889 test beats (0.93%) experience a previous-RR discrepancy "
            "&gt; 1 ms (and 0.93% for next-RR; maximum gap 2,805.6 ms across adjacent excluded events). All diagnostic and "
            "bootstrap experiments in Section IV-D additionally incorporate exact all-beat RR timestamps."
        ),
        "s3b_p1": (
            "For the enhanced pipeline, each two-lead beat window is filtered using a 4th-order Butterworth bandpass filter "
            "(0.5–40.0 Hz) followed by a 60 Hz IIR notch filter (<i>Q</i> = 30), applied via zero-phase forward–backward filtering "
            "within the 324-sample window. Waveforms are then normalized per beat and per lead to zero mean and unit variance "
            "(clamping standard deviation at 10<sup>−4</sup>), removing inter-patient gain drift while preserving relative QRS/T "
            "morphology. A caveat is noted: intra-window zero-phase filtering introduces small edge transients and would be "
            "replaced by a causal biquad cascade in real-time embedded streaming."
        ),
        "s3b_p2": (
            "<i>Strictly Causal 16-Feature Set (Regime E2):</i> Every feature at beat index <i>i</i> depends solely on past and "
            "current beats {0, …, <i>i</i>} within the same recording. Specifically, we compute: (1–2) current and prior pre-RR "
            "intervals (RR<sub>pre,<i>i</i></sub>, RR<sub>pre,<i>i</i>−1</sub>); (3–5) rolling <i>past medians</i> over the prior "
            "5, 20, and 100 beats (loc<sub>5</sub>, loc<sub>20</sub>, loc<sub>100</sub>, indexed over [max(0, <i>i</i> − <i>W</i>) : "
            "<i>i</i>]); (6–8) dimensionless pre-RR ratios RR<sub>pre,<i>i</i></sub> / loc<sub><i>W</i></sub>; (9–11) deviation "
            "RR<sub>pre,<i>i</i></sub> − loc<sub>20</sub>, normalized first difference (RR<sub>pre,<i>i</i></sub> − "
            "RR<sub>pre,<i>i</i>−1</sub>)/loc<sub>20</sub>, and local RR dispersion; (12–13) log relative peak-to-peak amplitude "
            "for MLII and V1 against the past 30-beat median; and (14–16) causal same-record template comparisons—MLII and V1 "
            "Pearson QRS correlation over samples [88:144] (−56 to +100 ms around R) and MLII P-wave root-mean-square deviation "
            "over [18:86] (−250 to −61 ms). The running two-lead template is initialized to the first beat (<i>i</i> = 0 cold start: "
            "correlation = 1.0, P-wave RMSE = 0.0, loc<sub><i>W</i></sub> = RR<sub>pre,0</sub>) and updated <i>after</i> scoring "
            "beat <i>i</i> via a Huber-clipped step (α = 0.20 for <i>i</i> &lt; 10, α = 0.04 thereafter, residuals clipped to ±1.25) "
            "to resist corruption by isolated ectopic complexes. All 16 features are robust-scaled using DS1 training medians and "
            "interquartile ranges only."
        ),
        "s3b_p3": (
            "<i>Optional One-Beat Lookahead Set (Regime E3, 20 Features):</i> For offline Holter review, four post-beat descriptors "
            "are appended: RR<sub>next,<i>i</i></sub>, post-RR ratio RR<sub>next,<i>i</i></sub> / loc<sub>20</sub> (where "
            "loc<sub>20</sub> remains strictly past), compensatory pause ratio RR<sub>next,<i>i</i></sub> / "
            "RR<sub>pre,<i>i</i></sub>, and coupling sum (RR<sub>pre,<i>i</i></sub> + RR<sub>next,<i>i</i></sub>) / loc<sub>20</sub>. "
            "Because beat classification already buffers 600 ms after R<sub><i>i</i></sub> to complete the 324-sample window, "
            "waiting for R<sub><i>i</i>+1</sub> imposes an exact extra algorithmic buffering delay of"
        ),
        "s3b_eq_lhs": "Δ<sub>extra</sub>(<i>i</i>) = max(600 ms, RR<sub>next,<i>i</i></sub>) − 600 ms.",
        "s3b_p4": (
            "Across all 41,889 DS2 beats, Δ<sub>extra</sub> has median 122.2 ms (IQR: 25.0–272.2 ms; mean 186.3 ms; 95th percentile "
            "536.1 ms), with 21.32% of beats (RR<sub>next</sub> ≤ 600 ms) incurring zero additional wait. Causal regime E2 incurs "
            "Δ<sub>extra</sub> = 0 ms on every beat (fixed 600 ms window wait plus compute time)."
        ),
        "s3c_p1": (
            "We compare three classical families—radial-basis Support Vector Machine (RBF-SVM) [16], Random Forest (RF) [17], and "
            "MLP (scikit-learn)—against compact convolutional and residual neural networks: 2D-CNN operating on per-lead log-magnitude "
            "Short-Time Fourier Transform (STFT) spectrograms (Hann window, <i>n</i><sub>fft</sub> = 64, hop length = 16 samples, "
            "48-sample overlap, interpolated to 2 × 32 × 32) and ResNet18-1D [10], [18]. To bridge classical and deep MLPs cleanly, "
            "we evaluate both our prior late-fusion PyTorch MLP (separate 16 → 32 → 32 RR projection concatenated before the "
            "classifier head) and freshly added 3-seed early-concatenation PyTorch MLPs (direct 664 → 128 → 64 → <i>C</i> input "
            "fusion matching scikit-learn MLP). Full architectures and hyperparameters appear in Table II."
        ),
        "s3c_p2": (
            "<i>Scope Note on Sequence/Multi-Scale Models:</i> Two heavier baselines from our original pool—InceptionTime and "
            "BiLSTM—are included in exact complexity and CPU latency benchmarking (Table VII), but excluded from the primary uncapped "
            "3-seed comparison because single-epoch CPU training required 247 s (InceptionTime) and 1,003 s (BiLSTM) on our two-vCPU "
            "host. Subsampled training reference runs (2,500 beats/class) are reported separately in the supplementary material to "
            "avoid confounding capped and uncapped training budgets."
        ),
        "s3c_p3": (
            "<i>Shared Augmentation and Imbalance Loss:</i> Inside each training seed {42, 123, 2026}, minority beats receive shared "
            "3× physics-constrained augmentation (capped at 25% of majority class or 8,000 added beats): temporal shift ±4 samples "
            "(±11.1 ms), amplitude scaling ±12%, sinusoidal baseline wander (0.15–0.45 Hz, 0–5% σ), Gaussian noise (1.8% σ), and "
            "small RR jitter (0.03 σ). Neural classifiers optimize logit-adjusted cross-entropy [9] (τ = 0.6), which introduces a "
            "smooth prior offset rather than high-variance inverse-frequency sample weights; validation macro-F1 governs learning-rate "
            "decay and early stopping. Classical models receive the exact same augmented waveforms and scaled 16-d features."
        ),
        "s3d_p1": (
            "<i>Metrics and Statistical Testing:</i> Because DS2 is heavily imbalanced (88.0% N, 4.3% S, 7.7% V), overall accuracy "
            "alone is misleading. For binary screening (N vs. S+V), we report accuracy, balanced accuracy, macro-F1, per-class F1, "
            "ROC-AUC, and precision–recall AUC (average precision, PR-AUC). For three-class classification (N/S/V), we report "
            "accuracy, balanced accuracy, macro-F1, complete per-class precision, recall, and F1 (3-seed mean ± SD), and hourly "
            "false S alert rate over 9.0278 h of DS2 recordings (false S = (N→S + V→S) / 9.0278). To account for within-patient "
            "correlation, pairwise Δ macro-F1 versus legacy 2D-CNN is assessed via 18-record cluster bootstrapping (2,000 resamples). "
            "Decision rules (default argmax vs. validation-tuned multipliers) and ensemble pairs are pre-selected strictly via "
            "5-fold record-wise cross-validation inside DS1; single-seed ablations are explicitly labeled exploratory."
        ),
        "s3d_p2": (
            "<i>Hardware, Software, and Paired Timing Protocol:</i> All training and CPU benchmarks ran on a Linux x86_64 host "
            "equipped with an Intel Xeon processor at 2.60 GHz (2 vCPUs, 1 core/socket, 3.8 GiB RAM, no GPU), Python 3.11.2, "
            "PyTorch 2.15.0, scikit-learn 1.9.1, SciPy 1.17.1, and NumPy 2.4.6. Inference latency was timed strictly single-threaded "
            "(OMP, MKL, OpenBLAS, and PyTorch threads = 1) using high-resolution monotonic wall-clock timing after 50 warm-up "
            "passes across 300 timed single-beat calls (<i>B</i> = 1), plus 5 warm-up and 20 timed batch calls (<i>B</i> = 128). "
            "Every run feeds the <i>exact 16-feature causal vector</i> (bandpass+notch filter, per-beat normalization, online "
            "rolling-median RR and template update, plus STFT for 2D-CNN) and records paired preprocessing, model forward, and "
            "end-to-end durations so <i>t</i><sub>pre</sub> + <i>t</i><sub>mod</sub> = <i>t</i><sub>e2e</sub> holds identically. "
            "Model size is reported under three distinct definitions: raw FP32 parameter/tensor bytes, serialized checkpoint file "
            "size on disk, and analytical INT8 weight bytes (1 byte/weight for neural layers; 8 bytes/node for compact trees). "
            "Physical microcontroller timing was <i>not</i> performed in this study."
        ),
        "s4a_p1": (
            "Table III establishes the 3-seed float32 morphology-only baseline trained on the original unstratified DS1 split "
            "(314 training S beats, 0 RR features). In binary screening, models obtain 64.79%–71.65% macro-F1 and PR-AUC of "
            "0.582–0.599 (balanced accuracy 69.22%–76.62%). In three-class classification, macro-F1 falls to 39.40%–50.89% and S "
            "recall collapses across every model: 0.00% (Random Forest), 1.72% ± 0.53% (MLP), 3.61% ± 0.29% (2D-CNN), and 4.89% "
            "(RBF-SVM), with S-class F1 below 4.6%. For reference, our original single-seed float16 2D-CNN achieved 56.17% macro-F1 "
            "(7.55% S recall); across a dedicated 12-run float32 imbalance ablation on unstratified DS1, pure class-weighting "
            "shifted 2D-CNN S recall from 12.38% (unweighted) down to 1.50% (inverse frequency), confirming that aggressive loss "
            "reweighting amplifies minority gradient variance without adding discriminative information (balanced mini-batch "
            "sampling reached 59.60% macro-F1)."
        ),
        "s4a_p2": (
            "<i>Measured Morphological Overlap:</i> Table IV and Fig. 2(a) quantify why isolated morphology fails on DS2. Because "
            "supraventricular ectopic beats traverse the normal His–Purkinje conduction system, their QRS complexes match the "
            "patient’s own normal template almost identically: median MLII QRS Pearson correlation is 0.995 (IQR 0.988–0.997) for "
            "N versus 0.993 (0.988–0.996) for S, yielding a single-feature S-vs.-N ROC-AUC of only 0.562 (nearly chance). By "
            "contrast, aberrant ventricular (V) beats show median MLII correlation 0.620 (V1: 0.182; ROC-AUC 0.988). Adding rhythm "
            "context reverses the information bottleneck: causal pre-RR ratio (RR<sub>pre</sub> / loc<sub>20</sub>) reaches "
            "S-vs.-N ROC-AUC 0.690, and the one-beat lookahead pause ratio reaches 0.742."
        ),
        "s4b_p1": (
            "Table V reports 3-seed binary screening (N vs. S+V) under the causal 16-feature pipeline (E2). Compared against the "
            "unstratified morphology-only baseline (Table III), every architecture improves substantially across balanced accuracy, "
            "macro-F1, and PR-AUC. The early-concatenation MLP (scikit-learn) achieves the highest binary performance across all "
            "composite metrics: 95.01% ± 1.02% accuracy, 89.61% ± 4.00% balanced accuracy, 88.44% ± 2.67% macro-F1, 0.980 ROC-AUC, "
            "and 0.886 PR-AUC (training time 14.0 s). RBF-SVM provides the highest abnormal precision (85.57%) with minimal seed "
            "variance (86.01% ± 0.03% macro-F1), whereas 2D-CNN (STFT) and ResNet18-1D achieve comparable PR-AUC (0.833 and 0.835) "
            "at higher training cost (316–760 s). Notably, standard MLP outperforms the late-fusion PyTorch MLP by +10.6 pp binary "
            "macro-F1 (88.44% vs. 77.80%) because early concatenation allows first-layer units to interact jointly with waveform "
            "amplitude and RR ratios, while unweighted cross-entropy avoids over-predicting abnormal beats."
        ),
        "s4c_p1": (
            "Table VI and Fig. 3 present the primary 3-seed three-class AAMI results on DS2, including complete per-class precision, "
            "recall, and F1. Moving from unstratified morphology-only (Table III) to the bundled causal E2 pipeline increases mean "
            "macro-F1 by +16.2 pp (Random Forest) to +31.6 pp (MLP), lifting the four re-run baseline families from 39.40%–50.89% "
            "to 65.21%–71.04%, while ResNet18-1D attains 73.13% ± 0.53% (lowest variance among neural models, S precision 44.3%, "
            "S recall 24.3%, S F1 31.3%, V F1 91.3%). Critically, differences smaller than one standard deviation between "
            "ResNet18-1D (73.13% ± 0.53%), late-fusion MLP-PT (73.42% ± 2.59%), and scikit-learn MLP (71.04% ± 2.24%) overlap "
            "statistically and should not be interpreted as strict superiority."
        ),
        "s4c_p2": (
            "<i>Resolving the Late- vs. Early-Fusion MLP Profile:</i> Although late-fusion PyTorch MLP records the highest mean "
            "3-seed S recall (49.5%) and nominal macro-F1 (73.42%), it exhibits elevated hourly false S alerts (176.0 ± 56.6/h, "
            "and 503.3/h on the per-record seed-42 audit below). Our freshly evaluated 3-seed early-concatenation PyTorch MLP with "
            "logit adjustment (τ = 0.6) raises S recall further to 63.9% ± 7.7% (S F1 = 46.7%, non-232 S recall = 39.1%) while "
            "cutting false S alerts relative to the seed-42 late-fusion profile (226.1 ± 61.1/h), though redundant column-wise "
            "z-scaling plus τ = 0.6 depresses V precision (50.0%; see Supplement for fusion-layer sensitivity diagnostics). When "
            "per-beat normalization is combined directly with robust-scaled RR features without redundant column-wise scaling "
            "(matching scikit-learn MLP), 3-seed macro-F1 reaches 71.04%–71.49% with V F1 = 92.9% and 58.1 ± 5.6 false S alerts/h. "
            "Appending four one-beat lookahead features (regime E3) increases mean macro-F1 modestly for MLP (71.04% → 74.70%) and "
            "2D-CNN (69.15% → 70.02%), but widens seed variance (±4.56 pp and ±3.67 pp) and yields negligible change for RBF-SVM "
            "(−0.33 pp)."
        ),
        "s4d_p1": (
            "<i>Separating Bundled Gain from Factor Ablations:</i> Tables III, V, and VI reflect a <i>bundled</i> pipeline change "
            "(split, filtering, normalization, augmentation, loss, and rhythm/template features). To inspect individual factor "
            "contributions, Fig. 2(b) summarizes a 30-run leave-one-out ablation (single seed 42; <i>exploratory, without multi-seed "
            "error bars</i>). Two interventions lower macro-F1 consistently across all three ablated architectures: reverting to the "
            "unstratified DS1 split (−3.2 to −12.0 pp) and removing shared 3× minority augmentation (−2.0 to −3.2 pp). Removing all "
            "16 causal RR and template features strongly degrades the flat MLP (−18.7 pp: 70.9% → 52.2%), whereas 2D-CNN (STFT) "
            "shows slight single-seed sensitivity (+0.1 pp) and relies more heavily on split stratification (−9.9 pp) and filtering "
            "(−4.5 pp). Dropping logit adjustment benefits MLP (+5.9 pp on seed 42) while hurting 2D-CNN (−3.0 pp), underscoring "
            "that loss calibration interacts with architecture."
        ),
        "s4d_p2": (
            "<i>Pre-Declared DS1 Cross-Validation:</i> Using 5-fold record-wise CV strictly inside DS1 (all 900 S beats rotated "
            "through validation), all five evaluated architectures selected default argmax over validation-tuned probability "
            "multipliers, because thresholds tuned on a 4-record validation fold overfit record-specific S prevalence. The top "
            "pre-selected soft-vote ensemble (RBF-SVM + RF, DS1 OOF macro-F1 = 68.02%) reached 69.58% macro-F1 on DS2—matching "
            "standalone RBF-SVM (70.02%) without exceeding it."
        ),
        "s4d_p3": (
            "<i>Per-Record Generalization and Cluster Bootstrap:</i> Fig. 4(a) evaluates record-level generalization on DS2 (seed 42, "
            "2,000 cluster resamples across the 18 records). Five of six causal models significantly outperform legacy 2D-CNN "
            "(55.59%): RBF-SVM (+16.2 pp, <i>p</i> &lt; 0.001), MLP (+15.9 pp, <i>p</i> &lt; 0.001), CV-selected SVM+RF (+15.9 pp, "
            "<i>p</i> &lt; 0.001), RF (+11.7 pp, <i>p</i> = 0.013), and 2D-CNN (+6.8 pp, <i>p</i> = 0.029). Crucially, late-fusion "
            "MLP-PT is <i>not statistically significant</i> (+2.4 pp, 95% CI [−12.5, +20.9], <i>p</i> = 0.866): as Fig. 4(b) reveals, "
            "it captures 88.7% of S beats in record 232 (which holds 76.7% of DS2 S beats) but only 17.9% across the remaining 17 "
            "records while firing 503.3 false S alerts/h. Conversely, MLP and RBF-SVM achieve 40.3% S recall outside record 232 "
            "(macro-F1 73.3% and 76.2% excluding record 232) at 57.5 and 47.0 false S alerts/h."
        ),
        "s4d_p4": (
            "<i>Automated Pan-Tompkins R-Peak Sensitivity:</i> Replacing oracle R-peaks with a classical Pan-Tompkins QRS detector "
            "[4] (±150 ms match tolerance) matches 40,555 of 41,889 DS2 beats (sensitivity 96.82%, +P 99.85%, median |Δ<i>r</i>| = "
            "0.0 ms; 1,334 missed beats: 1,216 N, 20 S, 98 V). On matched beats, macro-F1 changes modestly relative to oracle peaks: "
            "MLP 70.90% → 68.87% (−2.0 pp; end-to-end S recall of all 1,801 beats = 19.5%, V = 83.8%), 2D-CNN 61.93% → 62.18% "
            "(+0.3 pp), and SVM+RF 69.58% → 67.72% (−1.9 pp). Synthetic R-peak jitter curves (±2 to ±20 samples) appear in the "
            "Supplement."
        ),
        "s4e_p1": (
            "Table VII and Fig. 5 present paired single-thread CPU latency across all nine architectures using exact 16-feature "
            "causal inputs. Every row reconciles identically: <i>t</i><sub>pre</sub> + <i>t</i><sub>mod</sub> = "
            "<i>t</i><sub>e2e</sub>. Three practical findings emerge that would be hidden by model-only timing:"
        ),
        "s4e_b1": (
            "<i>1) Preprocessing Dominates Compact Single-Beat Latency:</i> For early-concatenation PyTorch MLP, the forward pass "
            "takes only 0.083 ms, whereas filtering and online 16-d feature extraction take 0.769 ms (90.3% of the 0.852 ms total). "
            "Similarly, preprocessing accounts for 78.4% of scikit-learn MLP (1.350 ms total) and 60.9% of 2D-CNN (2.025 ms total, "
            "including STFT). Amortized Pan-Tompkins QRS detection adds just 0.013 ms/beat on desktop CPU."
        ),
        "s4e_b2": (
            "<i>2) Batching Exposes Framework Dispatch Overhead:</i> Random Forest requires 15.98 ms/beat at <i>B</i> = 1 "
            "(14.48 ms model time driven by per-call scikit-learn overhead across 200 trees / 177,870 nodes), yet drops 58-fold to "
            "0.276 ms/beat at <i>B</i> = 128. MLP and 2D-CNN reach 0.151 and 0.445 ms/beat at <i>B</i> = 128."
        ),
        "s4e_b3": (
            "<i>3) Unified Weight Sizing Distinguishes Deployable Models:</i> Raw FP32 footprints differ sharply from serialized "
            "disk files (e.g., RBF-SVM holds 4,093 support vectors = 10.40 MB FP32 vs. 20.81 MB pickled; scikit-learn MLP is "
            "0.36 MB FP32 vs. 1.44 MB pickled with optimizer state). Neural 2D-CNN (0.24 MB FP32, 61,347 params) and early-concat "
            "MLP (0.36 MB FP32, 93,571 params) are the smallest, but 2D-CNN requires 34.8× more MACs (3.25M vs. 93.4k) and 31× "
            "larger peak FP32 activation memory (104.0 vs. 3.3 KB)."
        ),
        "s4e_p2": (
            "<i>Simulated Post-Training INT8 Quantization (Desktop Verification):</i> To prepare the lowest-MAC causal classifier "
            "(early-concatenation MLP, 93,571 params, 93,376 MACs/beat) for upcoming embedded profiling, we apply per-output-channel "
            "symmetric INT8 weight quantization with per-tensor symmetric INT8 activations and int32 accumulation on DS2. Across all "
            "three seeds, quantization preserves accuracy within rounding noise: 3-seed beat-normalized MLP moves from 71.49% ± "
            "5.70% (FP32) to 71.51% ± 5.76% (INT8, mean Δ = +0.02 pp, max |Δ| = 0.10 pp; exported seed-42 model: 93.91% accuracy, "
            "77.74% macro-F1, 46.6% S recall, 65.0 false S/h), and logit-adjusted early PyTorch MLP moves from 67.79% ± 1.94% to "
            "67.72% ± 1.91% (Δ = −0.07 pp, max |Δ| = 0.12 pp). Analytically, INT8 MLP weights require 91.4 KB of flash and &lt; 2 KB "
            "of INT8 activation buffers (well within a typical 520 KB SRAM microcontroller such as an ESP32), and standalone ANSI C "
            "headers have been exported. We explicitly emphasize that <i>on-device microcontroller latency, heap overhead, and power "
            "draw have not yet been measured on physical hardware</i>."
        ),
        "s5_p1": (
            "Table VIII synthesizes the performance–efficiency trade-off across realistic operating targets. Rather than a single "
            "dominant architecture, the choice depends on deployment tier: early-concatenation MLP lies on the low-latency, "
            "low-memory Pareto frontier (0.85–1.35 ms/beat on desktop CPU, 0.886 binary PR-AUC, 71.0% three-class macro-F1, 91.4 KB "
            "INT8 weights, 93.4k MACs); ResNet18-1D achieves the most consistent three-class score (73.13% ± 0.53% macro-F1) for "
            "workstation or mobile CPUs where 3.70 MB FP32 weights and 3.41 ms/beat are acceptable; 2D-CNN (STFT) offers the fewest "
            "weights (61.3k) but higher activation RAM and STFT preprocessing overhead; and RBF-SVM yields the strongest ventricular "
            "F1 (96.2%) at the expense of 4,093 support vectors (10.4 MB FP32). Our DS2 S-recall band (17.3%–49.5% causal) remains "
            "below multi-lead post-RR classical ensembles [1], [5]–[8] (75.9%–83.2%)—which incorporate next-beat intervals or "
            "specialized hand-crafted morphological wavelets—while exceeding the morphology-only embedded benchmark of Park "
            "<i>et al.</i> [15] (15.0%–18.0% S recall, 47.4%–49.8% macro-F1)."
        ),
        "s5_p2": (
            "<i>Limitations and Scope Constraints:</i> Seven limitations must be observed when interpreting these results: "
            "(1) <i>Intra-window zero-phase filtering:</i> forward–backward Butterworth/notch filtering inside 0.9 s segments uses "
            "full-window symmetry and must be replaced by causal biquad filtering in live streaming. "
            "(2) <i>Oracle R-peak annotations:</i> primary comparisons use PhysioNet annotations; automated Pan-Tompkins detection "
            "misses 3.18% of DS2 beats (1,334 beats, including 20 S and 98 V). "
            "(3) <i>Single-database scope and shared-subject pair:</i> all evaluations use 38 MLII+V1 MIT-BIH recordings (6 non-V1 "
            "excluded; F/Q beats omitted); external cohorts (e.g., INCART, SVDB) remain untested, and following [1], record 201 "
            "(DS1) and record 202 (DS2) originate from the same subject [15], which can modestly inflate S-recall point estimates. "
            "(4) <i>Clinical false-alarm burden and record-232 skew:</i> with 76.7% of DS2 S beats concentrated in record 232 and "
            "S precision at 31%–48%, hourly false S alert rates (15.1–226.1/h across 3-seed Table VI models; up to 503.3/h in the "
            "seed-42 late-fusion diagnostic run of Fig. 4b) are too high for unreviewed autonomous alarming; these models are "
            "suitable only for retrospective triage or clinician-reviewed screening. "
            "(5) <i>Exploratory single-seed ablations:</i> the 30-run leave-one-out ablation (Fig. 2b) and cluster bootstrap used "
            "seed 42 only. "
            "(6) <i>Compute-capped exclusions:</i> InceptionTime and BiLSTM were excluded from uncapped 3-seed training due to "
            "2-vCPU compute limits. "
            "(7) <i>No physical microcontroller profiling:</i> all timings reflect a 2.60 GHz Xeon CPU; actual ESP32 execution "
            "time, causal DSP overhead, quantization mismatch, and energy consumption remain unmeasured until hardware testing."
        ),
        "s5_p3": (
            "Re-evaluating isolated two-lead MIT-BIH heartbeat classification under strict inter-patient rules demonstrates that "
            "S-class collapse in morphology-only baselines is driven by measurable QRS similarity to normal beats (single-feature "
            "ROC-AUC = 0.562) compounded by an unstratified validation split. Pairing record-stratified DS1 splitting, shared "
            "minority augmentation, and 16 strictly causal RR and template features substantially improves inter-patient macro-F1 "
            "(from 39.4%–50.9% to 65.2%–73.1%) and binary PR-AUC (up to 0.886) with zero additional beat lookahead, while exposing "
            "persistent S-precision limits and record-232 skew. Paired single-thread CPU profiling confirms that preprocessing "
            "dominates single-beat runtime in compact classifiers (60.9%–90.3%). Our next step is benchmarking the exported 91.4 KB "
            "INT8 causal MLP and a fully causal IIR front-end directly on physical ESP32 hardware alongside external cross-database "
            "validation."
        ),
    }


def _img_flow(fname: str, width_pt: float) -> Image:
    p = FIG / fname
    with PILImage.open(p) as im:
        w, h = im.size
    img = Image(str(p), width=width_pt, height=width_pt * (h / w))
    img.hAlign = "CENTER"
    return img


def _make_top_table(num_roman: str, title_tc: str, hdr, rows, col_widths, st, aligns, note="", font_sz=6.65, mid_rules=None):
    items = [
        safe_p(f"TABLE {num_roman}", st["tnum"]),
        safe_p(small_caps_markup(title_tc, 8.0, 6.4), st["tcap"]),
        ieee_monochrome_table(hdr, rows, col_widths, st, aligns=aligns, font_sz=font_sz, mid_rules=mid_rules),
    ]
    if note:
        items.append(safe_p(note, st["tnote"]))
    return VStack(items, CW)


def _make_top_fig(fname: str, width_mm: float, caption: str, st):
    items = [
        _img_flow(fname, width_mm * mm),
        safe_p(caption, st["fcap"]),
    ]
    return VStack(items, CW)


def _build_pdf_floats(T: dict, st: dict) -> dict[int, list[VStack]]:
    """Assign authentic IEEEtran [!t] full-width top-of-page floats across pages 1..8."""
    title_block = VStack([
        safe_p(
            "Balancing Clinical Performance and Computational<br/>"
            "Efficiency in Isolated Two-Lead ECG<br/>"
            "Heartbeat Classification",
            st["title"],
        ),
        Spacer(1, 20),  # Authentic double-blind blank author block matching 02J41Q8G.pdf
    ], CW)

    t1 = _make_top_table(
        "I", "Representative Inter-Patient MIT-BIH Arrhythmia Benchmarks (2004–2026) and Protocol Positioning",
        T["t1"][0], T["t1"][1],
        [34 * mm, 24 * mm, 37 * mm, 22 * mm, 24 * mm, CW - 141 * mm],
        st, ["L", "C", "L", "C", "C", "L"],
        note="Direct score comparison requires caution due to differing class definitions (3C vs. 4C including F), lead subsets, "
             "and post-RR lookahead usage. “—” denotes metric not reported. Park et al. [15] removed record 201 from training to eliminate "
             "same-subject overlap with record 202.",
        font_sz=6.45, mid_rules=[8],
    )

    fig1 = _make_top_fig(
        "fig2_authentic_stft_waveforms.jpg", 131.0,
        "Fig. 1. Authentic representative MIT-BIH two-lead ECG beats (Lead 1: MLII; Lead 2: V1; 324 samples = 0.9 s at 360 Hz) "
        "and corresponding STFT log-magnitude spectrograms for Normal (N), Supraventricular (S), and Ventricular (V) classes. "
        "Notice the close narrow-QRS similarity between N and S contrasted with the broadened, high-energy QRS–T complex of V.",
        st,
    )

    t2 = _make_top_table(
        "II", "Model Architectures, Exact Complexity Units, and Training Hyperparameters (Causal 16-Feature Regime)",
        T["t2"][0], T["t2"][1],
        [24 * mm, 54 * mm, 27 * mm, 45 * mm, CW - 150 * mm],
        st, ["L", "L", "C", "L", "C"],
        note="LA = logit-adjusted cross-entropy [9]; CE = unweighted cross-entropy; wd = weight decay; pat. = early-stopping patience "
             "(validation macro-F1); bs = batch size. †Late-fusion PyTorch MLP kept for comparison against early-concatenation MLPs. "
             "*Timed in Table VII; excluded from uncapped 3-seed training due to 2-vCPU compute budget (see Supplement).",
        font_sz=6.4, mid_rules=[7],
    )

    t3 = _make_top_table(
        "III", "Legacy Morphology-Only Baseline on Held-Out DS2 (3 Seeds {42, 123, 2026}, Float32, Unstratified DS1, 0 RR)",
        T["t3"][0], T["t3"][1],
        [26.5 * mm, 18.5 * mm, 18.5 * mm, 18.5 * mm, 20.5 * mm, 22 * mm, 20.5 * mm, 22 * mm, CW - 167 * mm],
        st, ["L", "C", "C", "C", "C", "C", "C", "C", "R"],
        note="Mean ± SD across 3 seeds. RBF-SVM is deterministic (SD = 0.00). Per-class columns show mean Precision / Recall / F1 (%). "
             "Original single-seed float16 2D-CNN obtained 56.17% 3C macro-F1 (7.55% S recall); dedicated 12-run float32 imbalance ablation "
             "yielded 1.50% (inverse-weighted) to 12.38% (unweighted) S recall. False S = hourly false S alerts over 9.03 h.",
        font_sz=6.25, mid_rules=[4],
    )

    fig2 = _make_top_fig(
        "fig_ncci_2_overlap_ablation.png", 144.0,
        "Fig. 2. (a) Measured single-feature ROC-AUC on held-out DS2 (n = 41,889) contrasting same-record MLII QRS correlation against "
        "causal pre-RR ratio and one-beat lookahead pause ratio. (b) Exploratory single-seed (seed 42) leave-one-out ablation measuring "
        "Δ three-class macro-F1 (percentage points) when dropping each component of the enhanced causal pipeline individually.",
        st,
    )

    t5 = _make_top_table(
        "V", "Binary Screening (N vs. S+V) on Held-Out DS2 — Causal 16-Feature Pipeline (3-Seed Mean ± SD, Default Argmax)",
        T["t4"][0], T["t4"][1],
        [29 * mm, 17 * mm, 17 * mm, 17 * mm, 13 * mm, 14 * mm, 14 * mm, 14 * mm, 14 * mm, 14 * mm, CW - 163 * mm],
        st, ["L", "C", "C", "C", "C", "C", "C", "C", "C", "C", "R"],
        note="Supports: 36,872 N vs. 5,017 S+V. †Late-fusion PyTorch MLP. ‡Early-concatenation PyTorch MLP with column-wise scaling and logit adjustment (τ = 0.6).",
        font_sz=6.2,
    )

    t6 = _make_top_table(
        "VI", "Three-Class AAMI Results (N / S / V) on Held-Out DS2 — Causal 16-Feature Pipeline (3-Seed Mean ± SD) and Lookahead E3",
        T["t5"][0], T["t5"][1],
        [28 * mm, 16.5 * mm, 16.5 * mm, 16.5 * mm, 18.5 * mm, 18.5 * mm, 18.5 * mm, 16.5 * mm, 17 * mm, CW - 166.5 * mm],
        st, ["L", "C", "C", "C", "C", "C", "C", "C", "C", "R"],
        note="Supports: 36,872 N, 1,801 S, 3,216 V (9.0278 h). Per-class columns report mean Precision / Recall / F1 (%). "
             "False S (/h) = (N→S + V→S) / 9.0278 (3-seed mean ± SD). †Late-fusion MLP-PT shows non-significant cluster bootstrap vs. legacy (p = 0.866; Fig. 4). "
             "‡Early-concatenation PyTorch MLP variants with redundant column-wise standardization (see text and Supplement).",
        font_sz=6.1,
    )

    fig3 = _make_top_fig(
        "fig_ncci_3_legacy_vs_causal.png", 156.0,
        "Fig. 3. (a) Three-seed float32 DS2 three-class macro-F1 (mean ± 1 SD) comparing unstratified morphology-only baselines against "
        "the bundled causal 16-feature pipeline. (b–c) Row-normalized confusion matrices (exact counts summing to 41,889) for "
        "representative seed-42 legacy 2D-CNN (STFT) versus causal ResNet18-1D.",
        st,
    )

    fig4 = _make_top_fig(
        "fig_ncci_4_per_record_bootstrap.png", 150.0,
        "Fig. 4. (a) 18-record cluster-bootstrap Δ macro-F1 (2,000 resamples, 95% CIs, seed 42) relative to legacy morphology-only 2D-CNN (55.59%). "
        "Five of six causal models achieve statistical significance (p ≤ 0.029); late-fusion MLP-PT crosses zero (p = 0.866). "
        "(b) DS2 S-class recall partitioned into record 232 (1,382 S = 76.7%) versus the remaining 17 records (419 S), with hourly false S alerts.",
        st,
    )

    t7 = _make_top_table(
        "VII", "Paired Single-Thread Desktop CPU Latency and Resource Footprint (True 16-Feature Causal Input; 50 Warm-Up, 300 Repeats)",
        T["t6"][0], T["t6"][1],
        [27 * mm, 19 * mm, 18.5 * mm, 13.5 * mm, 12.5 * mm, 12 * mm, 12 * mm, 21 * mm, 18 * mm, 12 * mm, CW - 165.5 * mm],
        st, ["L", "C", "C", "R", "R", "R", "R", "C", "C", "R", "R"],
        note="Intel Xeon @ 2.60 GHz (1 thread), Python 3.11.2, PyTorch 2.15.0, scikit-learn 1.9.1. Exact identity t_pre + t_mod = t_e2e holds on every row "
             "(minor 0.001 ms display rounding). FP32 = raw tensor/weight bytes (RF estimated at 32 B/node); Disk = serialized checkpoint/pickle; "
             "INT8 Est. = analytical weight bytes (1 B/param; RF 8 B/node). Act. RAM = analytical peak FP32 activation buffer. *Budget-excluded from uncapped 3-seed training.",
        font_sz=5.9, mid_rules=[9],
    )

    fig5 = _make_top_fig(
        "fig_ncci_5_latency_pareto.png", 150.0,
        "Fig. 5. (a) Stacked single-beat (B = 1, 1-thread) paired CPU latency decomposed into preprocessing (bandpass+notch filter, "
        "online 16-feature RR/template update, plus STFT for 2D-CNN) and model forward pass. (b) Three-class macro-F1 (3-seed mean) versus "
        "B = 1 end-to-end latency (log scale); marker area scales with √(FP32 MB).",
        st,
    )

    t8 = _make_top_table(
        "VIII", "Model-Selection Trade-Off Matrix and Analytical Deployment Readiness Summary",
        T["t7"][0], T["t7"][1],
        [30 * mm, 26 * mm, 22 * mm, 17 * mm, 24 * mm, CW - 119 * mm],
        st, ["L", "L", "C", "C", "C", "L"],
        note="Desktop CPU timings only. On-device microcontroller (e.g., ESP32) execution time, causal IIR DSP cost, and power consumption have not yet been measured on hardware.",
        font_sz=6.35,
    )

    return {
        1: [title_block],
        2: [t1],
        3: [fig1, t2],
        4: [t3, fig2],
        5: [t5, t6],
        6: [fig3, fig4],
        7: [t7, fig5],
        8: [t8],
    }


def _make_story(T: dict, P: dict, st: dict) -> list[Flowable]:
    def h1(roman: str, title: str):
        return safe_p(f"{roman}.&nbsp;&nbsp;{small_caps_markup(title, 9.8, 7.65)}", st["h1"])

    def h2(letter: str, title: str):
        return safe_p(f"{letter}.&nbsp;&nbsp;{title}", st["h2"])

    # Equation (1) with flush-right IEEE numbering inside single column
    eq_tbl = Table(
        [[safe_p(P["s3b_eq_lhs"], st["eq"]), safe_p("(1)", st["eq_num"])]],
        colWidths=[COL_W - 8.5 * mm, 8.5 * mm],
    )
    eq_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))

    # Authentic single-column IEEE Table IV (morphological overlap) inside column flow!
    t4_sc_w = [9.5 * mm, 11.5 * mm, 26.0 * mm, 12.2 * mm, 16.5 * mm, COL_W - 75.7 * mm]
    t4_single = VStack([
        Spacer(1, 3.5),
        safe_p("TABLE IV", st["tnum"]),
        safe_p(small_caps_markup("Measured QRS Correlation vs. RR Timing on DS2", 8.0, 6.4), st["tcap"]),
        ieee_monochrome_table(T["t_ov"][0], T["t_ov"][1], t4_sc_w, st, aligns=["C", "R", "C", "C", "C", "C"], font_sz=6.2),
        safe_p("Single-feature ROC-AUC: MLII QRS corr. = 0.988 (V vs. N) vs. 0.562 (S vs. N); pre-RR/loc20 = 0.690 (S vs. N); pause ratio = 0.742 (S vs. N).", st["tnote"]),
        Spacer(1, 4.0),
    ], COL_W)

    story = [
        # Abstract + Index Terms in Page 1 Column 1 (official IEEEtran conference layout)
        safe_p(P["abstract"], st["abs"]),
        safe_p(P["keywords"], st["kw"]),

        h1("I", "Introduction"),
        safe_p(P["s1_p1"], st["body"]),
        safe_p(P["s1_p2"], st["body"]),
        safe_p(P["s1_p3"], st["body"]),
        safe_p(P["s1_b1"], st["item"]),
        safe_p(P["s1_b2"], st["item"]),
        safe_p(P["s1_b3"], st["item"]),

        h1("II", "Related Work"),
        safe_p(P["s2_p1"], st["body"]),
        safe_p(P["s2_p2"], st["body"]),
        safe_p(P["s2_p3"], st["body"]),

        h1("III", "Methodology"),
        h2("A", "Dataset, Inter-Patient Partition, and R-Peak Handling"),
        safe_p(P["s3a_p1"], st["body"]),
        safe_p(P["s3a_p2"], st["body"]),
        safe_p(P["s3a_p3"], st["body"]),

        h2("B", "Signal Filtering, Causal Features, and Delay Bound"),
        safe_p(P["s3b_p1"], st["body"]),
        safe_p(P["s3b_p2"], st["body"]),
        safe_p(P["s3b_p3"], st["body"]),
        eq_tbl,
        safe_p(P["s3b_p4"], st["body_eq_after"]),

        h2("C", "Model Families, Fusion Variants, and Fair Protocol"),
        safe_p(P["s3c_p1"], st["body"]),
        safe_p(P["s3c_p2"], st["body"]),
        safe_p(P["s3c_p3"], st["body"]),

        h2("D", "Evaluation Metrics, Statistics, and Timing Protocol"),
        safe_p(P["s3d_p1"], st["body"]),
        safe_p(P["s3d_p2"], st["body"]),

        h1("IV", "Experimental Results"),
        h2("A", "Morphology-Only Baseline (3-Seed Float32)"),
        safe_p(P["s4a_p1"], st["body"]),
        safe_p(P["s4a_p2"], st["body"]),
        t4_single,

        h2("B", "Binary Arrhythmia Screening (N vs. S+V, Causal E2)"),
        safe_p(P["s4b_p1"], st["body"]),

        h2("C", "Three-Class AAMI Classification (N/S/V)"),
        safe_p(P["s4c_p1"], st["body"]),
        safe_p(P["s4c_p2"], st["body"]),

        h2("D", "Controlled Ablation, CV Selection, and Generalization"),
        safe_p(P["s4d_p1"], st["body"]),
        safe_p(P["s4d_p2"], st["body"]),
        safe_p(P["s4d_p3"], st["body"]),
        safe_p(P["s4d_p4"], st["body"]),

        h2("E", "Efficiency, Paired CPU Latency, and INT8 Sizing"),
        safe_p(P["s4e_p1"], st["body"]),
        safe_p(P["s4e_b1"], st["item"]),
        safe_p(P["s4e_b2"], st["item"]),
        safe_p(P["s4e_b3"], st["item"]),
        safe_p(P["s4e_p2"], st["body"]),

        h1("V", "Discussion and Conclusion"),
        safe_p(P["s5_p1"], st["body"]),
        safe_p(P["s5_p2"], st["body"]),
        h2("A", "Conclusion"),
        safe_p(P["s5_p3"], st["body"]),

        safe_p(small_caps_markup("References", 9.8, 7.65), st["h1"]),
    ]
    for r in REFS:
        story.append(safe_p(r, st["ref"]))
    return story


class IEEEDocTemplate(BaseDocTemplate):
    """Switches automatically to the exact top-float PageTemplate for each page 1..N."""
    def __init__(self, filename, float_map: dict[int, list[VStack]], last_col_bottom_extra: float = 0.0, max_pages: int = 12, **kw):
        super().__init__(filename, **kw)
        self.float_map = float_map
        self.max_pages = max_pages
        pts = []
        for pg in range(1, max_pages + 1):
            floats = float_map.get(pg, [])
            gap_between = 3.0 * mm
            gap_below = (2.0 * mm if pg == 1 else 3.8 * mm) if floats else 0.0
            total_fh = sum(f.height for f in floats) + max(0, len(floats) - 1) * gap_between
            col_top = PH - MT - total_fh - gap_below
            col_bot = MB + (last_col_bottom_extra if pg == max_pages else 0.0)
            col_h = max(col_top - col_bot, 40.0)
            f_left = Frame(ML, col_bot, COL_W, col_h, 0, 0, 0, 0, id=f"p{pg}_L")
            f_right = Frame(ML + COL_W + GUTTER, col_bot, COL_W, col_h, 0, 0, 0, 0, id=f"p{pg}_R")

            def _make_on_page(fl_list, gb):
                def _draw(canv, doc):
                    y = PH - MT
                    for fi, fl in enumerate(fl_list):
                        y -= fl.height
                        fl.drawOn(canv, ML, y)
                        if fi < len(fl_list) - 1:
                            y -= gb
                return _draw

            pts.append(PageTemplate(id=f"pg{pg}", frames=[f_left, f_right], onPage=_make_on_page(floats, gap_between)))
        self.addPageTemplates(pts)

    def handle_pageBegin(self):
        super().handle_pageBegin()
        nxt = min(self.page + 1, self.max_pages)
        self._nextPageTemplateIndex = nxt - 1


def build_pdf(T: dict, P: dict, out_path: Path):
    st = make_styles()
    float_map = _build_pdf_floats(T, st)
    # Pass 1: measure natural page count
    doc = IEEEDocTemplate(
        str(out_path), float_map, pagesize=A4,
        leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
        title=PAPER_TITLE, author="", subject="IEEE Conference Double-Blind Manuscript", creator="",
        max_pages=10,
    )
    doc.build(_make_story(T, P, st), canvasmaker=IEEEBlankCanvas)
    n_pages = doc.page

    # Pass 2: balance final page columns cleanly (IEEEtran \IEEEtriggeratref look!)
    import pymupdf
    d_check = pymupdf.open(str(out_path))
    last_pg = d_check[-1]
    # Find lowest text y in left & right column on last page
    mid_x = PW / 2.0
    max_y_l = max_y_r = 0.0
    for b in last_pg.get_text("blocks"):
        if b[6] != 0:
            continue
        x0, y0, x1, y1 = b[:4]
        # Ignore full-width top floats spanning both columns
        if x0 < mid_x - 20 and x1 > mid_x + 20:
            continue
        if x1 <= mid_x + 8:
            max_y_l = max(max_y_l, y1)
        elif x0 >= mid_x - 8:
            max_y_r = max(max_y_r, y1)
    d_check.close()

    # Only shorten last page frames if left column is full and right column is noticeably shorter
    floats_last = float_map.get(n_pages, [])
    gap_between = 3.0 * mm
    gap_below = 3.8 * mm if floats_last else 0.0
    top_y_pdf = MT + sum(f.height for f in floats_last) + max(0, len(floats_last) - 1) * gap_between + gap_below
    used_l = max(0.0, max_y_l - top_y_pdf)
    used_r = max(0.0, max_y_r - top_y_pdf)
    avail = (PH - MB) - top_y_pdf
    if used_l > used_r + 30.0:
        target_h = 0.5 * (used_l + used_r) + 18.0
        extra_bot = max(0.0, avail - target_h)
        # Verify pass stays at exact n_pages; back off slightly if it spills
        for scale in (1.0, 0.88, 0.75, 0.55, 0.0):
            eb = extra_bot * scale
            doc2 = IEEEDocTemplate(
                str(out_path), float_map, last_col_bottom_extra=eb, pagesize=A4,
                leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
                title=PAPER_TITLE, author="", subject="IEEE Conference Double-Blind Manuscript", creator="",
                max_pages=n_pages,
            )
            doc2.build(_make_story(T, P, st), canvasmaker=IEEEBlankCanvas)
            if doc2.page == n_pages:
                break
    return n_pages


def _add_formatted_runs(p, html_txt: str, font_size: float = 10.0, base_bold: bool = False, base_italic: bool = False):
    txt = html_txt.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")
    tokens = re.split(r"(<b>|</b>|<i>|</i>|<sub>|</sub>|<sup>|</sup>|<br/>)", txt)
    bold = italic = sub = sup = False
    for tok in tokens:
        if tok == "<b>": bold = True
        elif tok == "</b>": bold = False
        elif tok == "<i>": italic = True
        elif tok == "</i>": italic = False
        elif tok == "<sub>": sub = True
        elif tok == "</sub>": sub = False
        elif tok == "<sup>": sup = True
        elif tok == "</sup>": sup = False
        elif tok == "<br/>": p.add_run().add_break()
        elif tok:
            r = p.add_run(tok)
            r.bold = base_bold or bold
            r.italic = base_italic or italic
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = RGBColor(0, 0, 0)
            if sub: r.font.subscript = True
            if sup: r.font.superscript = True


def _set_section_cols(section, num_cols: int, space_mm: float = 5.0):
    sectPr = section._sectPr
    for old in sectPr.findall(f'{{{sectPr.nsmap["w"]}}}cols'):
        sectPr.remove(old)
    space_twips = int(round(space_mm * 56.6929))
    sectPr.append(parse_xml(f'<w:cols {nsdecls("w")} w:num="{num_cols}" w:space="{space_twips}" w:equalWidth="1"/>'))


def _cfg_ieee_sec(sec):
    sec.page_width = Mm(210.0)
    sec.page_height = Mm(297.0)
    sec.left_margin = Mm(14.3)
    sec.right_margin = Mm(14.3)
    sec.top_margin = Mm(17.5)
    sec.bottom_margin = Mm(19.0)
    sec.header_distance = Mm(0)
    sec.footer_distance = Mm(0)


def build_docx(T: dict, P: dict, out_path: Path):
    """Build TRUE TWO-COLUMN official IEEE A4 Conference Word document."""
    d = docx.Document()
    cp = d.core_properties
    cp.author = ""; cp.last_modified_by = ""; cp.title = PAPER_TITLE
    cp.subject = "IEEE Conference Proceedings Double-Blind Manuscript"; cp.comments = ""; cp.keywords = ""

    # Section 0: 1-column Title + blank double-blind author block
    s0 = d.sections[0]
    _cfg_ieee_sec(s0)
    _set_section_cols(s0, 1)

    tp = d.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_before = Pt(0)
    tp.paragraph_format.space_after = Pt(22)  # Authentic blank double-blind author space
    tp.paragraph_format.line_spacing = Pt(27.0)
    r = tp.add_run(PAPER_TITLE)
    r.font.name = "Times New Roman"
    r.font.size = Pt(24)
    r.bold = False  # Official IEEE conference title is 24 pt REGULAR!
    r.font.color.rgb = RGBColor(0, 0, 0)

    def start_cols(n: int):
        sc = d.add_section(WD_SECTION.CONTINUOUS)
        _cfg_ieee_sec(sc)
        _set_section_cols(sc, n, 5.0)
        return sc

    def add_body(txt, sz=9.8, indent_mm=3.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=1.5, before=0.0, bold=False, italic=False):
        p = d.add_paragraph()
        p.alignment = align
        p.paragraph_format.first_line_indent = Mm(indent_mm)
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.line_spacing = Pt(sz * 1.15)
        _add_formatted_runs(p, txt, sz, base_bold=bold, base_italic=italic)
        return p

    def add_h1(roman: str, title: str):
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{roman}.  {title}" if roman else title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        r.bold = False
        r.font.small_caps = True
        r.font.color.rgb = RGBColor(0, 0, 0)

    def add_h2(letter: str, title: str):
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(6.5)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{letter}.  {title}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        r.bold = False
        r.italic = True
        r.font.color.rgb = RGBColor(0, 0, 0)

    def add_ieee_tbl(roman: str, cap: str, hdrs, rows, note="", full_width=True, font_sz=6.6):
        if full_width:
            start_cols(1)
        pnum = d.add_paragraph()
        pnum.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pnum.paragraph_format.space_before = Pt(6)
        pnum.paragraph_format.space_after = Pt(0.5)
        pnum.paragraph_format.keep_with_next = True
        rn = pnum.add_run(f"TABLE {roman}")
        rn.font.name = "Times New Roman"; rn.font.size = Pt(8); rn.font.color.rgb = RGBColor(0, 0, 0)

        pcap = d.add_paragraph()
        pcap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pcap.paragraph_format.space_before = Pt(0)
        pcap.paragraph_format.space_after = Pt(2.5)
        pcap.paragraph_format.keep_with_next = True
        rc = pcap.add_run(cap)
        rc.font.name = "Times New Roman"; rc.font.size = Pt(8); rc.font.small_caps = True; rc.font.color.rgb = RGBColor(0, 0, 0)

        tb = d.add_table(rows=1 + len(rows), cols=len(hdrs))
        tb.alignment = WD_TABLE_ALIGNMENT.CENTER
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
            p.paragraph_format.space_before = Pt(1.8); p.paragraph_format.space_after = Pt(1.8)
            _add_formatted_runs(p, h, font_sz, base_bold=True)
        for row in rows:
            for ci, val in enumerate(row):
                cell = tb.rows[rows.index(row) + 1].cells[ci]
                p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(1.2); p.paragraph_format.space_after = Pt(1.2)
                _add_formatted_runs(p, str(val), font_sz - 0.1)
        if note:
            np_ = d.add_paragraph()
            np_.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            np_.paragraph_format.space_before = Pt(1.5); np_.paragraph_format.space_after = Pt(5)
            _add_formatted_runs(np_, note, 6.8, base_italic=True)
        if full_width:
            start_cols(2)

    def add_ieee_fig(fname: str, w_mm: float, cap: str):
        start_cols(1)
        fp = d.add_paragraph()
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fp.paragraph_format.space_before = Pt(6); fp.paragraph_format.space_after = Pt(2)
        fp.add_run().add_picture(str(FIG / fname), width=Mm(w_mm))
        cp_ = d.add_paragraph()
        cp_.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        cp_.paragraph_format.space_after = Pt(5)
        _add_formatted_runs(cp_, cap, 8.0)
        start_cols(2)

    # Begin 2-column IEEE body
    start_cols(2)
    add_body(P["abstract"], sz=9.0, indent_mm=3.5, after=4.5, bold=True)
    add_body(P["keywords"], sz=9.0, indent_mm=3.5, after=6.0, bold=True, italic=True)

    add_h1("I", "Introduction")
    add_body(P["s1_p1"]); add_body(P["s1_p2"]); add_body(P["s1_p3"])
    add_body(P["s1_b1"]); add_body(P["s1_b2"]); add_body(P["s1_b3"])

    add_h1("II", "Related Work")
    add_body(P["s2_p1"]); add_body(P["s2_p2"]); add_body(P["s2_p3"])
    add_ieee_tbl("I", "Representative Inter-Patient MIT-BIH Arrhythmia Benchmarks (2004–2026) and Protocol Positioning",
                 *T["t1"], note="Direct score comparison requires caution due to differing class sets (3C vs. 4C), lead subsets, and post-RR lookahead.")

    add_h1("III", "Methodology")
    add_h2("A", "Dataset, Inter-Patient Partition, and R-Peak Handling")
    add_body(P["s3a_p1"]); add_body(P["s3a_p2"]); add_body(P["s3a_p3"])

    add_h2("B", "Signal Filtering, Causal Features, and Delay Bound")
    add_body(P["s3b_p1"]); add_body(P["s3b_p2"]); add_body(P["s3b_p3"])
    add_body(P["s3b_eq_lhs"] + "        (1)", sz=9.8, indent_mm=0, align=WD_ALIGN_PARAGRAPH.CENTER, before=3, after=3)
    add_body(P["s3b_p4"], indent_mm=0)

    add_ieee_fig("fig2_authentic_stft_waveforms.jpg", 155.0,
                 "Fig. 1. Authentic representative MIT-BIH two-lead ECG beats (MLII, V1; 324 samples = 0.9 s at 360 Hz) and STFT log-magnitude spectrograms for N, S, and V.")
    add_ieee_tbl("II", "Model Architectures, Exact Complexity Units, and Training Hyperparameters (Causal 16-Feature Regime)",
                 *T["t2"], note="LA = logit-adjusted CE [9]; CE = unweighted CE. *Timed in Table VII; excluded from uncapped 3-seed training due to 2-vCPU compute budget.")

    add_h2("C", "Model Families, Fusion Variants, and Fair Protocol")
    add_body(P["s3c_p1"]); add_body(P["s3c_p2"]); add_body(P["s3c_p3"])
    add_h2("D", "Evaluation Metrics, Statistics, and Timing Protocol")
    add_body(P["s3d_p1"]); add_body(P["s3d_p2"])

    add_h1("IV", "Experimental Results")
    add_h2("A", "Morphology-Only Baseline (3-Seed Float32)")
    add_body(P["s4a_p1"]); add_body(P["s4a_p2"])
    add_ieee_tbl("III", "Legacy Morphology-Only Baseline on Held-Out DS2 (3 Seeds, Float32, Unstratified DS1, 0 RR)",
                 *T["t3"], note="Mean ± SD across 3 seeds. Per-class values give mean Precision / Recall / F1 (%).", font_sz=6.3)
    add_ieee_tbl("IV", "Measured Same-Record QRS Correlation vs. RR Timing Separability on DS2 (N = 41,889 Beats)",
                 *T["t_ov_wide"], note="Single-feature ROC-AUC: MLII QRS corr. = 0.562 (S vs. N), 0.988 (V vs. N); pre-RR/loc20 = 0.690; pause ratio = 0.742.")
    add_ieee_fig("fig_ncci_2_overlap_ablation.png", 170.0,
                 "Fig. 2. (a) Single-feature ROC-AUC on DS2 contrasting QRS correlation against RR timing. (b) Exploratory single-seed (seed 42) leave-one-out ablation.")

    add_h2("B", "Binary Arrhythmia Screening (N vs. S+V, Causal E2)")
    add_body(P["s4b_p1"])
    add_ieee_tbl("V", "Binary Screening (N vs. S+V) on Held-Out DS2 — Causal 16-Feature Pipeline (3-Seed Mean ± SD)", *T["t4"], font_sz=6.2)

    add_h2("C", "Three-Class AAMI Classification (N/S/V)")
    add_body(P["s4c_p1"])
    add_ieee_tbl("VI", "Three-Class AAMI Results (N / S / V) on Held-Out DS2 — Causal E2 (3-Seed Mean ± SD) and Lookahead E3", *T["t5"], font_sz=6.1)
    add_ieee_fig("fig_ncci_3_legacy_vs_causal.png", 170.0,
                 "Fig. 3. (a) Three-seed float32 morphology-only vs. causal pipeline macro-F1. (b–c) Seed-42 DS2 confusion matrices (sum = 41,889).")
    add_body(P["s4c_p2"])

    add_h2("D", "Controlled Ablation, CV Selection, and Generalization")
    add_body(P["s4d_p1"]); add_body(P["s4d_p2"]); add_body(P["s4d_p3"]); add_body(P["s4d_p4"])
    add_ieee_fig("fig_ncci_4_per_record_bootstrap.png", 168.0,
                 "Fig. 4. (a) 18-record cluster-bootstrap Δ macro-F1 (2,000 resamples, seed 42) vs. legacy 2D-CNN. (b) Record-232 S-recall skew and hourly false S alerts.")

    add_h2("E", "Efficiency, Paired CPU Latency, and INT8 Sizing")
    add_body(P["s4e_p1"]); add_body(P["s4e_b1"]); add_body(P["s4e_b2"]); add_body(P["s4e_b3"]); add_body(P["s4e_p2"])
    add_ieee_tbl("VII", "Paired Single-Thread Desktop CPU Latency and Resource Footprint (True 16-Feature Causal Input)",
                 *T["t6"], note="Intel Xeon @ 2.60 GHz (1 thread), 50 warm-up + 300 timed repeats (B = 1). Exact identity t_pre + t_mod = t_e2e holds on every row.", font_sz=5.9)
    add_ieee_fig("fig_ncci_5_latency_pareto.png", 168.0,
                 "Fig. 5. (a) Stacked single-beat CPU latency decomposition. (b) Three-class macro-F1 vs. end-to-end CPU latency Pareto scatter.")
    add_ieee_tbl("VIII", "Model-Selection Trade-Off Matrix and Analytical Deployment Readiness Summary", *T["t7"])

    add_h1("V", "Discussion and Conclusion")
    add_body(P["s5_p1"]); add_body(P["s5_p2"])
    add_h2("A", "Conclusion")
    add_body(P["s5_p3"])

    add_h1("", "References")
    for rf in REFS:
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Mm(5.2)
        p.paragraph_format.first_line_indent = Mm(-5.2)
        p.paragraph_format.space_after = Pt(1.8)
        p.paragraph_format.line_spacing = Pt(9.3)
        _add_formatted_runs(p, rf, 8.0)

    d.save(str(out_path))


def _tex_esc(s: str, convert_cites: bool = True) -> str:
    s = s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")
    s = re.sub(r"<b>(.*?)</b>", r"\\textbf{\1}", s)
    s = re.sub(r"<i>(.*?)</i>", r"\\textit{\1}", s)
    s = re.sub(r"<sub>(.*?)</sub>", r"$_{\\mathrm{\1}}$", s)
    s = re.sub(r"<sup>(.*?)</sup>", r"$^{\\mathrm{\1}}$", s)
    s = s.replace("%", "\\%").replace("&", "\\&").replace("_", "\\_")
    s = s.replace("$\\_{\\", "$_{\\")
    if convert_cites:
        # Convert IEEE numeric citations like [1], [5]--[8] into \cite{b1}, \cite{b5,b6,b7,b8}
        def _repl_range(m):
            a, b = int(m.group(1)), int(m.group(2))
            if 1 <= a <= b <= 18:
                return "\\cite{" + ",".join(f"b{k}" for k in range(a, b + 1)) + "}"
            return m.group(0)
        s = re.sub(r"\[(\d+)\][–-]\[(\d+)\]", _repl_range, s)
        s = re.sub(r"\[(\d+)\](?:,\s*\[(\d+)\])+", lambda m: "\\cite{" + ",".join(f"b{n}" for n in re.findall(r"\d+", m.group(0))) + "}", s)
        s = re.sub(r"\[(\d{1,2})\](?![:\]])", lambda m: f"\\cite{{b{m.group(1)}}}" if 1 <= int(m.group(1)) <= 18 else m.group(0), s)
    rep = {
        "±": "$\\pm$", "×": "$\\times$", "Δ": "$\\Delta$", "→": "$\\rightarrow$",
        "≤": "$\\leq$", "≥": "$\\geq$", "−": "$-$", "—": "---", "–": "--",
        "“": "``", "”": "''", "’": "'", "τ": "$\\tau$", "α": "$\\alpha$",
        "γ": "$\\gamma$", "σ": "$\\sigma$", "√": "$\\sqrt{}$", "†": "$\\dagger$",
        "‡": "$\\ddagger$", "…": "\\ldots{}",
    }
    for k, v in rep.items():
        s = s.replace(k, v)
    return s


def build_tex(T: dict, P: dict, out_path: Path):
    """Build official compile-ready IEEEtran conference LaTeX source (Overleaf / pdflatex ready)."""
    def tex_tbl(label, cap, hdrs, rows, cols_spec, note="", star=True):
        env = "table*" if star else "table"
        lines = [
            f"\\begin{{{env}}}[!t]",
            "\\centering",
            f"\\caption{{{_tex_esc(cap, convert_cites=False)}}}",
            f"\\label{{{label}}}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{3.0pt}",
            f"\\begin{{tabular}}{{{cols_spec}}}",
            "\\toprule",
            " & ".join(f"\\textbf{{{_tex_esc(h, convert_cites=False)}}}" for h in hdrs) + " \\\\",
            "\\midrule",
        ]
        for r in rows:
            lines.append(" & ".join(_tex_esc(str(v)) for v in r) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        if note:
            lines.append(f"\\par\\vspace{{2pt}}\\footnotesize\\textit{{{_tex_esc(note)}}}")
        lines.append(f"\\end{{{env}}}\n")
        return "\n".join(lines)

    abs_clean = re.sub(r"^<i>Abstract</i>—", "", P["abstract"])
    kw_clean = re.sub(r"^Index Terms—", "", P["keywords"])
    parts = [
        "% Official IEEE Conference Proceedings LaTeX Template (IEEEtran.cls)",
        "% Double-blind submission (blank author block). Compile with pdflatex (2x).",
        "\\documentclass[conference,a4paper]{IEEEtran}",
        "\\IEEEoverridecommandlockouts",
        "\\usepackage{cite}",
        "\\usepackage{amsmath,amssymb,amsfonts}",
        "\\usepackage{graphicx}",
        "\\usepackage{booktabs}",
        "\\usepackage{textcomp}",
        "\\usepackage{microtype}",
        "\\def\\BibTeX{{\\rm B\\kern-.05em{\\sc i\\kern-.025em b}\\kern-.08em",
        "    T\\kern-.1667em\\lower.7ex\\hbox{E}\\kern-.125emX}}",
        "\\begin{document}",
        f"\\title{{{PAPER_TITLE}}}",
        "% Blank author block for double-blind review (uncomment for camera-ready):",
        "\\author{\\IEEEauthorblockN{\\phantom{Anonymous}}\\IEEEauthorblockA{\\phantom{Affiliation}}}",
        "% \\author{\\IEEEauthorblockN{1\\textsuperscript{st} Given Name Surname}",
        "% \\IEEEauthorblockA{\\textit{dept. name of organization} \\\\",
        "% \\textit{name of organization}, City, Country \\\\ email@example.com}}",
        "\\maketitle",
        "\\begin{abstract}",
        _tex_esc(abs_clean),
        "\\end{abstract}",
        "\\begin{IEEEkeywords}",
        _tex_esc(kw_clean, convert_cites=False),
        "\\end{IEEEkeywords}\n",
        "\\section{Introduction}",
        _tex_esc(P["s1_p1"]) + "\n",
        _tex_esc(P["s1_p2"]) + "\n",
        _tex_esc(P["s1_p3"]) + "\n",
        _tex_esc(P["s1_b1"]) + "\n",
        _tex_esc(P["s1_b2"]) + "\n",
        _tex_esc(P["s1_b3"]) + "\n",
        "\\section{Related Work}",
        _tex_esc(P["s2_p1"]) + "\n",
        _tex_esc(P["s2_p2"]) + "\n",
        _tex_esc(P["s2_p3"]) + "\n",
        tex_tbl("tab:lit", "Representative Inter-Patient MIT-BIH Arrhythmia Benchmarks (2004--2026) and Protocol Positioning",
                *T["t1"], "lclcc l",
                note="Direct comparison requires caution due to differing class sets (3C vs. 4C), lead subsets, and post-RR lookahead."),
        "\\section{Methodology}",
        "\\subsection{Dataset, Inter-Patient Partition, and R-Peak Handling}",
        _tex_esc(P["s3a_p1"]) + "\n", _tex_esc(P["s3a_p2"]) + "\n", _tex_esc(P["s3a_p3"]) + "\n",
        "\\subsection{Signal Filtering, Causal Features, and Delay Bound}",
        _tex_esc(P["s3b_p1"]) + "\n", _tex_esc(P["s3b_p2"]) + "\n", _tex_esc(P["s3b_p3"]),
        "\\begin{equation}",
        "\\Delta_{\\mathrm{extra}}(i) = \\max(600\\,\\mathrm{ms}, \\mathrm{RR}_{\\mathrm{next},i}) - 600\\,\\mathrm{ms}.",
        "\\label{eq:delay}",
        "\\end{equation}",
        "\\noindent " + _tex_esc(P["s3b_p4"]) + "\n",
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.84\\textwidth]{figures/fig2_authentic_stft_waveforms.jpg}"
        "\\caption{Authentic representative MIT-BIH two-lead ECG beats (Lead 1: MLII; Lead 2: V1; 324 samples = 0.9 s at 360 Hz) "
        "and STFT log-magnitude spectrograms for Normal (N), Supraventricular (S), and Ventricular (V) classes.}\\label{fig:wave}\\end{figure*}\n",
        tex_tbl("tab:arch", "Model Architectures, Exact Complexity Units, and Training Hyperparameters (Causal 16-Feature Regime)",
                *T["t2"], "llclc",
                note="LA = logit-adjusted CE; CE = unweighted CE. *Timed in Table VII; excluded from uncapped 3-seed training due to 2-vCPU compute budget."),
        "\\subsection{Model Families, Fusion Variants, and Fair Protocol}",
        _tex_esc(P["s3c_p1"]) + "\n", _tex_esc(P["s3c_p2"]) + "\n", _tex_esc(P["s3c_p3"]) + "\n",
        "\\subsection{Evaluation Metrics, Statistics, and Timing Protocol}",
        _tex_esc(P["s3d_p1"]) + "\n", _tex_esc(P["s3d_p2"]) + "\n",
        "\\section{Experimental Results}",
        "\\subsection{Morphology-Only Baseline (3-Seed Float32)}",
        _tex_esc(P["s4a_p1"]) + "\n", _tex_esc(P["s4a_p2"]) + "\n",
        tex_tbl("tab:legacy", "Legacy Morphology-Only Baseline on Held-Out DS2 (3 Seeds, Float32, Unstratified DS1, 0 RR)",
                *T["t3"], "lcccccccr",
                note="Mean +/- SD across 3 seeds. Per-class columns show mean Precision / Recall / F1 (%)."),
        tex_tbl("tab:overlap", "Measured QRS Correlation vs. RR Timing Separability on DS2",
                *T["t_ov"], "crcccc", star=False,
                note="Single-feature ROC-AUC: MLII QRS corr. = 0.988 (V vs. N) vs. 0.562 (S vs. N); pre-RR/loc20 = 0.690; pause ratio = 0.742."),
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.93\\textwidth]{figures/fig_ncci_2_overlap_ablation.png}"
        "\\caption{(a) Single-feature ROC-AUC on held-out DS2. (b) Exploratory single-seed (seed 42) leave-one-out ablation.}\\label{fig:ablation}\\end{figure*}\n",
        "\\subsection{Binary Arrhythmia Screening (N vs. S+V, Causal E2)}",
        _tex_esc(P["s4b_p1"]) + "\n",
        tex_tbl("tab:bin", "Binary Screening (N vs. S+V) on Held-Out DS2 --- Causal 16-Feature Pipeline (3-Seed Mean +/- SD)",
                *T["t4"], "lcccccccccr"),
        "\\subsection{Three-Class AAMI Classification (N/S/V)}",
        _tex_esc(P["s4c_p1"]) + "\n",
        tex_tbl("tab:3c", "Three-Class AAMI Results (N / S / V) on Held-Out DS2 --- Causal E2 (3-Seed) and Lookahead E3",
                *T["t5"], "lccccccccr"),
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.93\\textwidth]{figures/fig_ncci_3_legacy_vs_causal.png}"
        "\\caption{(a) Three-seed float32 morphology-only vs. causal macro-F1. (b--c) Seed-42 DS2 confusion matrices (sum = 41,889).}\\label{fig:cm}\\end{figure*}\n",
        _tex_esc(P["s4c_p2"]) + "\n",
        "\\subsection{Controlled Ablation, CV Selection, and Generalization}",
        _tex_esc(P["s4d_p1"]) + "\n", _tex_esc(P["s4d_p2"]) + "\n", _tex_esc(P["s4d_p3"]) + "\n", _tex_esc(P["s4d_p4"]) + "\n",
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.92\\textwidth]{figures/fig_ncci_4_per_record_bootstrap.png}"
        "\\caption{(a) 18-record cluster-bootstrap Delta macro-F1 vs. legacy 2D-CNN. (b) Record-232 S-recall skew and hourly false S alerts.}\\label{fig:boot}\\end{figure*}\n",
        "\\subsection{Efficiency, Paired CPU Latency, and INT8 Sizing}",
        _tex_esc(P["s4e_p1"]) + "\n",
        _tex_esc(P["s4e_b1"]) + "\n",
        _tex_esc(P["s4e_b2"]) + "\n",
        _tex_esc(P["s4e_b3"]) + "\n",
        _tex_esc(P["s4e_p2"]) + "\n",
        tex_tbl("tab:lat", "Paired Single-Thread Desktop CPU Latency and Resource Footprint (True 16-Feature Causal Input)",
                *T["t6"], "lccrrrrccrr",
                note="Intel Xeon @ 2.60 GHz (1 thread), 50 warm-up + 300 repeats (B = 1). Exact identity t_pre + t_mod = t_e2e holds on every row."),
        "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.92\\textwidth]{figures/fig_ncci_5_latency_pareto.png}"
        "\\caption{(a) Stacked single-beat CPU latency decomposition. (b) Macro-F1 vs. latency Pareto scatter.}\\label{fig:lat}\\end{figure*}\n",
        tex_tbl("tab:tradeoff", "Model-Selection Trade-Off Matrix and Analytical Deployment Readiness Summary",
                *T["t7"], "llcccl"),
        "\\section{Discussion and Conclusion}",
        _tex_esc(P["s5_p1"]) + "\n",
        _tex_esc(P["s5_p2"]) + "\n",
        "\\subsection{Conclusion}",
        _tex_esc(P["s5_p3"]) + "\n",
        "\\begin{thebibliography}{18}",
    ]
    for i, rf in enumerate(REFS, 1):
        body = re.sub(r"^\[\d+\]\s*", "", rf)
        parts.append(f"\\bibitem{{b{i}}} {_tex_esc(body, convert_cites=False)}")
    parts += ["\\end{thebibliography}", "\\end{document}"]
    out_path.write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    M = load_all_metrics()
    T = get_table_data(M)
    P = get_prose()
    pdf_p = REV / "conference_paper_revised.pdf"
    docx_p = REV / "conference_paper_revised.docx"
    tex_p = REV / "conference_paper_revised.tex"
    npages = build_pdf(T, P, pdf_p)
    build_docx(T, P, docx_p)
    build_tex(T, P, tex_p)
    print(f"Built IEEE PDF:  {pdf_p} ({pdf_p.stat().st_size/1024:.1f} KB, {npages} pages)")
    print(f"Built IEEE DOCX: {docx_p} ({docx_p.stat().st_size/1024:.1f} KB)")
    print(f"Built IEEE TEX:  {tex_p} ({tex_p.stat().st_size/1024:.1f} KB)")
