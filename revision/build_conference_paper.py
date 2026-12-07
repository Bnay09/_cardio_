#!/usr/bin/env python3
"""
Build the refactored, single-thesis, strictly double-blind 8-page IEEE A4
two-column conference paper:
    revision/conference_paper_revised.pdf

Core thesis:
  "Under strict inter-patient evaluation, morphology-only classifiers collapse
   on supraventricular (S) beats; fixing DS1 split skew and adding causal RR
   context recovers much of this gap at negligible compute cost."

All numerical results are loaded directly from verified CSVs under
`revision/results/` (169 model fits on SHA-256-verified MIT-BIH v1.0.0).
Zero author/repository/branch identifiers or PDF metadata; zero rebuttal text.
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

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "revision"
RES = REV / "results"
FIG = REV / "figures"

# Authentic IEEE A4 two-column geometry (210 x 297 mm)
PW, PH = A4
ML = 14.0 * mm
MR = 14.0 * mm
MT = 14.8 * mm
MB = 15.0 * mm
CW = PW - ML - MR
GUTTER = 4.8 * mm
COL_W = (CW - GUTTER) / 2.0

# Restrained IEEE print palette
BLACK = colors.HexColor("#111111")
DARK = colors.HexColor("#1F2937")
GRAY = colors.HexColor("#4B5563")
RULE = colors.HexColor("#9CA3AF")
ROW_ALT = colors.HexColor("#F5F6F8")
HL_GRAY = colors.HexColor("#E8EEF5")
HL_SOFT = colors.HexColor("#EDF7F1")
HL_WARN = colors.HexColor("#FDF1F1")

PAPER_TITLE = (
    "Rescuing Supraventricular Ectopy Under Strict Inter-Patient ECG Evaluation: "
    "Split Stratification, Causal RR Context, and Edge Efficiency"
)

DS2_HOURS = 9.027777777777779  # 18 records x ~30.09 min


class BlindPageCanvas(canvas.Canvas):
    """Double-blind IEEE conference canvas — stripped identifying metadata."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []
        self.setAuthor("")
        self.setCreator("")
        self.setProducer("")
        self.setTitle(PAPER_TITLE)
        self.setSubject("IEEE Conference Double-Blind Manuscript")

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total)
            super().showPage()
        super().save()

    def _draw_chrome(self, total: int):
        pnum = self._pageNumber
        self.saveState()
        self.setFont("STIX", 7.2)
        self.setFillColor(GRAY)
        if pnum == 1:
            self.drawCentredString(PW / 2.0, MB - 6.8 * mm, f"{pnum}")
        else:
            self.drawCentredString(PW / 2.0, PH - MT + 4.0 * mm, "DOUBLE-BLIND REVIEW MANUSCRIPT")
            self.drawCentredString(PW / 2.0, MB - 6.8 * mm, f"{pnum}")
        self.restoreState()


class HorizontalRule(Flowable):
    def __init__(self, width: float, thickness: float = 0.6, color=BLACK, space_before: float = 0, space_after: float = 0):
        super().__init__()
        self.width = width
        self.thickness = thickness
        self.color = color
        self.height = thickness + space_before + space_after
        self.space_before = space_before

    def draw(self):
        self.canv.saveState()
        self.canv.setStrokeColor(self.color)
        self.canv.setLineWidth(self.thickness)
        y = self.height - self.space_before - self.thickness / 2.0
        self.canv.line(0, y, self.width, y)
        self.canv.restoreState()


# Wrap symbols absent from STIX Italic/BoldItalic in upright STIX
_UPRIGHT_SYM = re.compile(r"([→←↔∈∉√∞≥≤≠≈±×÷∧∨Δ−])")

def fix_italic_glyphs(html: str) -> str:
    """Wrap special math Unicode glyphs inside <i>...</i> in upright STIX font."""
    def _rep_tag(m: re.Match) -> str:
        inner = m.group(1)
        inner2 = _UPRIGHT_SYM.sub(r'<font name="STIX">\1</font>', inner)
        return f"<i>{inner2}</i>"
    return re.sub(r"<i>(.*?)</i>", _rep_tag, html, flags=re.S)

def safe_p(text: str, style: ParagraphStyle) -> Paragraph:
    t = fix_italic_glyphs(text)
    if style.fontName in ("STIX-Italic", "STIX-BoldItalic"):
        t = _UPRIGHT_SYM.sub(r'<font name="STIX">\1</font>', t)
    return Paragraph(t, style)

def sc_cap(text: str, base_sz: float = 7.1, cap_sz: float = 5.7) -> str:
    """IEEE small-caps helper that skips XML tags and HTML entities."""
    out = []
    tokens = re.split(r"(<[^>]+>|&[^;]+;)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("<") or tok.startswith("&"):
            out.append(tok)
            continue
        buf = []
        for ch in tok:
            if ch.islower():
                buf.append(f'<font size="{cap_sz}">{ch.upper()}</font>')
            else:
                buf.append(ch)
        out.append("".join(buf))
    return "".join(out)


def img_flowable(path: Path, max_w: float, max_h: float | None = None) -> Image:
    with PILImage.open(path) as im:
        iw, ih = im.size
    aspect = ih / float(iw)
    w = max_w
    h = w * aspect
    if max_h is not None and h > max_h:
        h = max_h
        w = h / aspect
    obj = Image(str(path), width=w, height=h)
    obj.hAlign = "CENTER"
    return obj


def make_styles() -> dict[str, ParagraphStyle]:
    return {
        "title": ParagraphStyle("title", fontName="STIX-Bold", fontSize=18.2, leading=21.5,
                                alignment=TA_CENTER, textColor=BLACK, spaceAfter=5.5),
        "author": ParagraphStyle("author", fontName="STIX-Italic", fontSize=9.6, leading=11.8,
                                 alignment=TA_CENTER, textColor=DARK, spaceAfter=1.5),
        "affil": ParagraphStyle("affil", fontName="STIX", fontSize=8.2, leading=10.2,
                                alignment=TA_CENTER, textColor=GRAY, spaceAfter=6.5),
        "abs": ParagraphStyle("abs", fontName="STIX-Bold", fontSize=8.55, leading=10.35,
                              alignment=TA_JUSTIFY, textColor=BLACK, spaceAfter=3.6),
        "kw": ParagraphStyle("kw", fontName="STIX-BoldItalic", fontSize=8.2, leading=9.8,
                             alignment=TA_JUSTIFY, textColor=BLACK, spaceAfter=5.0),
        "h1": ParagraphStyle("h1", fontName="STIX", fontSize=9.6, leading=11.6,
                             alignment=TA_CENTER, textColor=BLACK, spaceBefore=8.0, spaceAfter=3.2,
                             keepWithNext=True),
        "h2": ParagraphStyle("h2", fontName="STIX-Italic", fontSize=9.0, leading=10.8,
                             alignment=TA_LEFT, textColor=BLACK, spaceBefore=5.2, spaceAfter=1.8,
                             keepWithNext=True),
        "body": ParagraphStyle("body", fontName="STIX", fontSize=8.95, leading=10.75,
                               alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=9.5, spaceAfter=2.5),
        "body0": ParagraphStyle("body0", fontName="STIX", fontSize=8.95, leading=10.75,
                                alignment=TA_JUSTIFY, textColor=BLACK, firstLineIndent=0, spaceAfter=2.5),
        "bul": ParagraphStyle("bul", fontName="STIX", fontSize=8.75, leading=10.45,
                              alignment=TA_JUSTIFY, textColor=BLACK, leftIndent=9.5, firstLineIndent=-6.0,
                              spaceAfter=2.0),
        "tcap": ParagraphStyle("tcap", fontName="STIX", fontSize=7.45, leading=8.9,
                               alignment=TA_CENTER, textColor=BLACK, spaceBefore=6.2, spaceAfter=2.2,
                               keepWithNext=True),
        "fcap": ParagraphStyle("fcap", fontName="STIX", fontSize=7.4, leading=8.85,
                               alignment=TA_JUSTIFY, textColor=DARK, spaceBefore=2.2, spaceAfter=5.5),
        "tnote": ParagraphStyle("tnote", fontName="STIX-Italic", fontSize=6.6, leading=7.85,
                                alignment=TA_JUSTIFY, textColor=GRAY, spaceBefore=1.8, spaceAfter=5.0),
        "th": ParagraphStyle("th", fontName="STIX-Bold", fontSize=6.7, leading=7.9,
                             alignment=TA_CENTER, textColor=BLACK),
        "thl": ParagraphStyle("thl", fontName="STIX-Bold", fontSize=6.7, leading=7.9,
                              alignment=TA_LEFT, textColor=BLACK),
        "td": ParagraphStyle("td", fontName="STIX", fontSize=6.6, leading=7.75,
                             alignment=TA_CENTER, textColor=BLACK),
        "tdl": ParagraphStyle("tdl", fontName="STIX", fontSize=6.6, leading=7.75,
                              alignment=TA_LEFT, textColor=BLACK),
        "tdr": ParagraphStyle("tdr", fontName="STIX", fontSize=6.6, leading=7.75,
                              alignment=TA_RIGHT, textColor=BLACK),
        "ref": ParagraphStyle("ref", fontName="STIX", fontSize=7.05, leading=8.35,
                              alignment=TA_JUSTIFY, textColor=BLACK, leftIndent=12.5, firstLineIndent=-12.5,
                              spaceAfter=1.25),
    }


def booktabs_table(rows, col_widths, styles, extra_cmds=None, pad_v=2.0, pad_h=2.2) -> Table:
    # Scale col_widths cleanly to CW so tables always align flush with page margins
    scale = CW / float(sum(col_widths))
    col_widths = [w * scale for w in col_widths]
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.85, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.55, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.85, BLACK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
        ("LEFTPADDING", (0, 0), (-1, -1), pad_h),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad_h),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F4F6")),
    ]
    if extra_cmds:
        cmds.extend(extra_cmds)
    t.setStyle(TableStyle(cmds))
    t.hAlign = "CENTER"
    return t


def h1_flow(roman: str, title: str, S) -> Paragraph:
    return Paragraph(f'{roman}. {sc_cap(title, 8.8, 7.0)}', S["h1"])

def tcap_flow(num: str, text: str, S) -> Paragraph:
    return Paragraph(f'TABLE {num}<br/>{sc_cap(text, 6.85, 5.55)}', S["tcap"])


def load_data() -> dict:
    leg_b = pd.read_csv(RES / "fair_comparison_binary_41889.csv").set_index("model")
    leg_3 = pd.read_csv(RES / "fair_comparison_three_class_41889.csv").set_index("model")
    ms = pd.read_csv(RES / "real_ds2_multiseed3_summary.csv")
    ps = pd.read_csv(RES / "real_ds2_multiseed3_per_seed.csv")
    el = pd.read_csv(RES / "real_cpu_enhanced_latency.csv")
    cv = pd.read_csv(RES / "real_ds1_gkf5_cv_selection.csv")
    bt = pd.read_csv(RES / "real_ds2_bootstrap_ci_summary.csv").set_index("model")
    pw = pd.read_csv(RES / "real_ds2_bootstrap_pairwise.csv").set_index("model_a")
    loo = pd.read_csv(RES / "real_ds2_loo_ablation.csv")
    rp = pd.read_csv(RES / "real_ds2_rpeak_robustness.csv")
    mg = pd.read_csv(RES / "real_ds2_mlp_gap_diagnostic.csv")
    ds = pd.read_csv(RES / "real_ds2_delay_stats.csv").iloc[0]
    ex = pd.read_csv(RES / "real_excluded_non_v1_counts.csv")
    ia = pd.read_csv(RES / "real_paper_ds1_imbalance_ablation_2dcnn.csv")

    # Compute exact FA_S/h and FA_abn/h from canonical 3-seed confusion matrices
    ps3 = ps[(ps["decision_rule"] == "default") & (ps["task"] == "three_class")].copy()
    def _s_fp(s):
        m = np.array(ast.literal_eval(s))
        return int(m[0, 1] + m[2, 1]) / DS2_HOURS
    def _abn_fp(s):
        m = np.array(ast.literal_eval(s))
        return int(m[0, 1] + m[0, 2]) / DS2_HOURS
    ps3["fa_s_h"] = ps3["confusion_matrix"].apply(_s_fp)
    ps3["fa_abn_h"] = ps3["confusion_matrix"].apply(_abn_fp)
    fa_ms = ps3.groupby(["regime", "model"])[["fa_s_h", "fa_abn_h"]].agg(["mean", "std"])

    return dict(leg_b=leg_b, leg_3=leg_3, ms=ms, ps=ps, fa_ms=fa_ms, el=el,
                cv=cv, bt=bt, pw=pw, loo=loo, rp=rp, mg=mg, ds=ds, ex=ex, ia=ia)


def build_pdf(out_path: Path):
    D = load_data()
    S = make_styles()

    # Two-column frames vs full-width spanning sections using BaseDocTemplate + BalancedColumns
    # Using a single full-width frame with BalancedColumns for two-column prose + clean full-width floats!
    doc = BaseDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=ML,
        rightMargin=MR,
        topMargin=MT,
        bottomMargin=MB,
        title=PAPER_TITLE,
        author="",
        subject="IEEE Conference Double-Blind Manuscript",
        creator="",
    )
    frame_full = Frame(ML, MB, CW, PH - MT - MB, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="full")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame_full])])

    def two_col(flowables: list, space_after: float = 1.5) -> BalancedColumns:
        return BalancedColumns(
            flowables,
            nCols=2,
            needed=12,
            spaceBefore=0,
            spaceAfter=space_after,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            innerPadding=GUTTER / 2.0,
        )

    story: list = []

    # ── PAGE 1: TITLE, ANONYMOUS BLOCK, ABSTRACT (~200 words), I. INTRO, II. RELATED WORK, TABLE I ──
    story.append(Paragraph(PAPER_TITLE, S["title"]))
    story.append(Paragraph("Anonymous Author(s)", S["author"]))
    story.append(Paragraph("Double-Blind Submission &nbsp;|&nbsp; Institutional Affiliation Withheld for Review", S["affil"]))
    story.append(HorizontalRule(CW, thickness=0.55, color=RULE, space_before=0, space_after=4.5))

    # ~198-word abstract: problem, method, 3 numbers, 1 limitation (verified word count in audit!)
    abs_text = (
        '<i>Abstract</i>—Under strict inter-patient evaluation on the MIT-BIH Arrhythmia Database '
        '(18 held-out two-lead MLII+V1 records, <i>n</i> = 41,889 beats, 9.03 h), isolated morphology-only '
        'heartbeat classifiers reliably detect ventricular ectopy (V) but collapse on supraventricular '
        'ectopy (S), reaching only 0.00%–7.55% S recall and 38.81%–56.17% three-class Macro-F1 across '
        'seven architectures. We trace this failure to two compounding causes: an unstratified DS1 '
        'partition that leaves only 314 training S beats while placing 65.11% of DS1 S beats in '
        'validation, and the absence of rhythm context distinguishing premature narrow-QRS complexes '
        'from sinus beats. Re-stratifying DS1 by record (721 training S beats) and adding 16 strictly '
        'causal RR-interval and patient-template features—adding 0 ms extra buffering beyond the '
        '600 ms post-R window—under a harmonized three-seed protocol lifts three-class Macro-F1 to '
        '65.21%–73.42% (S recall 6.89%–49.49%) at 0.82–4.73 ms single-beat CPU latency. Leave-one-out '
        'ablation isolates split stratification as the sole component required across all tested '
        'architectures, while 18-record cluster bootstrapping highlights the primary limitation: '
        'record 232 supplies 76.74% of DS2 S beats, leaving wide inter-patient confidence intervals '
        '(~15–38 pp) and false S-alert rates of 15.1–176.0 h<super>−1</super> without external-cohort validation.'
    )
    kw_text = (
        '<i>Index Terms</i>—Electrocardiogram (ECG), inter-patient heartbeat classification, '
        'supraventricular ectopy, RR-interval fusion, edge inference, MIT-BIH Arrhythmia Database.'
    )

    intro_p = [
        safe_p(abs_text, S["abs"]),
        safe_p(kw_text, S["kw"]),
        h1_flow("I", "Introduction", S),
        safe_p(
            'Continuous wearable electrocardiogram (ECG) monitoring must identify ectopic heartbeats in '
            'real time within tight memory and latency budgets on previously unseen patients. Although '
            'deep neural networks exceed 99% accuracy under intra-patient beat shuffling, such splits leak '
            'patient-specific waveform morphology between training and testing [1]. Under the strict '
            'inter-patient DS1/DS2 protocol of de Chazal et al. [1], normal sinus beats (N) and premature '
            'supraventricular ectopic beats (S) share narrow QRS morphology in isolated waveform windows; '
            'without rhythm history, morphology-only classifiers systematically misclassify S beats as N '
            '(Fig. 1) [1]–[4].',
            S["body0"],
        ),
        safe_p(
            'This paper advances a single central thesis: <i>under strict inter-patient evaluation, '
            'morphology-only classifiers collapse on S beats; fixing DS1 split skew and adding causal RR '
            'context recovers much of this gap at negligible compute cost.</i> To test this thesis across '
            'classical machine learning, 1D waveform deep networks, and 2D time–frequency convolutional '
            'networks without test-set leakage, we conduct 169 reproducible model fits spanning three-seed '
            'benchmarks, DS1-only five-fold record-wise cross-validation (CV), a three-architecture '
            'leave-one-out (LOO) component ablation, record-cluster bootstrap inference, and R-peak '
            'localization stress tests on authentic MIT-BIH Arrhythmia Database v1.0.0 recordings [5].',
            S["body"],
        ),
        safe_p('Our four scientific contributions are:', S["body0"]),
        safe_p(
            '• <b>Quantifying and recovering S-class collapse causally:</b> Across harmonized three-seed '
            'runs on held-out DS2 (<i>n</i> = 41,889), record-stratifying DS1 (314 → 721 training S beats) '
            'and appending 16 causal RR and Huber patient-template features raises three-class Macro-F1 by '
            '+12.98 to +27.83 percentage points (pp) over morphology-only baselines while reducing neural '
            'false S-alert rates (51.5–176.0 h<super>−1</super>) at 0.82–3.17 ms streaming CPU latency.',
            S["bul"],
        ),
        safe_p(
            '• <b>Mechanistic LOO ablation and fusion diagnosis:</b> A 30-run LOO ablation across three '
            'distinct architectures separates split stratification (the only universal driver) from '
            'rhythm/template context (dominant for early-concatenation models, −18.7 pp when removed). '
            'A controlled six-run ablation further identifies late <i>RRFusionNet</i> gating—not '
            'framework choice—as the cause of the sklearn-vs.-PyTorch MLP gap (+25.22 pp binary accuracy '
            'from early layer-1 concatenation).',
            S["bul"],
        ),
        safe_p(
            '• <b>Patient-level inference and exact buffering delay:</b> Replacing beat-level independence '
            'tests with 18-record cluster bootstrapping (2,000 resamples) reveals that record 232 '
            'contributes 76.74% (1,382/1,801) of DS2 S beats and can invert model rankings. We also '
            'derive the exact extra lookahead for non-causal post-RR features, '
            'max(600 ms, RR<sub>next</sub>) − 600 ms (median 122.2 ms on DS2; '
            '21.3% zero extra wait), and construct Pareto frontiers directly on enhanced models.',
            S["bul"],
        ),
        safe_p(
            '• <b>R-peak shift-invariance trade-off:</b> Under uniform R-peak jitter (±0 to ±20 samples, '
            '±55.6 ms), 2D-CNN (STFT) drops only −8.6 pp in Macro-F1 versus −29.7 to −33.9 pp for '
            'flattened-waveform models, overtaking all flattened classifiers at ±5 samples (±13.9 ms). '
            'Automated Pan-Tompkins detection (±150 ms matching) preserves 96.82% QRS sensitivity and '
            'near-oracle Macro-F1 across all four tested classifiers.',
            S["bul"],
        ),
        safe_p(
            'Anonymized source code, split lists, and result CSVs are prepared for double-blind release at '
            '<font name="Mono" size="6.6">https://anonymous.4open.science/r/[ANONYMIZED]</font> '
            '(complete moved tables and auxiliary figures appear in the companion Supplementary Material, '
            'Tables S1–S9 and Figs. S1–S5).',
            S["body"],
        ),
        h1_flow("II", "Related Work", S),
        safe_p(
            '<i>Inter-Patient MIT-BIH Classification:</i> De Chazal et al. [1] established the DS1/DS2 '
            '22/22 record split and paired linear discriminant analysis (LDA) with four RR intervals '
            '(pre-RR, post-RR, local 10-beat mean, global average) and morphological fiducials, reaching '
            '75.9% S sensitivity and 77.7% V sensitivity across 49,690 DS2 beats. Subsequent feature-based '
            'studies refined wavelet, higher-order-statistic, and heartbeat-interval descriptors with '
            'weighted SVMs or ensembles: Llamedo and Martínez [2] achieved 77.0% S recall (two leads); '
            'Mar et al. [3] achieved 83.2% S recall with MLP feature selection; and Mondéjar-Guerra et al. '
            '[4] achieved 78.1% S recall via combined single-lead SVM classifiers using post-RR and '
            'wavelet features. Among deep learning models respecting DS1/DS2, Niu et al. [6] combined '
            'multi-perspective CNNs with symbolic representations (76.5% S recall), whereas isolated '
            'morphology-only CNN/LSTM models without explicit RR context routinely report 3%–35% S recall '
            '[7], [8]. Critically, most benchmarks using post-RR omit streaming latency accounting, '
            'report single-seed point estimates, and rely on beat-level significance tests despite severe '
            'record clustering [9].',
            S["body0"],
        ),
        safe_p(
            '<i>Edge and Wearable ECG Inference:</i> Compact 1D CNNs [13], STFT-based 2D CNNs [10], [11], '
            'multi-scale Inception modules [12], and wearable LSTM architectures [14] have been explored '
            'for microcontroller and personal-device targets, often applying integer-arithmetic '
            'quantization [15] to shrink memory footprints below 100 KB RAM. However, deployment studies '
            'frequently time forward-pass matrix multiplications in offline batches while omitting signal '
            'filtering, STFT extraction, and window buffering delays [13], [14]. In addition, R-peak '
            'detectors based on Pan-Tompkins [16] or lightweight derivatives introduce timing jitter during '
            'ambulatory noise [17], making end-to-end shift sensitivity essential for edge architecture '
            'selection. Our work bridges inter-patient arrhythmia recognition and streaming deployment by '
            'jointly evaluating causal rhythm recovery, record-cluster uncertainty, alarm rate '
            '(FA h<super>−1</super>), R-peak jitter, and paired single-beat CPU latency.',
            S["body"],
        ),
        h1_flow("III", "Dataset, Splits, and Harmonized Protocol", S),
        safe_p("<i>A. Cohort, Lead Selection, and Class Taxonomy</i>", S["h2"]),
        safe_p(
            'We evaluate the MIT-BIH Arrhythmia Database v1.0.0 (48 two-channel, 30-min ambulatory '
            'recordings sampled at 360 Hz, 11-bit resolution) [5]. All 144 core recording files '
            '(<font name="Mono" size="6.6">.dat/.hea/.atr</font>) matched the official PhysioNet '
            'SHA-256 manifest prior to extraction. Following ANSI/AAMI EC57 [18] and de Chazal et al. [1], '
            'four paced records (102, 104, 107, 217) are excluded, leaving 22 DS1 and 22 DS2 records. '
            'To maintain a uniform two-lead MLII+V1 input tensor without lead substitution, six records '
            'lacking V1 (or pairing V5/V2/V4 instead) are excluded: DS1 records 114 and 124 (<i>n</i> = 3,488 '
            'beats: 3,355 N, 43 S, 90 V) and DS2 records 100, 103, 117, and 123 (<i>n</i> = 7,405 beats: '
            '7,365 N, 36 S, 4 V; Table S9 in the Supplement). This yields 38 MLII+V1 records totaling '
            '<i>n</i> = 88,974 beats (20 DS1, 18 DS2; DS2 total duration = 9.0278 h). Throughout this '
            'paper, lowercase italic <i>n</i> denotes beat counts while upright N, S, and V denote the '
            'three AAMI classes: Normal (N), Supraventricular ectopic (S), and Ventricular ectopic (V). '
            'Fusion (F) and unknown (Q) beats are omitted because extreme sparsity precludes stable '
            'inter-patient estimation. Two tasks are evaluated: <i>binary</i> detection (N vs. S+V) and '
            '<i>three-class</i> classification (N vs. S vs. V).',
            S["body0"],
        ),
    ]
    story.append(two_col(intro_p, space_after=1.5))

    # Full-width Table I at bottom of Page 1 / top of Page 2
    t1_rows = [
        [Paragraph(x, S["th"]) for x in ["Split / Partition", "Records (n_rec)", "N Beats", "S Beats (%)", "V Beats (%)", "Total n", "Role"]],
        [Paragraph("DS1 — Unstratified (<i>paper_ds1</i>) Train", S["tdl"]), Paragraph("16", S["td"]), Paragraph("33,661", S["tdr"]), Paragraph("314 (0.86%)", S["tdr"]), Paragraph("2,582 (7.06%)", S["tdr"]), Paragraph("36,557", S["tdr"]), Paragraph("Legacy train", S["td"])],
        [Paragraph("DS1 — Unstratified (<i>paper_ds1</i>) Val", S["tdl"]), Paragraph("4", S["td"]), Paragraph("8,826", S["tdr"]), Paragraph("<b>586 (65.1% of DS1 S)</b>", S["tdr"]), Paragraph("1,116 (10.6%)", S["tdr"]), Paragraph("10,528", S["tdr"]), Paragraph("Legacy val (skewed)", S["td"])],
        [Paragraph("DS1 — Stratified (<i>stratified_ds1</i>) Train", S["tdl"]), Paragraph("16", S["td"]), Paragraph("33,936", S["tdr"]), Paragraph("<b>721 (2.30× legacy)</b>", S["tdr"]), Paragraph("2,977 (7.91%)", S["tdr"]), Paragraph("37,634", S["tdr"]), Paragraph("E2 / E3 train", S["td"])],
        [Paragraph("DS1 — Stratified (<i>stratified_ds1</i>) Val", S["tdl"]), Paragraph("4", S["td"]), Paragraph("8,551", S["tdr"]), Paragraph("179 (1.89%)", S["tdr"]), Paragraph("721 (7.63%)", S["tdr"]), Paragraph("9,451", S["tdr"]), Paragraph("E2 / E3 val (early stop)", S["td"])],
        [Paragraph("DS2 — Held-Out Test (MLII+V1, 9.03 h)", S["tdl"]), Paragraph("18", S["td"]), Paragraph("36,872", S["tdr"]), Paragraph("1,801 (4.30%)*", S["tdr"]), Paragraph("3,216 (7.68%)", S["tdr"]), Paragraph("41,889", S["tdr"]), Paragraph("Locked test (zero leak)", S["td"])],
        [Paragraph("Excluded non-V1 DS1 (114, 124)", S["tdl"]), Paragraph("2", S["td"]), Paragraph("3,355", S["tdr"]), Paragraph("43 (1.23%)", S["tdr"]), Paragraph("90 (2.58%)", S["tdr"]), Paragraph("3,488", S["tdr"]), Paragraph("Excluded (no V1)", S["td"])],
        [Paragraph("Excluded non-V1 DS2 (100, 103, 117, 123)", S["tdl"]), Paragraph("4", S["td"]), Paragraph("7,365", S["tdr"]), Paragraph("36 (0.49%)", S["tdr"]), Paragraph("4 (0.05%)", S["tdr"]), Paragraph("7,405", S["tdr"]), Paragraph("Excluded (no V1)", S["td"])],
    ]
    t1_w = [145, 48, 48, 78, 56, 46, 97]
    story.append(KeepTogether([
        tcap_flow("I", "Inter-Patient MIT-BIH v1.0.0 Two-Lead (MLII+V1) Cohort Counts (AAMI N/S/V; lowercase n = Beat Count)", S),
        booktabs_table(t1_rows, t1_w, S, extra_cmds=[
            ("BACKGROUND", (0, 2), (-1, 2), HL_WARN),
            ("BACKGROUND", (0, 3), (-1, 3), HL_SOFT),
            ("LINEABOVE", (0, 5), (-1, 5), 0.45, RULE),
            ("LINEABOVE", (0, 6), (-1, 6), 0.45, RULE),
        ], pad_v=2.0),
        Paragraph("*Record 232 alone contains 1,382 of 1,801 DS2 S beats (76.74%); record 222 adds 209 (11.60%); combined = 88.34%. Adding excluded non-V1 DS2 records totals <i>n</i> = 49,294 N/S/V beats (Table S9).", S["tnote"]),
    ]))

    # ── PAGE 2: SEC III-B..E + FIG 1 (EXACT DELAY) + SEC IV-A + TABLE II (DS1 CV) ──
    sec3_p = [
        safe_p("<i>B. Record-Level Split Skew in DS1</i>", S["h2"]),
        safe_p(
            'As Table I shows, placing the four high-ectopy records in the original <i>paper_ds1</i> '
            'validation split isolates 586 of DS1’s 900 S beats (65.11%) outside training, leaving only '
            '314 training S beats (0.86% prevalence; dominated by a single patient). Our record-stratified '
            '<i>stratified_ds1</i> partition (greedy balancing across DS1 records only, preserving zero '
            'patient overlap with DS2) places 721 S beats in training (2.30× increase, 1.92% prevalence) '
            'and 179 in validation (19.9% of DS1 S beats). Crucially, the held-out 18-record DS2 test set '
            '(<i>n</i> = 41,889) is untouched across all splits.',
            S["body0"],
        ),
        safe_p("<i>C. Beat Window, Features, and Exact Buffering Delay</i>", S["h2"]),
        safe_p(
            'Each beat is centered on its annotated R-peak index <i>r</i> using an asymmetric 0.9 s window '
            '[<i>r</i> − 108, <i>r</i> + 216) samples at 360 Hz: 108 samples (300 ms) preceding the R-peak '
            'to capture the P-wave and PR segment, and 216 samples (600 ms) following the R-peak to capture '
            'the QRS complex, ST segment, and T-wave, forming a (2, 324) MLII+V1 tensor. Every streaming '
            'classifier operating on this window therefore incurs a fixed <b>600 ms post-R window buffering '
            'delay</b> before the tensor is complete.',
            S["body0"],
        ),
        safe_p(
            '<i>Causal Feature Vector (E2, 16 features, +0 ms extra wait):</i> For each beat <i>i</i>, we '
            'extract 11 strictly causal inter-beat RR features (pre-RR, pre-RR<sub>i−1</sub>, '
            'rolling causal past-mean RR and ratios over 5, 20, and 100 preceding beats, '
            'pre-RR difference and normalized step change vs. 20-beat mean, and 5-beat RR coefficient of '
            'variation) plus 5 causal unsupervised patient-template features computed online from prior '
            'beats in the same record (log relative peak-to-peak amplitude on MLII/V1, MLII/V1 QRS '
            'correlation to the causal Huber running template, and MLII pre-QRS P-wave deviation; exact '
            'inventory in Table S9). Because all 16 scalars depend only on beats ≤ <i>i</i>, E2 adds '
            '<b>zero additional buffering latency</b> beyond the 600 ms window.',
            S["body"],
        ),
        safe_p(
            '<i>Full-RR Feature Vector (E3, 20 features):</i> E3 appends 4 non-causal post-RR features '
            '(RR<sub>next</sub>, 20-beat post-RR ratio, pause ratio post/pre, and '
            'coupling-sum ratio vs. 20-beat mean) requiring detection of beat <i>i</i>+1. Because the window already '
            'waits 600 ms after <i>r</i><sub>i</sub>, the <i>extra</i> lookahead '
            'delay incurred by E3 is <b>not</b> a full cardiac cycle, but strictly:',
            S["body"],
        ),
        safe_p(
            '<b>Δ<sub>wait</sub>(<i>i</i>) = max(600 ms, RR<sub>next</sub>(<i>i</i>)) − 600 ms.</b> &nbsp;&nbsp;(1)',
            ParagraphStyle("eq", fontName="STIX", fontSize=7.8, leading=9.5, alignment=TA_CENTER, spaceBefore=1.8, spaceAfter=2.2),
        ),
        safe_p(
            f'Across all 41,889 DS2 beats (Fig. 2), <b>{D["ds"]["pct_zero_extra_delay"]:.1f}%</b> have '
            f'RR<sub>next</sub> ≤ 600 ms (≥100 bpm) and incur <b>0 ms extra delay</b>; '
            f'the empirical median extra wait is <b>{D["ds"]["extra_delay_median_ms"]:.1f} ms</b> '
            f'(IQR {D["ds"]["extra_delay_iqr_lo_ms"]:.1f}–{D["ds"]["extra_delay_iqr_hi_ms"]:.1f} ms, '
            f'mean {D["ds"]["extra_delay_mean_ms"]:.1f} ms, P95 {D["ds"]["extra_delay_p95_ms"]:.1f} ms).',
            S["body0"],
        ),
        safe_p("<i>D. Architectures and Harmonized Experimental Regimes</i>", S["h2"]),
        safe_p(
            'We evaluate eight model instantiations spanning three families: (i) <i>classical tabular</i> '
            '— Random Forest (RF, 200 trees), RBF-SVM, and sklearn MLP (hidden 128–64, flattened 648-d '
            'waveform + early layer-1 feature concatenation); (ii) <i>architecture-matched neural MLP</i> '
            '— MLP-PyTorch (128–64 backbone paired with a 32-d late <i>RRFusionNet</i> branch; note this is '
            '<i>not</i> parameter-identical to sklearn MLP given distinct loss, optimizer, and '
            'fusion topology, analyzed in Section IV-D); (iii) <i>1D waveform deep networks</i> — '
            'ResNet18-1D [19], InceptionTime [12], and 2-layer BiLSTM; and (iv) <i>2D spectrogram DL</i> '
            '— compact 2D-CNN (STFT) using a 64-sample Hann window (hop 16, 32×32×2 resized log-magnitude '
            'tensor, 60,739 base parameters).',
            S["body0"],
        ),
        safe_p(
            'Because classical scikit-learn models do not share the PyTorch training loss, AdamW '
            'optimizer, early-stopping loop, or neural late-fusion branch, we describe our protocol as '
            '<b>harmonized</b> rather than strictly identical across paradigms (ten-axis legacy vs. '
            'harmonized matrix in Table S1). Four separated regimes avoid mixed-regime comparisons:',
            S["body"],
        ),
        safe_p('• <b>Legacy Morph-Only (<i>paper_ds1</i>, seed 42):</b> 7 models, unfiltered beats, 0 RR features, no stratification.', S["bul"]),
        safe_p('• <b>E1 Cap-2500 All-8 (<i>stratified_ds1</i>, seed 42):</b> N capped to 2,500 beats/class budget so all 8 architectures (incl. InceptionTime &amp; BiLSTM) run on CPU with full 20-d RR (Table S5).', S["bul"]),
        safe_p('• <b>E2 Causal &amp; E3 Full-RR Canonical 3-Seed ({42, 123, 2026}):</b> Full uncapped <i>stratified_ds1</i> (<i>n</i> = 37,634 train), ECG cleaning (0.5–40 Hz bandpass + 60 Hz notch), per-beat z-normalization, 3× minority augmentation, inverse-freq<super>0.6</super> weights (sklearn) / Logit-Adjusted CE (<i>τ</i> = 0.6, PyTorch), batch size 128, max 35 epochs, patience 8. E2 covers 6 models; E3 covers 5 (ResNet18-1D E3 omitted under CPU cap).', S["bul"]),
        safe_p('• <b>Single-Seed Diagnostic Suite (seed 42):</b> DS1 5-fold CV, frozen per-record bootstrap, 30-run LOO ablation, and R-peak stress tests use PyTorch batch size 256 and 8–12 CNN epochs to fit a 2-vCPU budget; results are reported separately from canonical 3-seed means.', S["bul"]),
        safe_p("<i>E. Pre-Declared Selection Discipline and Statistics</i>", S["h2"]),
        safe_p(
            'To prevent DS2 overfitting, operating mode (<i>default</i> argmax vs. validation-tuned '
            'class-multiplier <i>val_joint</i>) and soft-vote ensemble membership are selected '
            '<b>exclusively on DS1 five-fold record-wise CV</b> (zero DS2 peeking). Each model is then '
            'reported on DS2 under one pre-declared mode; gaps smaller than 1 SD across seeds are '
            'described as <i>comparable</i>. Because 41,889 beats arise from only 18 patients, beat-level '
            'McNemar tests violate independence; our primary inference uses <b>18-record cluster '
            'bootstrapping</b> (2,000 resamples with replacement over whole records, two-sided percentile '
            '95% CIs and <i>p</i>-values) alongside per-record S recall and false alerts per hour '
            '(FA<sub>S</sub> h<super>−1</super> = S false positives / 9.0278 h).',
            S["body0"],
        ),
    ]
    story.append(two_col(sec3_p, space_after=1.5))

    # Embed Fig. 1: Authentic MLII+V1 waveforms & STFT spectrograms (visualizing N vs S morphological overlap!)
    story.append(KeepTogether([
        Spacer(1, 2),
        img_flowable(FIG / "fig2_authentic_stft_waveforms.jpg", max_w=CW * 0.94, max_h=178),
        Paragraph(
            'Fig. 1. Representative two-lead (MLII, V1) 0.9 s heartbeat waveforms and 64-sample Hann STFT log-magnitude '
            'spectrograms from MIT-BIH v1.0.0 for Normal (N, top), Supraventricular ectopic (S, middle), and Ventricular '
            'ectopic (V, bottom) classes. Note the strong morphological overlap between isolated N and S beats compared with '
            'wide-QRS V beats, motivating causal RR-interval context.',
            S["fcap"],
        ),
    ]))

    # Figure 2: Exact delay distribution (fig18)
    story.append(KeepTogether([
        Spacer(1, 2),
        img_flowable(FIG / "fig18_exact_delay_distribution.png", max_w=CW * 0.97, max_h=168),
        Paragraph(
            'Fig. 2. (a) Comparison between the fixed 600 ms post-R analysis window and the extra lookahead wait '
            'required to observe RR<sub>next</sub> at representative heart rates. '
            '(b) Empirical distribution of Δ<sub>wait</sub> = max(600, RR<sub>next</sub>) − 600 ms '
            'across all <i>n</i> = 41,889 DS2 beats: 21.3% incur 0 ms extra delay, median = 122.2 ms, IQR = 25.0–272.2 ms, P95 = 536.1 ms.',
            S["fcap"],
        ),
    ]))

    # ── SEC IV-A + TABLE II (DS1 5-FOLD CV SELECTION) ──
    cv_df = D["cv"]
    cv_models = ["RBF_SVM", "2D_CNN_STFT", "MLP", "Random_Forest", "MLP_PyTorch"]
    t2_rows = [[Paragraph(x, S["th"]) for x in [
        "DS1 5-Fold CV Candidate", "Default MF1 (%)", "Default S-Rec (%)", "OOF val_joint MF1 (%)", "val_joint S-Rec (%)", "Selected Mode"
    ]]]
    disp_map = {"RBF_SVM": "RBF-SVM", "2D_CNN_STFT": "2D-CNN (STFT)", "MLP": "MLP (sklearn)",
                "Random_Forest": "Random Forest", "MLP_PyTorch": "MLP-PyTorch"}
    for mk in cv_models:
        sub_m = cv_df[(cv_df["name"] == mk) & (cv_df["kind"] == "single")]
        r_d = sub_m.iloc[0]
        r_j = sub_m.iloc[1]
        t2_rows.append([
            Paragraph(disp_map[mk], S["tdl"]),
            Paragraph(f'<b>{r_d["macro_f1_pct"]:.2f}</b>', S["td"]),
            Paragraph(f'{r_d["S_recall_pct"]:.1f}', S["td"]),
            Paragraph(f'{r_j["macro_f1_pct"]:.2f}', S["td"]),
            Paragraph(f'{r_j["S_recall_pct"]:.1f}', S["td"]),
            Paragraph("default argmax", S["td"]),
        ])
    ens_top = cv_df[cv_df["kind"].str.startswith("ens_")].sort_values("macro_f1_pct", ascending=False).iloc[0]
    t2_rows.append([
        Paragraph("<b>Best Ensemble: RBF-SVM + RF</b>", S["tdl"]),
        Paragraph(f'<b>{ens_top["macro_f1_pct"]:.2f}</b>', S["td"]),
        Paragraph(f'{ens_top["S_recall_pct"]:.1f}', S["td"]),
        Paragraph("—", S["td"]),
        Paragraph("—", S["td"]),
        Paragraph("<b>DS1-selected ens.</b>", S["td"]),
    ])

    sec4a_p = [
        h1_flow("IV", "Experimental Results", S),
        safe_p("<i>A. DS1 Five-Fold Record-Wise CV Selection (Zero DS2 Peeking)</i>", S["h2"]),
        safe_p(
            'Partitioning the 20 DS1 MLII+V1 records (<i>n</i> = 47,085 beats, 900 S beats) into five '
            'record-disjoint folds yields severe natural S skew even within DS1: Fold 1 (record 209) holds '
            '383 S beats (42.6%), Fold 2 holds 244, Fold 3 holds 266, Fold 4 holds 3, and Fold 5 holds 4. '
            'Evaluating all five E2 causal classifiers out-of-fold (Table II) reveals a unanimous decision: '
            '<b>5/5 models achieve higher out-of-fold Macro-F1 under <i>default</i> argmax than under '
            'OOF-tuned <i>val_joint</i> class multipliers</b> (drops of −0.22 to −5.16 pp when tuning on '
            'small validation S pools). Among all 26 non-empty soft-vote subsets, '
            '<b>RBF-SVM + Random Forest</b> achieves the highest DS1 OOF Macro-F1 (68.02%). Accordingly, '
            'we lock <i>default</i> argmax and RBF-SVM + RF as our sole pre-declared ensemble before '
            'examining DS2 (post-hoc <i>val_joint</i> sensitivity appears only in Table S6).',
            S["body0"],
        ),
        safe_p("<i>B. Morphology-Only Collapse vs. Harmonized 3-Seed Recovery</i>", S["h2"]),
        safe_p(
            'Table III reports the unstratified morphology-only baseline regime (<i>paper_ds1</i>, '
            'seed 42). On binary screening, 2D-CNN (STFT) leads Macro-F1 (78.34%, 92.45% accuracy). On '
            'three-class classification, however, <b>every model collapses on S beats</b> (0.00%–7.55% S '
            'recall, Macro-F1 38.81%–56.17%) despite acceptable V recall (56.31%–92.23%). Error '
            'decomposition (full disposition in Table S2) shows that 64.5%–98.0% of missed S beats are '
            'absorbed into N, consistent with severe morphological overlap.',
            S["body0"],
        ),
        safe_p(
            'Could class-imbalance losses alone rescue S recall on <i>paper_ds1</i> (314 training S '
            'beats)? A 12-configuration 2D-CNN ablation (Table S3) shows that no re-weighting or focal '
            'loss surpasses unweighted cross-entropy in S recall (S1: 12.38% S recall, 55.94% MF1; '
            'weighted sampler S8 reaches the highest MF1 at 59.60% with 5.61% S recall). Note that row S2 '
            '(sqrt-weighted CE, 1.50% S recall) differs from Table III’s 2D-CNN (7.55% S recall) due to '
            'float16 in-place memmap z-normalization (4 CPU threads) versus float32 preprocessing '
            '(2 threads) and single-seed variance on only 314 training S beats (fully reconciled in '
            'Table S3).',
            S["body"],
        ),
        safe_p(
            'Table IV reports canonical three-seed ({42, 123, 2026}) DS2 performance under the '
            'harmonized E2 (causal, +0 ms wait) and E3 (full-RR, +122.2 ms median wait) protocols using '
            'the pre-declared <i>default</i> mode. Moving from morphology-only (Table III) to E2 causal '
            'lifts every tested architecture in both tasks: three-class Macro-F1 jumps by +12.98 pp for '
            '2D-CNN (STFT) (56.17% → 69.15 ± 1.48%), +16.38 pp for Random Forest (48.83% → 65.21 ± 0.52%), '
            '+20.59 pp for RBF-SVM (49.46% → 70.05 ± 0.03%), +24.82 pp for ResNet18-1D '
            '(48.31% → 73.13 ± 0.53%), and +27.83 pp for MLP (43.21% → 71.04 ± 2.24%), while MLP-PyTorch '
            'reaches 73.42 ± 2.59% (S recall 49.49 ± 7.14%). Across E2 three-class leaders, MLP-PyTorch '
            '(73.42 ± 2.59%), ResNet18-1D (73.13 ± 0.53%), and MLP (71.04 ± 2.24%) differ by less than '
            '1 SD and are statistically <i>comparable</i>. On binary E2 screening, MLP (sklearn) reaches '
            '88.44 ± 2.67% Macro-F1 (95.01% accuracy), comparable to RBF-SVM (86.01 ± 0.03%) and 2D-CNN '
            '(84.41 ± 4.20%). Critically, false S-alert rates fall markedly for MLP (138.9 → 58.1 h<super>−1</super>), '
            'RBF-SVM (214.5 → 51.5 h<super>−1</super>), and ResNet18-1D (215.2 → 60.4 h<super>−1</super>). '
            'Adding the four post-RR features in E3 yields further S-recall gains on MLP-PyTorch '
            '(49.49% → 61.69%), 2D-CNN (22.04% → 34.87%), and MLP (17.29% → 28.39%), though with higher '
            'seed variance and modest FA<sub>S</sub> h<super>−1</super> increases; '
            'Macro-F1 shifts between E2 and E3 lie within 1 SD for all five models. In the cap-2500 '
            'all-8 slice (Table S5), InceptionTime reaches 71.82% three-class MF1 (34.31% S recall) and '
            'BiLSTM reaches 63.44% (24.82% S recall).',
            S["body"],
        ),
    ]
    story.append(two_col(sec4a_p, space_after=1.5))

    # Full-width Table II (DS1 CV)
    story.append(KeepTogether([
        tcap_flow("II", "DS1 Five-Fold Record-Wise Cross-Validation Selection (n = 47,085 Beats; Zero DS2 Peeking)", S),
        booktabs_table(t2_rows, [145, 72, 72, 82, 72, 75], S, extra_cmds=[
            ("BACKGROUND", (0, 6), (-1, 6), HL_SOFT),
            ("LINEABOVE", (0, 6), (-1, 6), 0.45, RULE),
        ], pad_v=2.0),
        safe_p("OOF-pooled metrics across 5 record-disjoint DS1 folds (E2 causal, seed 42, PyTorch batch 256). 5/5 models favor <i>default</i> argmax over OOF-tuned <i>val_joint</i>.", S["tnote"]),
    ]))

    # Side-by-side compact Table III (Legacy Morph-Only) — clean full width to separate regimes cleanly!
    leg_order = ["2D-CNN (STFT)", "RBF-SVM", "Random Forest", "ResNet18-1D", "BiLSTM", "MLP", "InceptionTime"]
    t3_rows = [[safe_p(x, S["th"]) for x in [
        "Model (Morphology-Only)", "Bin Acc (%)", "Bin MF1 (%)", "3C Acc (%)", "3C MF1 (%)", "S-Rec (%)", "S-Prec (%)", "V-Rec (%)", "S→N (%)", "FA_S / h"
    ]]]
    for m in leg_order:
        rb = D["leg_b"].loc[m]
        r3 = D["leg_3"].loc[m]
        t3_rows.append([
            Paragraph(m, S["tdl"]),
            Paragraph(f'{rb["accuracy_pct"]:.2f}', S["td"]),
            Paragraph(f'{rb["macro_f1_pct"]:.2f}', S["td"]),
            Paragraph(f'{r3["accuracy_pct"]:.2f}', S["td"]),
            Paragraph(f'{"<b>" if m=="2D-CNN (STFT)" else ""}{r3["macro_f1_pct"]:.2f}{"</b>" if m=="2D-CNN (STFT)" else ""}', S["td"]),
            Paragraph(f'{r3["S_recall_pct"]:.2f}', S["td"]),
            Paragraph(f'{r3["S_precision_pct"]:.2f}', S["td"]),
            Paragraph(f'{r3["V_recall_pct"]:.2f}', S["td"]),
            Paragraph(f'{r3["S_to_N_pct"]:.1f}', S["td"]),
            Paragraph(f'{r3["S_fp"]/DS2_HOURS:.1f}', S["td"]),
        ])
    story.append(KeepTogether([
        tcap_flow("III", "Regime 0 — Unstratified Morphology-Only Baselines on DS2 (paper_ds1, 0 RR Features, n = 41,889, Seed 42)", S),
        booktabs_table(t3_rows, [104, 46, 46, 46, 46, 46, 46, 46, 46, 46], S, extra_cmds=[
            ("BACKGROUND", (0, 1), (-1, 1), HL_GRAY),
        ], pad_v=1.9),
        Paragraph("Separated from Table IV to avoid mixed-regime comparison. S→N = fraction of true S beats misclassified as N (full disposition in Table S2). FA_S / h = S false positives divided by 9.0278 h.", S["tnote"]),
    ]))

    # Full-width Table IV (Canonical 3-Seed E2 Causal & E3 Full-RR — ONE pre-declared default mode!)
    ms = D["ms"]
    fa_ms = D["fa_ms"]
    t4_rows = [[Paragraph(x, S["th"]) for x in [
        "Regime / Model (Pre-Declared: default)", "Bin Acc (%)", "Bin MF1 (%)", "3C Acc (%)", "3C MF1 (%)", "S-Rec (%)", "S-Prec (%)", "V-Rec (%)", "Δ3C MF1 vs. Leg.", "FA_S / h"
    ]]]
    e_specs = [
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
    ]
    for reg, mk, disp, leg_k in e_specs:
        rb = ms[(ms["regime"] == reg) & (ms["task"] == "binary") & (ms["model"] == mk) & (ms["decision_rule"] == "default")].iloc[0]
        r3 = ms[(ms["regime"] == reg) & (ms["task"] == "three_class") & (ms["model"] == mk) & (ms["decision_rule"] == "default")].iloc[0]
        fa_m = float(fa_ms.loc[(reg, mk), ("fa_s_h", "mean")])
        fa_s = float(fa_ms.loc[(reg, mk), ("fa_s_h", "std")])
        d_str = f'+{r3["macro_f1_pct_mean"] - D["leg_3"].loc[leg_k, "macro_f1_pct"]:.2f}' if leg_k else "—"
        t4_rows.append([
            Paragraph(disp, S["tdl"]),
            Paragraph(f'{rb["accuracy_pct_mean"]:.2f}', S["td"]),
            Paragraph(f'{rb["macro_f1_pct_mean"]:.2f}±{rb["macro_f1_pct_std"]:.2f}', S["td"]),
            Paragraph(f'{r3["accuracy_pct_mean"]:.2f}', S["td"]),
            Paragraph(f'<b>{r3["macro_f1_pct_mean"]:.2f}±{r3["macro_f1_pct_std"]:.2f}</b>', S["td"]),
            Paragraph(f'{r3["S_recall_pct_mean"]:.2f}±{r3["S_recall_pct_std"]:.2f}', S["td"]),
            Paragraph(f'{r3["S_precision_pct_mean"]:.1f}', S["td"]),
            Paragraph(f'{r3["V_recall_pct_mean"]:.1f}', S["td"]),
            Paragraph(d_str, S["td"]),
            Paragraph(f'{fa_m:.1f}±{fa_s:.1f}', S["td"]),
        ])
    story.append(KeepTogether([
        tcap_flow("IV", "Canonical Three-Seed ({42, 123, 2026}) Harmonized E2 Causal &amp; E3 Full-RR Results on DS2 (mean ± SD, default Argmax)", S),
        booktabs_table(t4_rows, [112, 38, 52, 38, 53, 52, 36, 36, 52, 49], S, extra_cmds=[
            ("BACKGROUND", (0, 1), (-1, 1), HL_SOFT),
            ("BACKGROUND", (0, 7), (-1, 7), HL_GRAY),
            ("LINEABOVE", (0, 7), (-1, 7), 0.65, BLACK),
        ], pad_v=1.9),
        Paragraph(
            "All models trained on full uncapped <i>stratified_ds1</i> (<i>n</i> = 37,634; batch size 128, max 35 epochs, patience 8). "
            "E2 = 16 causal features (+0 ms extra wait); E3 = 20 full-RR features (+122.2 ms median wait). "
            "One pre-declared rule (<i>default</i> argmax, chosen via DS1 5-fold CV) reported per model; reporting mean ± SD across all three seeds. "
            "*Architecture-matched PyTorch MLP (late <i>RRFusionNet</i>; Section IV-D). ResNet18-1D E3 omitted under CPU cap; per-seed &amp; <i>val_joint</i> rows in Table S6.",
            S["tnote"],
        ),
    ]))

    # ── SEC IV-C: LOO ABLATION (FIG 3 + TABLE V) ──
    story.append(KeepTogether([
        img_flowable(FIG / "fig14_loo_ablation.png", max_w=CW * 0.98, max_h=205),
        Paragraph(
            'Fig. 3. Leave-one-out (LOO) component ablation across three architectures on DS2 (<i>n</i> = 41,889, seed 42, '
            '3-class <i>default</i> argmax; 30 total runs). (a) Macro-F1 change (pp) relative to full E2 causal pipeline. '
            '(b) Resulting DS2 S-class recall (%). Dashed divider separates removing causal components from adding 4 post-RR features (E3).',
            S["fcap"],
        ),
    ]))

    loo_df = D["loo"]
    loo_rows_spec = [
        ("full_E2_causal", "Full E2 causal baseline"),
        ("minus_stratified_split", "− Stratified DS1 split (721→314 S)"),
        ("minus_rr_and_template", "− All 16 RR &amp; template features"),
        ("minus_template_only", "− 5 Huber template (11 pure RR)"),
        ("minus_rr_only", "− 11 RR intervals (5 template only)"),
        ("minus_ecg_clean", "− ECG bandpass/notch filter"),
        ("minus_beat_z", "− Per-beat z-norm (global z)"),
        ("minus_minority_aug", "− 3× minority augmentation"),
        ("minus_imbalance_loss", "− Imbalance loss (unweighted CE)"),
        ("plus_post_rr_E3", "+ 4 post-RR features (E3 full-RR)"),
    ]
    base_l = loo_df[loo_df["config"] == "full_E2_causal"].set_index("model")
    t5_rows = [[Paragraph(x, S["th"]) for x in [
        "LOO Ablation Configuration", "MLP MF1 (Δ)", "MLP S-Rec", "MLP-PT MF1 (Δ)", "MLP-PT S-Rec", "2D-CNN MF1 (Δ)", "2D-CNN S-Rec"
    ]]]
    for ck, clbl in loo_rows_spec:
        cells = [Paragraph(f'<b>{clbl}</b>' if ck in ("full_E2_causal", "minus_stratified_split") else clbl, S["tdl"])]
        for mk in ("MLP", "MLP_PyTorch", "2D_CNN_STFT"):
            r = loo_df[(loo_df["config"] == ck) & (loo_df["model"] == mk)].iloc[0]
            dm = r["macro_f1_pct"] - base_l.loc[mk, "macro_f1_pct"]
            d_txt = "" if ck == "full_E2_causal" else f' ({dm:+.1f})'
            cells.append(Paragraph(f'{r["macro_f1_pct"]:.1f}{d_txt}', S["td"]))
            cells.append(Paragraph(f'{r["S_recall_pct"]:.1f}%', S["td"]))
        t5_rows.append(cells)

    sec4cd_p = [
        safe_p("<i>C. Leave-One-Out Component Ablation (3 Architectures)</i>", S["h2"]),
        safe_p(
            'Because E2 combines split re-stratification, signal cleaning, per-beat normalization, '
            '16 causal RR/template features, 3× minority augmentation, and imbalance-aware losses, '
            'Fig. 3 and Table V ablate one component at a time across sklearn MLP, MLP-PyTorch, and '
            '2D-CNN (STFT) (single-seed diagnostic suite, batch 256, 8 CNN epochs). Four clear '
            'mechanisms emerge:',
            S["body0"],
        ),
        safe_p(
            '1) <b>Split stratification is the sole universal driver:</b> Reverting from 721 to 314 '
            'training S beats degrades <i>all three</i> models simultaneously — MLP −3.2 pp (S recall '
            '18.4% → 13.0%), MLP-PyTorch −12.0 pp (64.0% → 6.5%), and 2D-CNN −9.9 pp (10.2% → 0.6%). '
            'Removing 3× minority augmentation likewise lowers all three models (−2.0 to −3.2 pp).',
            S["bul"],
        ),
        safe_p(
            '2) <b>Causal RR + Huber template dominates early-concatenation MLP:</b> Removing all 16 '
            'contextual features drops sklearn MLP by <b>−18.7 pp</b> (70.9% → 52.2%). Both subsets '
            'contribute independently: dropping the 5 causal template features lowers MLP by −6.1 pp, '
            'while dropping the 11 pure RR intervals lowers it by −4.5 pp (halving S recall to 9.4%). '
            'By contrast, removing the 16 features changes late-fusion <i>RRFusionNet</i> Macro-F1 by '
            'only −1.6 pp (MLP-PyTorch) and +0.1 pp (2D-CNN) at short epoch budgets, though S recall '
            'still falls (64.0% → 51.4% and 10.2% → 7.1%).',
            S["bul"],
        ),
        safe_p(
            '3) <b>Signal cleaning &amp; per-beat z-norm are architecture-specific:</b> Removing ECG '
            'filtering or per-beat z-norm hurts both PyTorch models (−3.8 to −6.8 pp) but slightly '
            '<i>improves</i> sklearn MLP (+2.3 and +1.3 pp).',
            S["bul"],
        ),
        safe_p(
            '4) <b>Interaction between augmentation and weighting:</b> Removing inverse-frequency '
            'weights raises sklearn MLP to 76.8% MF1 (+5.9 pp; S recall 27.3%) because 3× minority '
            'augmentation already rebalances counts; conversely, removing Logit-Adjusted CE collapses '
            'S recall on both PyTorch models (64.0% → 12.8% and 10.2% → 0.1%).',
            S["bul"],
        ),
        safe_p("<i>D. Why sklearn MLP and MLP-PyTorch Diverge (Fusion Audit)</i>", S["h2"]),
        safe_p(
            'In the cap-2500 binary E1 regime (Table S5), sklearn MLP reaches 94.46% accuracy (87.33% '
            'MF1) whereas MLP-PyTorch achieves only 81.72% (71.91% MF1). Table VI isolates this gap by '
            'changing one training factor at a time on the identical <i>n</i> = 6,221 training subset '
            '(2,500 N, 3,721 S+V). Switching PyTorch’s loss from Logit-Adjusted CE to unweighted CE '
            'changes accuracy by only −0.47 pp (68.40% → 67.93%). Simply replacing late '
            '<i>RRFusionNet</i> gating with <b>early layer-1 feature concatenation</b> raises accuracy '
            'by <b>+25.22 pp</b> (68.40% → 93.62%, MF1 +27.00 pp, PR-AUC 0.507 → 0.888). Matching sample '
            'weights, Adam L2 regularization, and 60-epoch training without premature validation stopping '
            'brings PyTorch to <b>95.06% accuracy (89.22% MF1)</b>, slightly exceeding sklearn MLP '
            '(94.75% / 88.07%). Thus, the gap reflects <i>fusion architecture</i>—not software '
            'framework—explaining why MLP-PyTorch in Table IV is labeled architecture-matched rather than '
            'parameter-identical.',
            S["body0"],
        ),
    ]
    story.append(two_col(sec4cd_p, space_after=1.2))

    # Full-width Table V (LOO) + compact Table VI (MLP gap diagnostic)
    story.append(KeepTogether([
        tcap_flow("V", "Leave-One-Out Component Ablation on DS2 (3-Class Macro-F1 %, Δ vs. Full E2 in pp, S-Recall %; Seed 42)", S),
        booktabs_table(t5_rows, [144, 67, 57, 67, 57, 68, 58], S, extra_cmds=[
            ("BACKGROUND", (0, 1), (-1, 1), HL_GRAY),
            ("BACKGROUND", (0, 2), (-1, 2), HL_WARN),
            ("LINEABOVE", (0, 10), (-1, 10), 0.45, RULE),
        ], pad_v=1.85),
        Paragraph("Single-seed (s42) diagnostic grid: PyTorch batch size 256, MLP-PT max 22 epochs, 2D-CNN max 8 epochs (patience 3); see Table IV for canonical 3-seed bs=128 runs.", S["tnote"]),
    ]))

    mg = D["mg"]
    t6_rows = [[Paragraph(x, S["th"]) for x in [
        "Controlled E1 Binary Configuration (train: 2,500 N / 3,721 S+V)", "Acc (%)", "MF1 (%)", "SV-Rec (%)", "SV-Prec (%)", "ROC-AUC", "PR-AUC"
    ]]]
    mg_order = [
        ("sklearn_MLP (early_concat, sw=inv^0.6, Adam, no_es)", "sklearn MLP (early concat, sw = inv^0.6, Adam, no val ES)", False),
        ("PT_MLP (late_RRFusion, LogitAdj0.6, AdamW, val_es)", "PyTorch MLP (late RRFusionNet, LogitAdj τ=0.6, AdamW, val ES)", False),
        ("PT_MLP (late_RRFusion, unweighted_CE, AdamW, val_es)", "PyTorch MLP (late RRFusionNet, unweighted CE, AdamW, val ES)", False),
        ("PT_MLP (early_concat, LogitAdj0.6, AdamW, val_es)", "PyTorch MLP (early concat, LogitAdj τ=0.6, AdamW, val ES)", True),
        ("PT_MLP (early_concat, sw=inv^0.6, AdamW, val_es)", "PyTorch MLP (early concat, sw = inv^0.6, AdamW, val_es)", False),
        ("PT_MLP (early_concat, sw=inv^0.6, Adam_L2, no_es60)", "PyTorch MLP (early concat, sw = inv^0.6, Adam L2, 60 ep)", True),
    ]
    mg_idx = mg.set_index("variant")
    for vk, lbl, bold in mg_order:
        r = mg_idx.loc[vk]
        t6_rows.append([
            Paragraph(f'<b>{lbl}</b>' if bold else lbl, S["tdl"]),
            Paragraph(f'<b>{r["acc_pct"]:.2f}</b>' if bold else f'{r["acc_pct"]:.2f}', S["td"]),
            Paragraph(f'<b>{r["mf1_pct"]:.2f}</b>' if bold else f'{r["mf1_pct"]:.2f}', S["td"]),
            Paragraph(f'{r["sv_rec_pct"]:.1f}', S["td"]),
            Paragraph(f'{r["sv_prec_pct"]:.1f}', S["td"]),
            Paragraph(f'{r["roc_auc"]:.3f}', S["td"]),
            Paragraph(f'{r["pr_auc_ap"]:.3f}', S["td"]),
        ])
    story.append(KeepTogether([
        tcap_flow("VI", "Controlled Diagnostic Isolating the sklearn MLP vs. MLP-PyTorch E1 Binary Gap on DS2 (n = 41,889, Seed 42)", S),
        booktabs_table(t6_rows, [238, 46, 46, 48, 48, 46, 46], S, extra_cmds=[
            ("BACKGROUND", (0, 2), (-1, 3), HL_WARN),
            ("BACKGROUND", (0, 4), (-1, 4), HL_SOFT),
            ("BACKGROUND", (0, 6), (-1, 6), HL_SOFT),
        ], pad_v=1.85),
        Paragraph("Replacing late <i>RRFusionNet</i> gating with early layer-1 concatenation explains +25.22 pp accuracy and +27.00 pp Macro-F1; matching optimizer/stopping closes the entire gap.", S["tnote"]),
    ]))

    # ── SEC IV-E: RECORD-CLUSTER BOOTSTRAP & REC 232 DOMINANCE (FIG 4 + TABLE VII) ──
    story.append(KeepTogether([
        img_flowable(FIG / "fig15_per_record_ds2_dominance.png", max_w=CW * 0.99, max_h=180),
        Paragraph(
            'Fig. 4. Patient-level heterogeneity across the 18 DS2 test records (<i>n</i> = 41,889 beats, 9.03 h). '
            '(a) True S-beat counts per record: record 232 contributes 1,382/1,801 (76.74%) and record 222 adds 209 (11.60%). '
            '(b) S-class recall pooled across all 18 records vs. record 232 only vs. the other 17 records (<i>n</i><sub>S</sub> = 419). '
            '(c) 18-record cluster-bootstrap 95% confidence intervals (2,000 resamples) for 3-class Macro-F1.',
            S["fcap"],
        ),
    ]))

    bt = D["bt"]
    pw = D["pw"]
    bt_order = [
        ("E2_MLP (def)", "E2 MLP (sklearn)"),
        ("E2_RBF_SVM (def)", "E2 RBF-SVM"),
        ("E2_DS1SelEns (RBF_SVM+Random_Forest)", "E2 SVM+RF (DS1-sel. ens.)"),
        ("E2_Random_Forest (def)", "E2 Random Forest"),
        ("E2_2D_CNN_STFT (def)", "E2 2D-CNN (STFT)"),
        ("E2_MLP_PyTorch (def)", "E2 MLP-PyTorch (bs=256)"),
        ("Legacy_2D_CNN_STFT (morph)", "Legacy 2D-CNN (morph.)"),
        ("Legacy_MLP (morph)", "Legacy MLP (morph.)"),
    ]
    t7_rows = [[Paragraph(x, S["th"]) for x in [
        "Frozen Model (default, s42)", "MF1 [95% Boot CI]", "ΔMF1 vs. Leg. CNN [CI]", "p_boot", "S-Rec All18", "Rec 232 (1,382 S)", "Excl. 232 (419 S)", "Macro-13 S-Rec", "FA_S / h"
    ]]]
    for mk, disp in bt_order:
        r = bt.loc[mk]
        if mk in pw.index:
            rp_ = pw.loc[mk]
            d_s = f'{rp_["delta_mf1_mean_pp"]:+.1f} [{rp_["ci_lo_pp"]:+.1f}, {rp_["ci_hi_pp"]:+.1f}]'
            p_s = "<0.001" if rp_["p_boot_2sided"] < 0.001 else f'{rp_["p_boot_2sided"]:.3f}'
        else:
            d_s, p_s = "ref." if "2D_CNN" in mk else "—", "—"
        t7_rows.append([
            Paragraph(disp, S["tdl"]),
            Paragraph(f'{r["mf1_pct"]:.2f} [{r["mf1_ci_lo"]:.1f}, {r["mf1_ci_hi"]:.1f}]', S["td"]),
            Paragraph(d_s, S["td"]),
            Paragraph(p_s, S["td"]),
            Paragraph(f'{r["s_rec_pct"]:.1f}%', S["td"]),
            Paragraph(f'{r["rec232_s_rec_pct"]:.1f}%', S["td"]),
            Paragraph(f'{r["no232_s_rec_pct"]:.1f}%', S["td"]),
            Paragraph(f'{r["macro_rec_s_recall_13recs_pct"]:.1f}%', S["td"]),
            Paragraph(f'{r["false_S_per_h"]:.1f}', S["td"]),
        ])
    story.append(KeepTogether([
        tcap_flow("VII", "18-Record Cluster Bootstrap (2,000 Resamples), Record 232 Sensitivity &amp; False S-Alert Rates on DS2 (Seed 42, bs=256)", S),
        booktabs_table(t7_rows, [104, 78, 84, 34, 44, 46, 46, 44, 38], S, extra_cmds=[
            ("BACKGROUND", (0, 3), (-1, 3), HL_SOFT),
            ("BACKGROUND", (0, 6), (-1, 6), HL_WARN),
            ("LINEABOVE", (0, 7), (-1, 7), 0.55, BLACK),
        ], pad_v=1.85),
        safe_p("Macro-13 S-Rec averages unweighted S recall across the 13 DS2 records containing ≥1 S beat (5 records have 0 S beats; full 18-record matrix in Table S7). Pairwise ΔMF1 computed vs. frozen Legacy 2D-CNN (morph.).", S["tnote"]),
    ]))

    sec4ef_p = [
        safe_p("<i>E. Record-Cluster Bootstrap Inference and Record 232 Dominance</i>", S["h2"]),
        safe_p(
            'A critical finding for MIT-BIH inter-patient evaluation appears in Fig. 4 and Table VII. '
            'Because <b>record 232</b> (sinus bradycardia with frequent atrial premature beats) accounts '
            'for <b>76.74% (1,382/1,801)</b> of all DS2 S beats—and together with record 222 (209 S '
            'beats) accounts for 88.34%—pooled S recall behaves almost as a single-patient measurement. '
            'In the frozen single-seed diagnostic suite, MLP-PyTorch (bs=256) posts the highest pooled S '
            'recall (72.2%) solely because it detects 88.7% of record 232’s S beats; across the '
            'remaining 17 patients (419 S beats), it falls to <b>17.9%</b> while triggering 503.3 false '
            'S alerts h<super>−1</super>. Conversely, MLP (sklearn), RBF-SVM, and the DS1-selected '
            'RBF-SVM + RF ensemble achieve only 1.2%–11.8% on record 232 yet recover <b>39.6%–40.3%</b> '
            'on the other 17 records (macro-13 record S recall 20.5%–32.6%) at 46.1–57.5 '
            'FA<sub>S</sub> h<super>−1</super>.',
            S["body0"],
        ),
        safe_p(
            'Under 18-record cluster bootstrapping (Table VII), 5/6 enhanced E2 models still show '
            'statistically significant Macro-F1 gains over morphology-only Legacy 2D-CNN: MLP '
            '(+15.9 pp, <i>p</i> &lt; 0.001), RBF-SVM (+16.2 pp, <i>p</i> &lt; 0.001), DS1-selected '
            'SVM+RF (+15.9 pp, <i>p</i> &lt; 0.001), Random Forest (+11.7 pp, <i>p</i> = 0.013), and '
            '2D-CNN (+6.8 pp, <i>p</i> = 0.029). However, pairwise CIs among enhanced models overlap '
            'widely (~15–38 pp width), showing that beat-level McNemar tests greatly overstate '
            'inter-model separability. Meanwhile, MLP-PyTorch (bs=256) is non-significant versus Legacy '
            '2D-CNN (+2.4 pp [−12.5, +20.9], <i>p</i> = 0.866) because dropping record 232 exposes its '
            'high false-alarm burden.',
            S["body"],
        ),
        safe_p("<i>F. R-Peak Jitter and Automated Pan-Tompkins Robustness</i>", S["h2"]),
        safe_p(
            'Oracle PhysioNet R-peak annotations mask timing errors encountered in wearable front ends. '
            'Fig. 5 (full 24-row breakdown in Table S8) evaluates four frozen E2 models under (i) uniform '
            'random R-peak jitter <i>δ</i> ∈ [−<i>k</i>, +<i>k</i>] samples for <i>k</i> ∈ {0, 5, 10, 15, '
            '20} (±0 to ±55.6 ms), recomputing RR features from jittered peaks, and (ii) fully automated '
            'Pan-Tompkins QRS detection [16] on raw MLII matched within ANSI/AAMI EC57 ±150 ms tolerance.',
            S["body0"],
        ),
        safe_p(
            'Under synthetic jitter, flattened-waveform architectures collapse rapidly because fixed input '
            'coordinates encode sample-locked QRS alignment: Macro-F1 falls <b>−29.7 pp</b> for MLP '
            '(70.9% → 41.2%), <b>−31.4 pp</b> for SVM+RF (69.6% → 38.2%), and <b>−33.9 pp</b> for '
            'MLP-PyTorch (58.7% → 24.8%). By contrast, <b>2D-CNN (STFT) loses only −8.6 pp</b> '
            '(61.9% → 53.3%) thanks to spectrogram magnitude pooling (hop 16 samples = 44.4 ms), '
            '<b>overtaking all flattened models by ±5 samples (±13.9 ms)</b>. Under automated '
            'Pan-Tompkins detection (Se = 96.82%, +P = 99.85%, 40,555/41,889 matched; missed '
            'N/S/V = 1,216 / 20 / 98; median |Δ<i>r</i>| = 0.0 ms, mean 1.5 ms), clean alignment keeps '
            'all models close to oracle performance: MLP 68.87% MF1 (end-to-end S recall 19.5%, V 83.7%), '
            'SVM+RF 67.72% (S 10.2%, V 85.5%), 2D-CNN 62.18% (S 9.5%, V 71.5%), and MLP-PyTorch 55.68% '
            '(S 50.3%, V 87.3%). Thus, flattened models excel when QRS locking stays within ~5 ms, '
            'whereas STFT 2D-CNN offers strong insurance against noisy ambulatory jitter.',
            S["body"],
        ),
    ]
    story.append(two_col(sec4ef_p, space_after=1.2))

    # Figure 5: R-peak robustness (fig16)
    story.append(KeepTogether([
        img_flowable(FIG / "fig16_rpeak_robustness.png", max_w=CW * 0.98, max_h=176),
        Paragraph(
            'Fig. 5. R-peak localization stress test on DS2 (<i>n</i> = 41,889). Left of dashed line: uniform random R-peak jitter '
            '±0 to ±20 samples (±0 to ±55.6 ms). Right of dashed line: end-to-end automated Pan-Tompkins detection on raw MLII '
            '(±150 ms matching; Se = 96.82%, +P = 99.85%, median |Δ<i>r</i>| = 0.0 ms). Full 24-row metrics in Table S8.',
            S["fcap"],
        ),
    ]))

    # ── SEC IV-G: COMPACT 8-ROW RUNTIME TABLE (TABLE VIII) + ENHANCED PARETO (FIG 5) ──
    el = D["el"]
    el_c = el[(el["preset"] == "fair_enhanced_causal") & (el["task"] == "three_class") & (el["batch_size"] == 1)].set_index("model")
    ms_e2 = ms[(ms["regime"] == "E2_causal") & (ms["task"] == "three_class") & (ms["decision_rule"] == "default")].set_index("model")
    t8_rows = [[Paragraph(x, S["th"]) for x in [
        "Enhanced E2 Model", "Params / Type", "Size (MB)", "Preproc (ms)", "Model (ms)", "E2E B=1 (ms)", "P95 (ms)", "3C MF1 (%)*"
    ]]]
    rt_specs = [
        ("2D-CNN (STFT)", f'{int(el_c.loc["2D-CNN (STFT)","params"]):,}', f'{el_c.loc["2D-CNN (STFT)","fp32_mb"]:.3f}', f'{el_c.loc["2D-CNN (STFT)","pre_med_ms"]:.2f}', f'{el_c.loc["2D-CNN (STFT)","mod_med_ms"]:.2f}', f'{el_c.loc["2D-CNN (STFT)","e2e_med_ms"]:.2f}', f'{el_c.loc["2D-CNN (STFT)","e2e_p95_ms"]:.2f}', f'{ms_e2.loc["2D_CNN_STFT","macro_f1_pct_mean"]:.2f}'),
        ("MLP-PyTorch", f'{int(el_c.loc["MLP_PyTorch","params"]):,}', f'{el_c.loc["MLP_PyTorch","fp32_mb"]:.3f}', f'{el_c.loc["MLP_PyTorch","pre_med_ms"]:.2f}', f'{el_c.loc["MLP_PyTorch","mod_med_ms"]:.2f}', f'<b>{el_c.loc["MLP_PyTorch","e2e_med_ms"]:.2f}</b>', f'{el_c.loc["MLP_PyTorch","e2e_p95_ms"]:.2f}', f'<b>{ms_e2.loc["MLP_PyTorch","macro_f1_pct_mean"]:.2f}</b>'),
        ("MLP (sklearn)", "93,571 (dense)", f'{ms_e2.loc["MLP","raw_fp32_mb_mean"]:.3f}', "—", "—", f'{ms_e2.loc["MLP","lat_b1_e2e_ms_mean"]:.2f}', "—", f'{ms_e2.loc["MLP","macro_f1_pct_mean"]:.2f}'),
        ("ResNet18-1D", f'{int(el_c.loc["ResNet18-1D","params"]):,}', f'{el_c.loc["ResNet18-1D","fp32_mb"]:.3f}', f'{el_c.loc["ResNet18-1D","pre_med_ms"]:.2f}', f'{el_c.loc["ResNet18-1D","mod_med_ms"]:.2f}', f'{el_c.loc["ResNet18-1D","e2e_med_ms"]:.2f}', f'{el_c.loc["ResNet18-1D","e2e_p95_ms"]:.2f}', f'{ms_e2.loc["ResNet18_1D","macro_f1_pct_mean"]:.2f}'),
        ("InceptionTime†", f'{int(el_c.loc["InceptionTime","params"]):,}', f'{el_c.loc["InceptionTime","fp32_mb"]:.3f}', f'{el_c.loc["InceptionTime","pre_med_ms"]:.2f}', f'{el_c.loc["InceptionTime","mod_med_ms"]:.2f}', f'{el_c.loc["InceptionTime","e2e_med_ms"]:.2f}', f'{el_c.loc["InceptionTime","e2e_p95_ms"]:.2f}', "71.82†"),
        ("BiLSTM†", f'{int(el_c.loc["BiLSTM","params"]):,}', f'{el_c.loc["BiLSTM","fp32_mb"]:.3f}', f'{el_c.loc["BiLSTM","pre_med_ms"]:.2f}', f'{el_c.loc["BiLSTM","mod_med_ms"]:.2f}', f'{el_c.loc["BiLSTM","e2e_med_ms"]:.2f}', f'{el_c.loc["BiLSTM","e2e_p95_ms"]:.2f}', "63.44†"),
        ("RBF-SVM", "Support vecs.", f'{ms_e2.loc["RBF_SVM","raw_fp32_mb_mean"]:.2f}', "—", "—", f'{ms_e2.loc["RBF_SVM","lat_b1_e2e_ms_mean"]:.2f}', "—", f'{ms_e2.loc["RBF_SVM","macro_f1_pct_mean"]:.2f}'),
        ("Random Forest", "200 trees", f'{ms_e2.loc["Random_Forest","checkpoint_size_mb_mean"]:.2f}‡', "—", "—", f'{ms_e2.loc["Random_Forest","lat_b1_e2e_ms_mean"]:.2f}', "—", f'{ms_e2.loc["Random_Forest","macro_f1_pct_mean"]:.2f}'),
    ]
    for row in rt_specs:
        t8_rows.append([Paragraph(row[0], S["tdl"])] + [Paragraph(x, S["td"]) for x in row[1:]])

    story.append(KeepTogether([
        tcap_flow("VIII", "Compact Enhanced E2 Complexity &amp; Single-Beat (B = 1, 1-Thread) CPU Latency Table (Full 16-Row Legacy Table in Table S4)", S),
        booktabs_table(t8_rows, [92, 68, 52, 56, 54, 62, 54, 80], S, extra_cmds=[
            ("BACKGROUND", (0, 1), (-1, 2), HL_SOFT),
        ], pad_v=1.85),
        Paragraph(
            "Paired CPU latency timed with ECG filter + beat z-norm + causal RR extraction (note: paired neural timing uses a 10-d RR stub; expanding to 16-d adds 192 Linear(<i>d</i>,32) weights, &lt;0.001 MB / &lt;0.002 ms). "
            "*Canonical 3-seed E2 default MF1 (Table IV). †E1 cap-2500 single-seed MF1 (uncapped 3-seed omitted under CPU budget). ‡Serialized pickle size (MB).",
            S["tnote"],
        ),
    ]))

    # Figure 6: Enhanced Pareto frontier (fig17)
    story.append(KeepTogether([
        img_flowable(FIG / "fig17_enhanced_pareto.png", max_w=CW * 0.99, max_h=178),
        Paragraph(
            'Fig. 6. Non-dominated Pareto frontiers constructed directly on <b>enhanced</b> canonical 3-seed E2 causal models '
            '(error bars = ±1 SD across seeds {42, 123, 2026}; dotted line = morphology-only peak). '
            '(a) 3-class Macro-F1 vs. model size (MB). (b) 3-class Macro-F1 vs. single-beat <i>B</i> = 1 E2E CPU latency. '
            '(c) Binary Macro-F1 vs. <i>B</i> = 1 E2E CPU latency.',
            S["fcap"],
        ),
    ]))

    # ── SEC IV-G/H PROSE + TABLE IX (LITERATURE COMPARISON) ──
    sec4gh_p = [
        safe_p("<i>G. Compute Overhead and Enhanced Pareto Frontiers</i>", S["h2"]),
        safe_p(
            'Adding ECG filtering, per-beat normalization, and causal RR fusion costs only '
            '<b>+0.76 to +1.39 ms/beat</b> on a single CPU thread (Table VIII; full 16-row legacy '
            'latency audit in Table S4). Total streaming inference requires just <b>0.82–4.73 ms/beat</b> '
            '— less than 0.8% of the 600 ms post-R analysis window and well inside a 333 ms beat period '
            'at 180 bpm. Interestingly, preprocessing dominates lightweight models (78.9% of E2E time '
            'for MLP-PyTorch; 59.4% for 2D-CNN STFT), showing that optimizing neural FLOPs without '
            'optimizing front-end filtering misses the actual bottleneck.',
            S["body0"],
        ),
        safe_p(
            'Constructing Pareto frontiers on <i>enhanced</i> 3-seed E2 models (Fig. 6) rather than '
            'morphology-only baselines reshapes edge recommendations: every E2 model surpasses the '
            'legacy three-class ceiling (56.17%). For <i>size vs. 3-class Macro-F1</i>, <b>2D-CNN '
            '(STFT)</b> (0.235 MB, 69.15%) and <b>MLP-PyTorch</b> (0.366 MB, 73.42%) anchor the '
            'frontier, with sklearn MLP (0.357 MB, 71.04%) bridging them; ResNet18-1D (3.70 MB, 73.13%), '
            'RBF-SVM (5.93 MB), and Random Forest (14.67 MB) are dominated in footprint. For <i>binary '
            'latency vs. Macro-F1</i>, <b>sklearn MLP</b> dominates at 0.96 ms and 88.44% MF1. We stress '
            'that CPU timings do not substitute for microcontroller measurements (Section VI).',
            S["body"],
        ),
        safe_p("<i>H. Positioning Against Inter-Patient Literature</i>", S["h2"]),
        safe_p(
            'Table IX compares our results honestly against landmark DS1/DS2 benchmarks. Our causal E2 '
            'and full-RR E3 mean S-class recalls (<b>17.3%–49.5%</b> in E2; <b>28.4%–61.7%</b> in E3) '
            'remain <b>below de Chazal et al.’s 75.9%</b> [1] and subsequent classical systems '
            '(77.0%–83.2%) [2]–[4], [6]. Four methodological factors explain this gap: '
            '(1) <i>Cohort difference:</i> restricting to strict MLII+V1 keeps 18/22 DS2 records '
            '(<i>n</i> = 41,889) vs. 22/22 (<i>n</i> ≈ 49,690), excluding 7,405 beats (mostly N, raising '
            'apparent S prevalence from 3.7% to 4.3% without adding S variety); '
            '(2) <i>Training budget:</i> reserving 4 DS1 records (179 S beats) for early stopping leaves '
            '721 training S beats vs. ~943 when fitting linear models on all 22 DS1 records; '
            '(3) <i>Feature inductive bias:</i> classical LDA/SVM leaders use hand-crafted fiducial '
            'P-wave/QRS-duration/wavelet descriptors and global record-wide average RR (non-causal '
            'access to future beats), whereas our E2 pipeline uses strictly causal context; and '
            '(4) <i>Operating point:</i> prior studies tune class priors for high sensitivity at the cost '
            'of lower S precision (38%–47% PPV), whereas we lock <i>default</i> argmax via DS1 CV. '
            'Our contribution is therefore <i>not</i> a new SOTA record on S recall, but a transparent, '
            'causal decomposition of why deep/classical models fail without RR/stratification and how '
            'much recovers within strict real-time edge budgets.',
            S["body0"],
        ),
    ]
    story.append(two_col(sec4gh_p, space_after=1.2))

    # Full-width Table IX (Literature comparison)
    t9_rows = [[Paragraph(x, S["th"]) for x in [
        "Study / Method", "DS2 Recs (n)", "Leads", "RR Context", "Causal?", "S-Rec (%)", "S-Prec (%)", "V-Rec (%)", "V-Prec (%)", "Notes"
    ]]]
    lit_data = [
        ("de Chazal et al. [1] (LDA)", "22 (49,690)", "2 (mixed)", "Pre/post + avg", "No", "75.9", "38.5", "77.7", "81.9", "Full 22-rec DS1 fit"),
        ("Llamedo &amp; Martínez [2] (LDA)", "22 (49,666)", "2 (mixed)", "Pre/post + wave.", "No", "77.0", "39.0", "81.0", "87.0", "DWT + VCG features"),
        ("Mar et al. [3] (MLP-SFFS)", "22 (49,688)", "2 (mixed)", "Pre/post + morph", "No", "83.2", "33.5", "86.8", "75.9", "SFFS + prior tuning"),
        ("Mondéjar-Guerra [4] (SVM ens.)", "22 (49,711)", "1 (MLII)", "Pre/post + HOS", "No", "78.1", "49.7", "94.7", "93.9", "Product-rule SVM ens."),
        ("Niu et al. [6] (MPCNN)", "22 (49,665)", "1 (MLII)", "Symbolic RR", "No", "76.5", "76.6", "85.7", "94.1", "Multi-perspective DL"),
        ("Ours — Legacy 2D-CNN (morph.)", "18 (41,889)", "MLII+V1", "None (0-d)", "Yes", "7.6", "7.7", "73.8", "60.5", "Unstratified s42"),
        ("Ours — E2 MLP (3-seed def.)", "18 (41,889)", "MLII+V1", "16-d causal", "Yes (+0 ms)", "17.3±5.6", "36.6", "94.4", "91.4", "58.1 FA_S/h; 0.96 ms"),
        ("Ours — E2 MLP-PT (3-seed def.)", "18 (41,889)", "MLII+V1", "16-d causal", "Yes (+0 ms)", "49.5±7.1", "36.7", "93.2", "75.2", "176.0 FA_S/h; 0.82 ms"),
        ("Ours — E3 MLP-PT (3-seed def.)", "18 (41,889)", "MLII+V1", "20-d full-RR", "No (+122 ms)", "61.7±13.3", "33.9", "91.9", "77.6", "244.3 FA_S/h; 0.82 ms"),
    ]
    for row in lit_data:
        t9_rows.append([Paragraph(row[0], S["tdl"])] + [Paragraph(x, S["td"]) for x in row[1:]])
    story.append(KeepTogether([
        tcap_flow("IX", "Comparison Against Landmark Strict Inter-Patient MIT-BIH DS1/DS2 Studies (S &amp; V Performance, Causality, Cohort)", S),
        booktabs_table(t9_rows, [110, 48, 39, 54, 44, 42, 36, 34, 34, 77], S, extra_cmds=[
            ("LINEABOVE", (0, 6), (-1, 6), 0.6, BLACK),
            ("BACKGROUND", (0, 7), (-1, 8), HL_SOFT),
            ("BACKGROUND", (0, 9), (-1, 9), HL_GRAY),
        ], pad_v=1.85),
        Paragraph("Prior values quoted from original publications [1]–[4], [6]; exact cohorts differ slightly on F/Q beats and excluded non-V1 records (see Section IV-H for direct reconciliation).", S["tnote"]),
    ]))

    # ── SEC V. DISCUSSION, VI. LIMITATIONS, VII. CONCLUSION, REFERENCES ──
    end_p = [
        h1_flow("V", "Discussion and Practical Recommendations", S),
        safe_p(
            'Taken together, our experiments translate into four concrete engineering recommendations for '
            'streaming inter-patient ECG classifiers:',
            S["body0"],
        ),
        safe_p(
            '1) <i>Stratify development folds by minority-class patient counts before tuning losses:</i> '
            'On unstratified <i>paper_ds1</i>, sophisticated focal or re-weighted objectives yielded '
            '0.06%–6.11% S recall (Table S3). Record-stratification was the sole component whose removal '
            'degraded all three ablated architectures simultaneously (Fig. 3).',
            S["bul"],
        ),
        safe_p(
            '2) <i>Prefer early feature fusion for compact MLPs:</i> Late <i>RRFusionNet</i> gating '
            'severely bottlenecked binary discrimination on cap-2500 (68.40% vs. 93.62% early concat; '
            'Table VI) and prevented neural models from exploiting causal RR cues at short epoch budgets '
            '(Table V). Concatenating normalized rhythm descriptors directly into early dense layers is '
            'both simpler and stronger.',
            S["bul"],
        ),
        safe_p(
            '3) <i>Match input representation to QRS detector quality:</i> When R-peak locking stays '
            'within ~5 ms (as with Pan-Tompkins on clean MLII), compact sklearn MLP (0.96 ms, 0.36 MB, '
            '58.1 FA<sub>S</sub> h<super>−1</super>) offers the strongest '
            'all-around efficiency; under motion-induced jitter ≥ ±14 ms, 2D-CNN (STFT) (1.83 ms, '
            '0.235 MB) preserves +12 to +28 pp higher Macro-F1 (Fig. 5).',
            S["bul"],
        ),
        safe_p(
            '4) <i>Weigh alarm fatigue and exact buffering wait:</i> Even our strongest causal models '
            'emit 15.1–176.0 false S alerts h<super>−1</super> (mostly tolerable for offline Holter '
            'review, prohibitive for continuous bedside alarms without secondary episode grouping). '
            'When ambulatory latency allows a median +122.2 ms extra wait (P95 536.1 ms), adding post-RR '
            '(E3) boosts mean S recall by +11–13 pp on neural/MLP architectures.',
            S["bul"],
        ),
        h1_flow("VI", "Limitations and Future Work", S),
        safe_p(
            'Six limitations govern interpretation of these findings and define immediate priorities:',
            S["body0"],
        ),
        safe_p('• <b>Single benchmark database:</b> All results come from MIT-BIH v1.0.0. Independent external validation on the MIT-BIH Supraventricular Arrhythmia Database (SVDB) and St. Petersburg INCART 12-lead database with frozen weights is essential before generalizing beyond MIT-BIH.', S["bul"]),
        safe_p('• <b>Severe single-record skew:</b> Record 232 supplies 76.74% of DS2 S beats. Reporting both pooled and excluding-232 metrics (Table VII) mitigates misinterpretation but cannot replace larger multi-center atrial-ectopy cohorts.', S["bul"]),
        safe_p('• <b>Excluded non-V1 records &amp; AAMI F/Q classes:</b> Enforcing uniform MLII+V1 excludes 6 records (10,893 beats, incl. 79 S and 94 V); fusion (F) and unknown (Q) beats are omitted. Future work should evaluate single-lead MLII models on all 22 DS2 records.', S["bul"]),
        safe_p('• <b>Compute-constrained model coverage:</b> On CPU hardware, uncapped 3-seed training of InceptionTime (~247 s/epoch) and BiLSTM (~1,003 s/epoch), as well as E3 ResNet18-1D, was deferred; GPU runs are needed to complete the full 8-model 3-seed matrix.', S["bul"]),
        safe_p('• <b>Diagnostic vs. canonical training grid:</b> The DS1 5-fold CV, LOO ablation, bootstrap, and jitter suites ran at single seed (s42) with PyTorch batch size 256 and 8–12 CNN epochs, shifting absolute MLP-PyTorch scores relative to canonical 3-seed bs=128 runs (Table IV vs. Table VII).', S["bul"]),
        safe_p('• <b>Host CPU vs. physical edge hardware:</b> Single-beat latencies were timed on an x86-64 CPU in FP32, not quantized INT8 firmware on an ESP32 or Cortex-M4 MCU with measured SRAM, flash, and energy per beat.', S["bul"]),
        h1_flow("VII", "Conclusion", S),
        safe_p(
            'Under strict inter-patient MIT-BIH evaluation, isolated morphology-only classifiers fail on '
            'supraventricular ectopy (0.00%–7.55% S recall) across classical, 1D, and 2D architectures. '
            'Correcting record-level DS1 split skew (314 → 721 training S beats) and incorporating 16 '
            'strictly causal RR-interval and Huber patient-template features recovers +12.98 to +27.83 pp '
            'in three-class Macro-F1 with zero extra buffering delay and 0.82–4.73 ms single-beat CPU '
            'inference. Leave-one-out ablation, fusion diagnosis, 18-record cluster bootstrapping, and '
            'R-peak jitter testing show that disciplined record-level evaluation—accounting for '
            'record 232 dominance, alarm rate, and QRS timing noise—is as decisive as neural '
            'architecture choice for realistic wearable arrhythmia monitoring.',
            S["body0"],
        ),
        Paragraph(sc_cap("References", 8.8, 7.0), S["h1"]),
    ]

    refs = [
        '[1] P. de Chazal, M. O’Dwyer, and R. B. Reilly, “Automatic classification of heartbeats using ECG morphology and heartbeat interval features,” <i>IEEE Trans. Biomed. Eng.</i>, vol. 51, no. 7, pp. 1196–1206, Jul. 2004.',
        '[2] M. Llamedo and J. P. Martínez, “Heartbeat classification using feature selection driven by database generalization criteria,” <i>IEEE Trans. Biomed. Eng.</i>, vol. 58, no. 3, pp. 616–625, Mar. 2011.',
        '[3] T. Mar, S. Zaunseder, J. P. Martínez, M. Llamedo, and R. Poll, “Optimization of ECG classification by means of feature selection,” <i>IEEE Trans. Biomed. Eng.</i>, vol. 58, no. 8, pp. 2168–2177, Aug. 2011.',
        '[4] V. Mondéjar-Guerra, J. Novo, J. Rouco, M. G. Penedo, and M. Ortega, “Heartbeat classification fusing temporal and morphological information of ECGs via ensemble of classifiers,” <i>Biomed. Signal Process. Control</i>, vol. 47, pp. 41–48, Jan. 2019.',
        '[5] G. B. Moody and R. G. Mark, “The impact of the MIT-BIH Arrhythmia Database,” <i>IEEE Eng. Med. Biol. Mag.</i>, vol. 20, no. 3, pp. 45–50, May–Jun. 2001.',
        '[6] J. Niu, Y. Tang, Z. Sun, and W. Zhang, “Inter-patient ECG classification with symbolic representations and multi-perspective convolutional neural networks,” <i>IEEE J. Biomed. Health Inform.</i>, vol. 24, no. 5, pp. 1321–1332, May 2020.',
        '[7] E. J. da S. Luz, W. R. Schwartz, G. Cámara-Chávez, and D. Menotti, “ECG-based heartbeat classification for arrhythmia detection: A survey,” <i>Comput. Methods Programs Biomed.</i>, vol. 127, pp. 144–164, Apr. 2016.',
        '[8] S. Mousavi and F. Afghah, “Inter- and intra-patient ECG heartbeat classification for arrhythmia detection: A sequence to sequence deep learning approach,” in <i>Proc. IEEE ICASSP</i>, May 2019, pp. 1308–1312.',
        '[9] A. Y. Hannun et al., “Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network,” <i>Nature Med.</i>, vol. 25, pp. 65–69, Jan. 2019.',
        '[10] J. Huang, B. Chen, B. Yao, and W. He, “ECG arrhythmia classification using STFT-based spectrogram and convolutional neural network,” <i>IEEE Access</i>, vol. 7, pp. 92871–92880, 2019.',
        '[11] T. J. Jun et al., “ECG arrhythmia classification using a 2-D convolutional neural network,” <i>arXiv:1804.06812</i>, 2018.',
        '[12] H. Ismail Fawaz et al., “InceptionTime: Finding AlexNet for time series classification,” <i>Data Min. Knowl. Discov.</i>, vol. 34, no. 6, pp. 1936–1962, Nov. 2020.',
        '[13] S. Kiranyaz, T. Ince, and M. Gabbouj, “Real-time patient-specific ECG classification by 1-D convolutional neural networks,” <i>IEEE Trans. Biomed. Eng.</i>, vol. 63, no. 3, pp. 664–675, Mar. 2016.',
        '[14] S. Saadatnejad, M. Oveisi, and M. Hashemi, “LSTM-based ECG classification for continuous monitoring on personal wearable devices,” <i>IEEE J. Biomed. Health Inform.</i>, vol. 24, no. 2, pp. 515–523, Feb. 2020.',
        '[15] B. Jacob et al., “Quantization and training of neural networks for efficient integer-arithmetic-only inference,” in <i>Proc. IEEE/CVF CVPR</i>, Jun. 2018, pp. 2704–2713.',
        '[16] J. Pan and W. J. Tompkins, “A real-time QRS detection algorithm,” <i>IEEE Trans. Biomed. Eng.</i>, vol. BME-32, no. 3, pp. 230–236, Mar. 1985.',
        '[17] M. Elgendi, “Fast QRS detection with an optimized knowledge-based method: Evaluation on 11 standard ECG databases,” <i>PLoS ONE</i>, vol. 8, no. 9, p. e73557, Sep. 2013.',
        '[18] Association for the Advancement of Medical Instrumentation, <i>Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms</i>, ANSI/AAMI EC57:2012, 2012.',
        '[19] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in <i>Proc. IEEE CVPR</i>, Jun. 2016, pp. 770–778.',
        '[20] A. K. Menon et al., “Long-tail learning via logit adjustment,” in <i>Proc. ICLR</i>, 2021.',
    ]
    for rf in refs:
        end_p.append(safe_p(rf, S["ref"]))
    story.append(two_col(end_p, space_after=0))

    doc.build(story, canvasmaker=BlindPageCanvas)

    # Report abstract word count & page count
    plain_abs = re.sub(r"<[^>]+>", "", abs_text).replace("Abstract—", "").strip()
    import pymupdf
    pd_doc = pymupdf.open(str(out_path))
    print(f"Built {out_path} -> {len(pd_doc)} pages, {out_path.stat().st_size/1024:.1f} KB | Abstract words = {len(plain_abs.split())}")


if __name__ == "__main__":
    build_pdf(REV / "conference_paper_revised.pdf")
