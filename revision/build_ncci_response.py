#!/usr/bin/env python3
"""
Build the formal point-by-point NCCI 2026 Response to Reviewers in BOTH:
  - revision/ncci2026_response_to_reviewers.pdf
  - revision/ncci2026_response_to_reviewers.md
"""
from __future__ import annotations
from pathlib import Path
import re
import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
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
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "revision"

_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("STIX", str(_TTF_DIR / "STIXGeneral.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Bold", str(_TTF_DIR / "STIXGeneralBol.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Italic", str(_TTF_DIR / "STIXGeneralItalic.ttf")))
pdfmetrics.registerFont(TTFont("STIX-BoldItalic", str(_TTF_DIR / "STIXGeneralBolIta.ttf")))
registerFontFamily("STIX", normal="STIX", bold="STIX-Bold", italic="STIX-Italic", boldItalic="STIX-BoldItalic")

PW, PH = A4
ML = MR = 17 * mm
MT = MB = 13.5 * mm
CW = PW - ML - MR
NAVY = colors.HexColor("#1B365D")
TEAL = colors.HexColor("#1F7A8C")
BG_Q = colors.HexColor("#F2F5F9")
BG_A = colors.HexColor("#F8FBF9")
ROW_ALT = colors.HexColor("#F5F7FA")
RULE = colors.HexColor("#CBD5E1")
BLACK = colors.HexColor("#111111")
GRAY = colors.HexColor("#4B5563")

_UP = re.compile(r"([→←≥≤Δ−±×·≈†‡§τ])")


def sp(txt: str, st: ParagraphStyle) -> Paragraph:
    if "Italic" in getattr(st, "fontName", ""):
        return Paragraph(_UP.sub(r'<font name="STIX">\1</font>', txt), st)
    txt = re.sub(r"<i>(.*?)</i>", lambda m: "<i>" + _UP.sub(r'<font name="STIX">\1</font>', m.group(1)) + "</i>", txt, flags=re.S)
    return Paragraph(txt, st)


class LetterCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pages = []
        self.setAuthor(""); self.setCreator(""); self.setProducer("")
        self.setTitle("NCCI 2026 — Point-by-Point Response to Reviewers")

    def showPage(self):
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        n = len(self._pages)
        for p in self._pages:
            self.__dict__.update(p)
            self.saveState()
            self.setFont("STIX", 7.6); self.setFillColor(GRAY)
            if self._pageNumber > 1:
                self.drawString(ML, PH - 10.5 * mm, "NCCI 2026 Revision — Point-by-Point Response to Reviewers")
                self.drawRightString(PW - MR, PH - 10.5 * mm, "Submission 02J41Q8G")
                self.setStrokeColor(RULE); self.setLineWidth(0.4)
                self.line(ML, PH - 11.8 * mm, PW - MR, PH - 11.8 * mm)
            self.drawCentredString(PW / 2, 9.5 * mm, f"Page {self._pageNumber} of {n}")
            self.restoreState()
            super().showPage()
        super().save()


ITEMS = [
    (
        "Comment 1",
        "Supraventricular (S) Class Collapse, Per-Class Metrics & Clinical Claims",
        "Address the severe failure in S-class detection (0–7.55% recall), report complete per-class Precision, Recall, and F1 in the main text, explain technically why S-class detection collapses under isolated morphology and class weighting, and moderate clinical readiness claims.",
        "• <b>Complete per-class metrics added to main text:</b> Table III (3-seed float32 morphology-only baseline) and Table VI (3-seed causal 16-feature pipeline) now report full per-class <b>Precision, Recall, and F1</b> for all three AAMI classes (N, S, and V), alongside Accuracy, Balanced Accuracy, Macro-F1 (mean ± SD), and hourly false S alerts.<br/>"
        "• <b>Measured technical explanation (not assertion):</b> Table IV and Fig. 2(a) measure same-record QRS Pearson correlation across all 41,889 DS2 beats: median MLII correlation is <b>0.995</b> (IQR 0.988–0.997) for N versus <b>0.993</b> (0.988–0.996) for S—a single-feature ROC-AUC of only <b>0.562</b> (near chance)—contrasted with <b>0.620</b> (ROC-AUC <b>0.988</b>) for aberrant V beats. Meanwhile, causal pre-RR ratio (RR<sub>pre</sub>/loc<sub>20</sub>) reaches ROC-AUC <b>0.690</b> and 1-beat pause ratio reaches <b>0.742</b>. This directly explains why inverse-frequency class weighting fails (dedicated 12-run float32 ablation shifted 2D-CNN S recall from 12.38% unweighted down to 1.50% inverse-weighted due to gradient variance without separating features), compounded by the original unstratified DS1 split putting 65.1% (586/900) of DS1 S beats in validation.<br/>"
        "• <b>Moderated title &amp; clinical framing:</b> Kept the manuscript's original balanced title (<i>“Balancing Clinical Performance and Computational Efficiency in Isolated Two-Lead ECG Heartbeat Classification”</i>). Removed all overclaiming adjectives and explicitly state in Abstract, Table VI, and Limitation (4) that modest S precision (31.1%–47.9%), record-232 dominance (76.7% of DS2 S beats), and elevated false S alerts (15.1–226.1/h across 3-seed Table VI models; up to 503.3/h on a seed-42 late-fusion diagnostic run) make these models suitable only for retrospective triage or clinician-reviewed screening—<i>not</i> autonomous clinical alerting.",
        "Abstract; Sec. IV-A &amp; IV-C; Tables III, IV, VI; Figs. 2–3; Sec. V (Lim. 4)"
    ),
    (
        "Comment 2",
        "End-to-End Efficiency, Paired Latency Breakdown & Edge Hardware Claims",
        "Report complete end-to-end latency splitting preprocessing (including STFT and QRS detection) from model inference with explicit batch size, warm-up passes, repetitions, and hardware/software specs; include FLOPs/MACs and memory; avoid unverified edge-device latency claims.",
        "• <b>Exact paired single-thread timing (true 16-d inputs):</b> Re-ran all nine architectures on an Intel Xeon @ 2.60 GHz (2 vCPUs, 1 core/socket, 3.8 GiB RAM; Python 3.11.2, PyTorch 2.15.0, scikit-learn 1.9.1, SciPy 1.17.1, NumPy 2.4.6), pinned to 1 thread (OMP/MKL/OpenBLAS/PyTorch = 1), using <b>50 warm-up + 300 timed repeats</b> at B = 1 and 5 warm-up + 20 repeats at B = 128. Every row feeds exact 16-d causal inputs and satisfies <b>t<sub>pre</sub> + t<sub>mod</sub> = t<sub>e2e</sub> identically</b> (Table VII, Fig. 5a).<br/>"
        "• <b>Preprocessing &amp; STFT share + QRS overhead:</b> Preprocessing accounts for <b>90.3%</b> of early-concat PyTorch MLP (0.769 + 0.083 = 0.852 ± 0.055 ms/beat), <b>78.4%</b> of scikit-learn MLP (1.350 ms/beat), and <b>60.9%</b> of 2D-CNN including STFT (1.233 + 0.792 = 2.025 ms/beat). Full-record Pan-Tompkins QRS detection adds <b>0.013 ms/beat</b> amortized.<br/>"
        "• <b>MACs, FLOPs, peak activation RAM &amp; unified model size:</b> Table VII reports exact MACs/FLOPs (93.4k MACs for MLP vs. 3.25M for 2D-CNN vs. 14.63M for ResNet18-1D), analytical peak FP32 activation buffers (3.3 KB for MLP vs. 104.0 KB for 2D-CNN), and three distinct size definitions: raw FP32 tensor bytes, serialized disk size, and analytical INT8 weight bytes.<br/>"
        "• <b>Honest removal of unverified edge claims:</b> Removed “edge” from the title and keywords. Simulated per-channel symmetric INT8 quantization on DS2 confirms negligible drift (MLP: 71.49% → 71.51% macro-F1, mean Δ = +0.02 pp; 91.4 KB weights), and standalone C headers were exported for future ESP32 profiling, while explicitly stating in Abstract, Sec. III-D, Sec. IV-E, Table VIII, and Limitation (7) that <i>no physical microcontroller execution or power draw has been measured yet</i>.",
        "Abstract; Sec. III-D &amp; IV-E; Tables VII–VIII; Fig. 5; Sec. V (Lim. 7)"
    ),
    (
        "Comment 3",
        "Multi-Seed Variance, Full Hyperparameters & Reproducibility",
        "Replace single-seed runs with multi-seed mean ± SD results across both baseline and proposed regimes; provide complete architecture and hyperparameter tables, preprocessing/augmentation specs, and clear separation of pre-declared vs. exploratory choices.",
        "• <b>3-seed baselines AND 3-seed enhanced models:</b> Newly executed 3-seed {42, 123, 2026} <b>float32</b> unstratified morphology-only reruns across RBF-SVM, Random Forest, MLP, and 2D-CNN (binary + 3-class; 24 fits, Table III), reconciling the original single-seed float16 2D-CNN result (56.17% MF1, 7.55% S recall) against float32 (50.89% ± 2.41% MF1, 3.61% ± 0.29% S recall). All enhanced causal (E2) and lookahead (E3) models also report 3-seed mean ± SD (Tables V–VI), explicitly noting that &lt; 1 SD differences (e.g., ResNet18-1D 73.13 ± 0.53% vs. MLP 71.04 ± 2.24%) overlap statistically.<br/>"
        "• <b>Complete main-text architecture &amp; hyperparameter table:</b> Table II specifies layer dimensions, kernels, STFT settings (Hann window, n<sub>fft</sub>=64, hop=16, 48-sample overlap, 2×32×32), exact SVM support vectors (4,093), RF nodes (177,870), neural parameter counts (61,347–965,091), optimizers, learning rates, weight decay, loss functions (logit-adjusted CE, τ = 0.6), batch sizes, patience, and exact compute-budget scope for InceptionTime (247 s/ep) and BiLSTM (1,003 s/ep).<br/>"
        "• <b>Exact causality, template, and protocol rules:</b> Sec. III-B–D document filter order/cutoff (4th-order Butterworth 0.5–40 Hz + 60 Hz notch, noting zero-phase intra-window vs. live causal IIR), rolling past medians (loc<sub>5/20/100</sub>), cold start (i = 0), post-scoring Huber template updates (α = 0.20/0.04, clip ±1.25), shared 3× augmentation bounds, pre-declared DS1 5-fold CV selection (default argmax selected 5/5 times), and exploratory single-seed labels for Fig. 2(b) and Fig. 4.",
        "Sec. III-B, III-C &amp; III-D; Tables II, III, V, VI; Figs. 2–4"
    ),
    (
        "Comment 4",
        "Isolated-Beat Assumption, Oracle R-Peaks & Exact Buffering Delay",
        "Explicitly disclose ground-truth (oracle) R-peak usage, assess automated R-peak detection sensitivity, clarify how RR intervals handle excluded F/Q beats, and quantify the exact buffering delay of post-beat features.",
        "• <b>Oracle R-peaks stated up front:</b> Explicitly disclosed in the Abstract, Sec. III-A, and Limitation (2).<br/>"
        "• <b>Automated Pan-Tompkins sensitivity check:</b> Sec. IV-D reports matching 40,555 / 41,889 DS2 beats (±150 ms tolerance; Se = 96.82%, +P = 99.85%, median |Δr| = 0.0 ms; 1,334 missed beats: 1,216 N, 20 S, 98 V), yielding modest macro-F1 shifts on matched beats (MLP 70.90% → 68.87%; 2D-CNN 61.93% → 62.18%; SVM+RF 69.58% → 67.72%).<br/>"
        "• <b>Exact all-beat vs. retained N/S/V RR audit:</b> Checked all 41,889 DS2 beats against full PhysioNet annotation files (413 excluded F/Q beats): only <b>391 beats (0.93%)</b> exhibit a previous-RR discrepancy &gt; 1 ms (and 0.93% for next-RR). Reported transparently in Sec. III-A.<br/>"
        "• <b>Exact delay formula (Eq. 1):</b> Because the 324-sample window already buffers 600 ms post-R ([r−108, r+216)) and loc<sub>20</sub> is strictly past, causal regime E2 adds <b>0 ms</b> extra delay, while offline lookahead E3 adds exactly Δ<sub>extra</sub>(i) = max(600 ms, RR<sub>next,i</sub>) − 600 ms: median <b>122.2 ms</b> (IQR 25.0–272.2 ms; mean 186.3 ms; P95 536.1 ms; 21.32% zero extra wait).",
        "Abstract; Sec. III-A, III-B (Eq. 1) &amp; IV-D; Sec. V (Lim. 2)"
    ),
    (
        "Comment 5",
        "Recent Inter-Patient Literature (2021–2026) & Verified Citations",
        "Strengthen the Related Work with recent (2021–2026) lightweight and inter-patient ECG studies, clearly situate the paper's contribution relative to prior work, and ensure every citation is accurately attributed.",
        "• <b>Expanded Related Work &amp; Table I (2004–2026):</b> Added verified 2021–2026 references alongside classic DS2 benchmarks [1], [5]–[8]: Menon <i>et al.</i> (ICLR 2021) [9], Jing <i>et al.</i> (2021) [10], Dekimpe &amp; Bol (<i>IEEE TBCAS</i> 2022, Cortex-M4 SoC SVM) [11], Farag (<i>Sensors</i> 2023, 15 KB matched-filter CNN) [12], Khan <i>et al.</i> (<i>PLoS ONE</i> 2023) [13], Ansari <i>et al.</i> (<i>Front. Physiol.</i> 2023) [14], and <b>Park <i>et al.</i> (<i>Med. Eng. Phys.</i>, Oct. 2026) [15]</b> (controlled ESP32 DS-CNN benchmark under corrected subject-disjoint MIT-BIH split).<br/>"
        "• <b>Record 201/202 shared-subject transparency:</b> Following [15], we explicitly disclose that while keeping de Chazal's DS1/DS2 split for direct comparability, record 201 (DS1) and record 202 (DS2) originate from the same subject (Sec. III-A &amp; Limitation 3).<br/>"
        "• <b>Citation audit:</b> Every entry [1]–[18] was independently verified; previously misattributed references were removed, and Table I flags protocol caveats (3C vs. 4C, post-RR usage, lead subsets).",
        "Sec. II; Table I; Sec. III-A; Sec. V (Lim. 3); References [1]–[18]"
    ),
    (
        "Bullet 1",
        "Clarifying Confusion Matrices &amp; Consistent Sample Counts",
        "Ensure all confusion matrices, cohort splits, excluded records, and per-class counts reconcile cleanly.",
        "Exact beat accounting is now reconciled throughout: 38 MLII+V1 records = 88,974 beats (DS1 = 20 records, 47,085 beats: unstratified 36,557/10,528 vs. stratified 37,634/9,451; DS2 = 18 records, 41,889 beats = 36,872 N + 1,801 S + 3,216 V over 9.0278 h). All 6 excluded non-V1 records are enumerated with exact N/S/V counts (DS1: 114, 124 = 3,488 beats; DS2: 100, 103, 117, 123 = 7,405 beats). Both confusion matrices in Fig. 3(b–c) display row percentages and raw counts summing identically to <b>41,889</b>.",
        "Sec. III-A; Fig. 3(b–c); Tables III–VI"
    ),
    (
        "Bullet 2",
        "Class-Imbalance Mitigation &amp; Validation-Based Threshold Tuning",
        "Provide experimental evidence on imbalance handling techniques and investigate threshold tuning strictly on validation data.",
        "Evaluated and reported: (i) 12-run float32 imbalance ablation on unstratified DS1 (unweighted vs. inverse/sqrt class weighting vs. balanced sampler, Sec. IV-A); (ii) shared 3× physics-constrained minority augmentation + logit-adjusted cross-entropy (τ = 0.6) [9] in E2, ablated individually in Fig. 2(b); (iii) <b>strictly DS1-internal 5-fold record-wise CV</b> comparing default argmax against validation-tuned probability multipliers—all 5/5 models selected default argmax because single-split threshold multipliers overfit record-level S prevalence (Sec. IV-D).",
        "Sec. III-C, IV-A &amp; IV-D; Fig. 2(b)"
    ),
    (
        "Bullet 3",
        "Binary Balanced Accuracy, PR-AUC &amp; Per-Record Generalization",
        "Include balanced accuracy and PR-AUC for binary screening alongside per-record generalization analysis on DS2.",
        "• <b>Binary Balanced Accuracy &amp; PR-AUC:</b> Included in both Table III (legacy: BalAcc 69.2%–76.6%, PR-AUC 0.582–0.599) and Table V (causal E2: BalAcc <b>81.50%–89.61%</b>, PR-AUC <b>0.755–0.886</b>; MLP leads at 89.61% BalAcc, 0.980 ROC-AUC, 0.886 PR-AUC).<br/>"
        "• <b>Per-record generalization &amp; cluster bootstrap:</b> Sec. IV-D and Fig. 4 quantify record-232 dominance (1,382/1,801 = 76.7% of S beats), contrast S recall on record 232 versus the remaining 17 records (419 S beats), and provide 18-record cluster-bootstrap 95% CIs (2,000 resamples): 5/6 causal models beat legacy 2D-CNN (p ≤ 0.029), whereas late-fusion MLP-PT is non-significant (p = 0.866). Fresh 3-seed early-concat PyTorch MLPs resolve the late- vs. early-fusion contradiction (Tables V–VI).",
        "Sec. IV-B &amp; IV-D; Tables III, V, VI; Fig. 4"
    ),
    (
        "Bullet 4",
        "Exact Parameter Counts, Unified Model Size, Training Time &amp; Trade-Off Analysis",
        "Report exact parameter counts (including SVM support vectors and RF nodes), unified model-size definition, training times, and formal performance vs. latency/size trade-off analysis.",
        "• <b>Exact complexity &amp; training time:</b> Table II lists exact SVM support vectors (<b>4,093 SVs</b>), RF tree nodes (<b>177,870 nodes</b> across 200 trees), and exact neural parameter counts (61,347–965,091). Mean training times (seconds) are reported directly in Tables III, V, and VI (e.g., MLP 14.0 s vs. RBF-SVM 52.9 s vs. 2D-CNN 414.5 s vs. ResNet18-1D 823.0 s).<br/>"
        "• <b>Unified model sizes &amp; formal trade-off:</b> Table VII separates raw FP32 tensor bytes, serialized disk size, and analytical INT8 weight bytes. Fig. 5(b) plots the Pareto efficiency frontier and Table VIII presents the formal model-selection matrix across operating targets.",
        "Tables II, III, V, VI, VII, VIII; Fig. 5(b)"
    ),
]


def build_pdf(out: Path):
    doc = BaseDocTemplate(str(out), pagesize=A4, leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
                          title="NCCI 2026 — Point-by-Point Response to Reviewers", author="", creator="")
    doc.addPageTemplates([PageTemplate(id="m", frames=[Frame(ML, MB, CW, PH - MT - MB, 0, 0, 0, 0)])])

    s_title = ParagraphStyle("t", fontName="STIX-Bold", fontSize=14.0, leading=16.8, textColor=NAVY, spaceAfter=2)
    s_sub = ParagraphStyle("s", fontName="STIX-Italic", fontSize=8.8, leading=11.0, textColor=GRAY, spaceAfter=8)
    s_h = ParagraphStyle("h", fontName="STIX-Bold", fontSize=10.0, leading=12.5, textColor=NAVY, spaceBefore=8, spaceAfter=3, keepWithNext=True)
    s_p = ParagraphStyle("p", fontName="STIX", fontSize=8.55, leading=11.1, alignment=TA_JUSTIFY, textColor=BLACK, spaceAfter=4)
    s_th = ParagraphStyle("th", fontName="STIX-Bold", fontSize=7.1, leading=8.6, alignment=TA_LEFT, textColor=colors.white)
    s_td = ParagraphStyle("td", fontName="STIX", fontSize=6.95, leading=8.5, alignment=TA_LEFT, textColor=BLACK)
    s_q = ParagraphStyle("q", fontName="STIX-Italic", fontSize=7.75, leading=9.6, alignment=TA_JUSTIFY, textColor=NAVY)
    s_a = ParagraphStyle("a", fontName="STIX", fontSize=7.65, leading=9.5, alignment=TA_JUSTIFY, textColor=BLACK)
    s_loc = ParagraphStyle("loc", fontName="STIX-Bold", fontSize=7.2, leading=9.0, textColor=TEAL)

    story = [
        sp("NCCI 2026 — Point-by-Point Response to Reviewers", s_title),
        sp("<b>Manuscript:</b> <i>Balancing Clinical Performance and Computational Efficiency in Isolated Two-Lead ECG Heartbeat Classification</i> &nbsp;|&nbsp; <b>ID:</b> 02J41Q8G &nbsp;|&nbsp; <b>Decision:</b> Marginally Accept &nbsp;|&nbsp; <b>Submission Date:</b> December 2026", s_sub),
        sp("Dear Dr. Gajendra Sharma and Members of the NCCI 2026 Program Committee,", s_p),
        sp("We sincerely thank you and the anonymous reviewers for the constructive, thorough evaluation of our submission and for the opportunity to submit a revised manuscript ahead of the December 10, 2026 deadline. Following your guidance, we have carefully <b>revised</b> our original 7-page manuscript—preserving its core two-lead comparative structure and A4 IEEE double-blind format (exact length: <b>7 pages</b>)—rather than discarding or rewriting its scope. Every reviewer comment (Comments 1–5) and editorial checklist item (Bullets 1–4) has been addressed with new empirical runs, complete per-class and binary metrics, exact paired single-thread CPU latency measurements, verified 2021–2026 references, and strictly moderated claims. All code identifiers and identifying author metadata have been scrubbed for double-blind compliance.", s_p),
        sp("Summary Checklist of Revisions", s_h),
    ]

    # Executive cross-reference table
    sum_rows = [[sp("Item", s_th), sp("Core Reviewer Issue", s_th), sp("Key Quantitative Change", s_th), sp("Revised Location", s_th)]]
    short_deltas = [
        "Added N/S/V P/R/F1; measured QRS corr. (0.995 vs. 0.993, AUC 0.562)",
        "Paired 16-d timing (50/300 reps, t<sub>pre</sub>+t<sub>mod</sub>=t<sub>e2e</sub>); MCU marked unmeasured",
        "3-seed float32 legacy + enhanced; full Table II hyperparameters",
        "Oracle R-peaks stated; Pan-Tompkins 96.8%; all-beat RR diff 0.93%",
        "Added 2021–2026 refs incl. Park <i>et al.</i> (2026); flagged rec. 201/202",
        "Reconciled 88,974 / 41,889 beats &amp; 6 excluded non-V1 records",
        "12-run ablation, 3× aug + LA loss, DS1 5-fold CV (argmax 5/5)",
        "Added BalAcc &amp; PR-AUC (up to 0.886); 18-rec bootstrap + rec. 232 split",
        "Exact SVs (4,093) / RF nodes (177,870) / train time / Pareto matrix",
    ]
    for (cid, topic, _, _, loc), sd in zip(ITEMS, short_deltas):
        sum_rows.append([sp(f"<b>{cid}</b>", s_td), sp(topic, s_td), sp(sd, s_td), sp(loc, s_td)])
    stbl = Table(sum_rows, colWidths=[21*mm, 48*mm, 62*mm, CW - 131*mm], repeatRows=1)
    sts = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.0), ("RIGHTPADDING", (0, 0), (-1, -1), 3.0),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, NAVY),
        ("GRID", (0, 0), (-1, -1), 0.25, RULE),
    ]
    for ri in range(2, len(sum_rows), 2):
        sts.append(("BACKGROUND", (0, ri), (-1, ri), ROW_ALT))
    stbl.setStyle(TableStyle(sts))
    story.append(stbl)
    story.append(Spacer(1, 3*mm))
    story.append(sp("Detailed Point-by-Point Responses", s_h))

    for cid, topic, qtxt, atxt, loc in ITEMS:
        card = Table(
            [
                [sp(f"<b>{cid} — {topic}</b>", ParagraphStyle("ch", fontName="STIX-Bold", fontSize=8.4, leading=10.2, textColor=colors.white))],
                [sp(f"<b>Reviewer Request:</b> {qtxt}", s_q)],
                [sp(f"<b>Response &amp; Changes Made:</b><br/>{atxt}", s_a)],
                [sp(f"Where Revised: {loc}", s_loc)],
            ],
            colWidths=[CW],
        )
        card.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), NAVY if cid.startswith("Comment") else TEAL),
            ("BACKGROUND", (0, 1), (0, 1), BG_Q),
            ("BACKGROUND", (0, 2), (0, 2), BG_A),
            ("BACKGROUND", (0, 3), (0, 3), colors.HexColor("#EEF4F6")),
            ("BOX", (0, 0), (-1, -1), 0.55, RULE),
            ("LINEBELOW", (0, 1), (0, 1), 0.35, RULE),
            ("LINEABOVE", (0, 3), (0, 3), 0.35, RULE),
            ("TOPPADDING", (0, 0), (0, 0), 2.2), ("BOTTOMPADDING", (0, 0), (0, 0), 2.2),
            ("TOPPADDING", (0, 1), (0, 2), 2.5), ("BOTTOMPADDING", (0, 1), (0, 2), 2.5),
            ("TOPPADDING", (0, 3), (0, 3), 1.8), ("BOTTOMPADDING", (0, 3), (0, 3), 1.8),
            ("LEFTPADDING", (0, 0), (-1, -1), 4.6), ("RIGHTPADDING", (0, 0), (-1, -1), 4.6),
        ]))
        story.append(KeepTogether([card, Spacer(1, 2.0*mm)]))

    story.append(Spacer(1, 2*mm))
    story.append(sp("Note on Upcoming Physical Microcontroller (ESP32) Benchmarking", s_h))
    story.append(sp("In keeping with our commitment to strictly distinguish measured results from analytical budgets, physical ESP32 timing is <i>not</i> claimed inside the revised paper. However, to support immediate post-review validation and reproducibility, we have prepared and verified standalone, zero-dependency ANSI C per-channel INT8 weight headers (91.4 KB flash, &lt; 2 KB INT8 activation RAM, simulated DS2 Δ macro-F1 = +0.02 pp across 3 seeds) along with 10 authentic DS2 reference test beats and an Arduino/PlatformIO timing sketch (50 warm-up + 300 timed repeats). If desired for a future camera-ready version, measured ESP32 timings can be added transparently once recorded on hardware.", s_p))
    story.append(Spacer(1, 3*mm))
    story.append(sp("We hope these revisions thoroughly address every concern raised by the reviewers and look forward to your favorable consideration for NCCI 2026.<br/><br/>Respectfully submitted,<br/><i>The Authors (Anonymous Double-Blind Submission 02J41Q8G)</i>", s_p))

    doc.build(story, canvasmaker=LetterCanvas)


def build_md(out: Path):
    def _clean(s: str) -> str:
        s = s.replace("<br/>", "\n").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")
        s = re.sub(r"<b>(.*?)</b>", r"**\1**", s)
        s = re.sub(r"<i>(.*?)</i>", r"*\1*", s)
        s = re.sub(r"<sub>(.*?)</sub>", r"_\1", s)
        return re.sub(r"<[^>]+>", "", s)

    lines = [
        "# NCCI 2026 — Point-by-Point Response to Reviewers",
        "",
        "- **Manuscript:** *Balancing Clinical Performance and Computational Efficiency in Isolated Two-Lead ECG Heartbeat Classification*",
        "- **Submission ID:** `02J41Q8G`",
        "- **Decision:** Marginally Accept (Revision Deadline: December 10, 2026)",
        "- **Length & Format:** 7 pages, A4 IEEE two-column, double-blind (matching original submission)",
        "- **Addressed to:** Dr. Gajendra Sharma (`gajendra.sharma@ku.edu.np`) & NCCI 2026 Program Committee",
        "",
        "Dear Dr. Gajendra Sharma and Reviewers,",
        "",
        "Thank you for the thorough, constructive review of our submission. We have carefully **revised** (rather than rewritten) our original 7-page manuscript to address every Reviewer Comment (1–5) and editorial bullet point (1–4) with new multi-seed float32 baselines, complete per-class metrics, quantitative morphological-overlap evidence, exact paired single-thread CPU latency measurements, verified 2021–2026 references, and strictly moderated clinical and hardware claims.",
        "",
        "---",
        "",
    ]
    for cid, topic, qtxt, atxt, loc in ITEMS:
        lines += [
            f"## {cid}: {_clean(topic)}",
            "",
            f"> **Reviewer request:** {_clean(qtxt)}",
            "",
            _clean(atxt),
            "",
            f"**Revised location:** `{_clean(loc)}`",
            "",
        ]
    lines += [
        "---",
        "",
        "### Companion Files Included",
        "- `revision/conference_paper_revised.pdf` — Revised 7-page double-blind A4 IEEE PDF (metadata stripped)",
        "- `revision/conference_paper_revised.docx` — Editable Word manuscript with live tables and embedded figures",
        "- `revision/conference_paper_revised.tex` — Compile-ready `IEEEtran` LaTeX source",
        "- `revision/conference_paper_supplement.pdf` — Supporting diagnostic material (R-peak jitter curves, capped InceptionTime/BiLSTM reference, fusion sensitivity)",
        "- `revision/ncci2026_response_to_reviewers.pdf` / `.md` — This point-by-point response letter",
        "- `revision/esp32_export/` — Standalone ANSI C INT8 MLP weight headers (`91.4 KB`) and Arduino/PlatformIO timing sketch (clearly noted as unmeasured on physical hardware)",
        "",
        "Respectfully submitted,",
        "*The Authors (Double-Blind Submission 02J41Q8G)*",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    p_pdf = REV / "ncci2026_response_to_reviewers.pdf"
    p_md = REV / "ncci2026_response_to_reviewers.md"
    build_pdf(p_pdf)
    build_md(p_md)
    print(f"Built response PDF: {p_pdf} ({p_pdf.stat().st_size/1024:.1f} KB)")
    print(f"Built response MD:  {p_md} ({p_md.stat().st_size/1024:.1f} KB)")
