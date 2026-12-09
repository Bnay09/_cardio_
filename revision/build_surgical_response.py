#!/usr/bin/env python3
"""Build concise, point-by-point Response to Reviewers matching the SURGICAL revision
of 02J41Q8G (1).pdf (exact original title preserved; only reviewer-requested edits added).
Outputs:
  - revision/ncci2026_response_to_reviewers.pdf  (classic monochrome, anonymous)
  - revision/ncci2026_response_to_reviewers.md
"""
from __future__ import annotations

from pathlib import Path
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
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "revision"

_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("STIX", str(_TTF_DIR / "STIXGeneral.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Bold", str(_TTF_DIR / "STIXGeneralBol.ttf")))
pdfmetrics.registerFont(TTFont("STIX-Italic", str(_TTF_DIR / "STIXGeneralItalic.ttf")))
pdfmetrics.registerFont(TTFont("STIX-BoldItalic", str(_TTF_DIR / "STIXGeneralBolIta.ttf")))
registerFontFamily("STIX", normal="STIX", bold="STIX-Bold", italic="STIX-Italic", boldItalic="STIX-BoldItalic")

TITLE = "Balancing Clinical Performance and Computational Efficiency in Electrocardiogram Arrhythmia Classification"
BLACK = colors.black


class AnonCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setAuthor(""); self.setCreator(""); self.setProducer("")
        self.setTitle("Response to Reviewers — " + TITLE)


ITEMS = [
    (
        "Comment 1 — S-Class Collapse, Per-Class Metrics & Clinical Claims",
        "Report per-class precision, recall, and F1-score more prominently in the main results; provide a clearer technical explanation of why class weighting failed to resolve S-class collapse; moderate clinical suitability claims.",
        "<b>Done (without rewriting the paper).</b> "
        "(a) Complete per-class <i>Precision, Recall (Sensitivity), and F1-score</i> are now reported prominently inside the main results tables: "
        "<b>Table IV</b> (binary: N and S+V P/R/F1) and <b>Table V</b> (three-class: N, S, and V P/R/F1 plus exact routing of all 1,801 true S beats), "
        "accompanied by the readable per-class heatmap in <b>Fig. 6(b)</b> and S-beat error breakdown in <b>Fig. 7(b)</b>. "
        "(b) Section IV-B now gives a quantitative three-part technical explanation of why inverse-frequency / sqrt weighting failed: "
        "<i>(1) training scarcity</i> (586/900 = 65.11% of DS1 S beats lie in the four validation records, leaving only <b>314 training S beats</b>, 0.86%, N:S = 107.2:1 vs. 1,801 in DS2); "
        "<i>(2) physiological QRS overlap without RR intervals</i> (direct DS2 measurement: same-record MLII QRS Pearson correlation median 0.995 for N vs. 0.993 for S, ROC-AUC = <b>0.562</b> near chance, compared with V median 0.620 / AUC = <b>0.988</b>; whereas pre-RR ratio AUC = 0.690 and pause ratio = 0.742); and "
        "<i>(3) gradient amplification without separability</i> (38.8× / 6.2× loss weights produce 894–4,762 false S alarms across the six models predicting S, 12.0–127.7 FP/TP, with 64.5%–97.9% of true S beats absorbed into N). "
        "(c) All clinical claims in the Abstract, Section IV-D, and Conclusion have been explicitly moderated to state that none of the evaluated isolated-beat models is suitable for standalone clinical deployment.",
        "Abstract; Sec. IV-A–B, IV-D; Tables IV–V; Figs. 6–7; Sec. V."
    ),
    (
        "Comment 2 — Fair End-to-End Latency, Timing Protocol, Environment & Edge Claims",
        "Measure and report preprocessing overhead (especially STFT) and total end-to-end latency per beat; specify batch size, warm-up passes, repetitions, and complete hardware/software specs; temper edge-device readiness claims.",
        "<b>Done.</b> "
        "(a) <b>Table VIII</b> (upgraded original Table VI) and <b>Fig. 9</b> now report controlled single-thread desktop CPU <i>preprocessing, model forward, and end-to-end (median &amp; P95) latency per beat</i> for <b>all seven models</b> at both streaming (<i>B</i> = 1) and batched (<i>B</i> = 128), plus the isolated 5-stage STFT preprocessing profile. "
        "At <i>B</i> = 1 (3-class), 2D-CNN STFT preprocessing adds 0.168 ms median (<b>21.4%</b> of 0.783 ms E2E; binary: 0.165 ms / 22.5% of 0.734 ms), MLP imputation/scaling adds 0.346 ms (<b>59.0%</b> of 0.586 ms E2E; pure NumPy FP32: 0.015 ms), RBF-SVM takes 1.795 ms (16.7% pre), and RF drops from 7.916 ms (<i>B</i> = 1) to 0.082 ms (<i>B</i> = 128). "
        "(b) Section III-D lists the exact protocol (1 thread; <i>B</i> = 1 and <i>B</i> = 128; exact warm-up &amp; repetition counts for neural, STFT, and classical models) and full hardware/software stack (Linux 6.1.158+ x86_64, Intel Xeon @ 2.60 GHz, 2 logical CPUs, 3.85 GB RAM, CPU-only, Python 3.11.2, PyTorch 2.15.0, scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1, joblib 1.6.0). "
        "(c) Edge-deployment readiness claims were removed/tempered throughout: desktop Xeon profiling characterizes analytical efficiency only, and on-device MCU/wearable benchmarking (RAM heap, quantization, power) is explicitly noted as unmeasured future work.",
        "Abstract; Sec. III-D, IV-C; Table VIII; Fig. 9; Sec. V."
    ),
    (
        "Comment 3 — Multi-Seed Repeatability & Complete Implementation Details",
        "Repeat experiments across multiple random seeds and report mean ± SD; provide full implementation details (signal filtering, segmentation, layer dimensions, training hyperparameters).",
        "<b>Done.</b> "
        "(a) <b>Table VI</b> reports a 3-seed repeatability check (fixed seeds {42, 123, 2026}, float32, mean ± SD) across both binary and three-class tasks for the four tractable architectures (RBF-SVM, RF, MLP, 2D-CNN [STFT]), transparently noting why InceptionTime (~247 s/ep), ResNet18-1D, and BiLSTM (~1,003 s/ep) exceeded our 2-vCPU compute budget and explaining the small float16-cache vs. float32 difference for 2D-CNN. Low S recall (0.00%–4.89%) persists across every seed. "
        "(b) Full implementation details were added: explicit statement that <i>no external bandpass/notch filter</i> was applied to raw calibrated PhysioNet voltages (mV); exact segmentation window [<i>n</i><sub>i</sub> − 108, <i>n</i><sub>i</sub> + 216); 6 excluded non-V1 records (DS1: 114, 124; DS2: 100, 103, 117, 123) + same-subject 201/202 caveat; complete layer dimensions in Section III-B and <b>Table III</b> (correcting InceptionTime from “three” to its actual <b>two residual blocks × three modules = six modules</b>); and exact AdamW hyperparameters, dropout rates, scheduler, noise σ = 0.01, and numerical class-weight vectors.",
        "Sec. III-A–C, IV-B; Tables I, III, VI."
    ),
    (
        "Comment 4 — Isolated Heartbeat Scope & 600 ms Buffering Delay",
        "Clearly state the study performs isolated heartbeat classification relying on ground-truth R-peak annotations (not standalone end-to-end arrhythmia detection); discuss the post-R window length and buffering delay for real-time monitoring.",
        "<b>Done.</b> "
        "Abstract, Introduction, Section III-A (“Isolated Classification Scope and Buffering Delay”), Table I, Fig. 1, Fig. 3, Section IV-D, and Conclusion now explicitly state that classification operates on <i>isolated heartbeats segmented around ground-truth PhysioNet .atr R-peak annotations</i> (not a standalone system with automated QRS detection). "
        "Section III-A explicitly notes the 216-sample post-R window at 360 Hz introduces a mandatory <b>600 ms algorithmic buffering delay</b> (<i>t</i><sub>stream</sub> = 600 ms + <i>t</i><sub>pre</sub> + <i>t</i><sub>mod</sub>), dominating total real-time reporting latency relative to sub-10 ms compute time.",
        "Abstract; Sec. I, III-A, IV-D, V; Table I; Figs. 1, 3."
    ),
    (
        "Comment 5 — Related Work Contribution & Table/Confusion-Matrix Audit",
        "Clarify what this controlled comparison contributes beyond existing inter-patient MIT-BIH studies; audit all tables and confusion matrices carefully for consistency of class counts, sensitivities, and accuracies.",
        "<b>Done.</b> "
        "(a) Section II-B was expanded with a focused paragraph clearly defining the three specific contributions beyond prior inter-patient studies (unified 7-model ML + 4-DL-paradigm comparison on identical raw 2-lead segments without RR features; quantitative S-class failure diagnostics; and paired preprocessing + model E2E latency with post-R buffering analysis). "
        "(b) All 14 confusion matrices (7 binary summing to [36,872 N, 5,017 S+V] = 41,889; 7 three-class summing to [36,872 N, 1,801 S, 3,216 V] = 41,889) were programmatically audited against Tables IV and V: every metric matches to two decimal places (&lt; 10<sup>−6</sup>% discrepancy). "
        "One prose discrepancy from the original submission was corrected: three-class S-beat sensitivity spans <b>0.00%–7.55%</b> (previously written “0.39%–7.55%”, omitting RF’s 0.00%).",
        "Sec. II-B, IV (intro), IV-B; Tables II, IV, V; Figs. 4, 7."
    ),
    (
        "Additional Suggestion 1 — Imbalance Experiments & Threshold Tuning",
        "Evaluate focal loss, oversampling, data augmentation, or threshold tuning and report their effect on S-class performance.",
        "<b>Done.</b> "
        "<b>Table VII</b> and <b>Fig. 8(b)</b> present a controlled 10-strategy ablation on 2D-CNN (STFT) using the exact same DS1/DS2 split (seed 42, float32): unweighted CE, sqrt/inverse CE, focal loss (γ = 1, 2) [14], class-balanced focal loss [15], logit-adjusted CE [16], balanced mini-batch oversampling, ECG waveform augmentation, and focal+augmentation—evaluated under <i>both</i> default argmax and validation-tuned probability thresholds. "
        "Pure loss reweighting yields 0.11%–8.57% S F1 (argmax); balanced oversampling + threshold tuning achieves the highest macro-F1 (<b>62.80%</b>, S F1 18.94%, S recall 14.05%), and unweighted CE + tuning peaks at 19.48% S F1 (S recall 17.38%).",
        "Sec. III-C, IV-B; Table VII; Fig. 8(b); Refs. [14]–[16]."
    ),
    (
        "Additional Suggestion 2 — Balanced Accuracy, PR-AUC & Per-Record Generalization",
        "Add balanced accuracy, PR-AUC for binary classification, and per-record DS2 performance.",
        "<b>Done.</b> "
        "<b>Balanced accuracy</b> is now reported for all 7 models in both <b>Table IV</b> (binary; MLP leads at 80.39%, InceptionTime 79.42%, 2D-CNN 73.69%) and <b>Table V</b> (3-class; ResNet18-1D leads at 59.89%). "
        "<b>Binary ROC-AUC and PR-AUC</b> are added in <b>Table IV</b> (RBF-SVM 0.865/0.582, RF 0.848/0.575, MLP 0.798/0.553, 2D-CNN 0.892/0.677; honestly marked “—” where original checkpoints lacked saved continuous scores) and in 3-seed <b>Table VI</b>. "
        "<b>Per-record DS2 performance</b> across all 18 test records is reported in Section IV-B and <b>Fig. 8(a)</b> (median Acc 95.7%, range 22.5%–99.9%; ≥1 S beat detected on only 2/13 S-bearing records; record 232 holds 1,382/1,801 = <b>76.74%</b> of DS2 S beats, where 2D-CNN accuracy falls to 22.5% and MLP to 0.3%).",
        "Sec. III-C, IV-A–B; Tables IV–VI; Fig. 8(a)."
    ),
    (
        "Additional Suggestion 3 — Parameter Counts, Defined Model Sizes & Training Time",
        "Include complete parameter counts and clearly defined model-size measurements for all 7 models, plus training time.",
        "<b>Done.</b> "
        "<b>Table III</b> lists exact parameter counts (neural: 60,674–964,483), support vectors (RBF-SVM: 1,494 / 4,238), and tree nodes (RF: 95,964 / 97,174). "
        "<b>Table VIII</b> separates <i>raw FP32 parameter/weight memory (MB)</i> from <i>serialized disk artifact size (MB, .pt/.joblib)</i> alongside MACs/ops per beat and training wall-clock times (exact fit times for RBF-SVM, RF, MLP, and 3-seed 2D-CNN; measured CPU per-epoch rates / N/L noted transparently where original run wall-clock totals were unlogged).",
        "Sec. III-B, III-D, IV-C; Tables III, VI, VII, VIII."
    ),
    (
        "Additional Suggestion 4 — Formal Trade-Off, Readability, Grammar & Reference Fixes",
        "Discuss performance vs. model size and latency trade-off more formally (not accuracy alone); improve readability and fix minor terminology, grammar, and reference formatting issues.",
        "<b>Done.</b> "
        "(a) Section IV-D and <b>Fig. 10</b> provide a formal Pareto frontier analysis across all 7 models for macro-F1 vs. size, binary balanced accuracy vs. size, and 3-class macro-F1 vs. <i>B</i> = 1 end-to-end latency (contrasting hollow model-only vs. solid end-to-end markers). "
        "(b) All figures were replaced with high-DPI (300 DPI) legible versions matching monochrome IEEE A4 formatting. "
        "(c) All detected minor errors were fixed: missing period (Sec. II-A), wrong DS1/DS2 citation [3]→[2], missing ANSI/AAMI EC57 reference [13], Fig. 1 typos (“Arrythmia”→“Arrhythmia”, “VI”→“V1”, “N vs, S vs. V”), “RF,MLP”→“RF, and MLP”, “Hanning”→“Hann”, “Fourier Fast Transform”→“Fast Fourier Transform”, draft bracket “[from a single run]”, unclosed parenthesis in Sec. III-D, “A. . Binary”, “failed to S beats”, duplicate “[N] [N]” brackets across all references, and stray space in [11] DOI.",
        "Entire manuscript; Sec. IV-D; Figs. 1–10; References [1]–[16]."
    ),
]


def build_pdf(out_p: Path):
    doc = SimpleDocTemplate(
        str(out_p), pagesize=A4,
        leftMargin=16 * mm, rightMargin=16 * mm, topMargin=15 * mm, bottomMargin=15 * mm,
        title="Response to Reviewers — " + TITLE, author="",
    )
    st_t = ParagraphStyle("t", fontName="STIX-Bold", fontSize=12.5, leading=15, alignment=TA_CENTER, textColor=BLACK, spaceAfter=2)
    st_s = ParagraphStyle("s", fontName="STIX-Italic", fontSize=9.2, leading=11.5, alignment=TA_CENTER, textColor=BLACK, spaceAfter=6)
    st_p = ParagraphStyle("p", fontName="STIX", fontSize=8.6, leading=10.4, alignment=TA_JUSTIFY, textColor=BLACK, spaceAfter=5)
    st_h = ParagraphStyle("h", fontName="STIX-Bold", fontSize=8.4, leading=10.0, alignment=TA_LEFT, textColor=BLACK, spaceBefore=5, spaceAfter=1.2)
    st_c = ParagraphStyle("c", fontName="STIX-Italic", fontSize=8.0, leading=9.6, alignment=TA_JUSTIFY, textColor=BLACK, leftIndent=3 * mm, spaceAfter=1.5)
    st_r = ParagraphStyle("r", fontName="STIX", fontSize=8.1, leading=9.8, alignment=TA_JUSTIFY, textColor=BLACK, leftIndent=3 * mm, spaceAfter=1.0)
    st_l = ParagraphStyle("l", fontName="STIX-Bold", fontSize=7.4, leading=9.0, alignment=TA_LEFT, textColor=BLACK, leftIndent=3 * mm, spaceAfter=2.8)
    st_th = ParagraphStyle("th", fontName="STIX-Bold", fontSize=7.3, leading=8.7, alignment=TA_CENTER, textColor=BLACK)
    st_td = ParagraphStyle("td", fontName="STIX", fontSize=7.1, leading=8.4, alignment=TA_LEFT, textColor=BLACK)

    story = [
        Paragraph("POINT-BY-POINT RESPONSE TO REVIEWERS", st_t),
        Paragraph(f"Manuscript Title (unchanged): “{TITLE}”", st_s),
        Paragraph(
            "We thank the reviewers for their thorough and constructive feedback. We have performed a <b>targeted, faithful revision</b> "
            "of our submitted manuscript—preserving the exact title, overall structure, voice, seven-model benchmark, and original references "
            "[1]–[12]—while directly incorporating every requested analysis, metric, protocol detail, clarification, and textual/formatting fix "
            "(9 pages, strict double-blind IEEE Conference Proceedings A4 monochrome format). Every added statistic is computed directly from "
            "verified experimental logs with no fabricated or interpolated entries.",
            st_p,
        ),
    ]

    # Compact summary checklist table
    cw = A4[0] - 32 * mm
    trows = [[Paragraph("Item", st_th), Paragraph("Core Action Taken", st_th), Paragraph("Location", st_th)]]
    short_act = [
        "Added full per-class P/R/F1; 3-part S-collapse explanation; moderated clinical claims.",
        "Added 7-model E2E CPU latency + STFT breakdown, protocol, HW/SW stack; tempered edge claims.",
        "Added 3-seed {42,123,2026} mean ± SD table; full filtering, layer dims (InceptionTime=6 mods), hyperparams.",
        "Stated isolated ground-truth R-peak scope explicitly; analyzed 600 ms post-R buffering delay.",
        "Clarified controlled contribution in II-B; audited all 14 CMs (<10<sup>−6</sup>%); fixed 0.39%→0.00% S range.",
        "Added 10-strategy 2D-CNN imbalance ablation + validation threshold tuning on exact DS1/DS2.",
        "Added Balanced Acc (all 7), binary ROC/PR-AUC (Table IV/VI), and 18-record DS2 breakdown.",
        "Added params/SVs/nodes, MACs, FP32 vs. disk MB sizes, and training times across all 7 models.",
        "Added formal 7-model Pareto analysis (IV-D, Fig. 10), 300-DPI figures, and all typo/ref fixes.",
    ]
    for (title, _, _, loc), sa in zip(ITEMS, short_act):
        tag = title.split("—")[0].strip()
        trows.append([Paragraph(tag, st_td), Paragraph(sa, st_td), Paragraph(loc, st_td)])
    tbl = Table(trows, colWidths=[31 * mm, cw - 68 * mm, 37 * mm], repeatRows=1)
    tbl.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, BLACK),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, colors.HexColor("#777777")),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 5))

    for heading, prompt, resp, loc in ITEMS:
        story.append(KeepTogether([
            Paragraph(heading, st_h),
            Paragraph(f"Reviewer summary: {prompt}", st_c),
            Paragraph(resp, st_r),
            Paragraph(f"Revised manuscript location: {loc}", st_l),
        ]))

    doc.build(story, canvasmaker=AnonCanvas)


def build_md(out_m: Path):
    lines = [
        "# Point-by-Point Response to Reviewers",
        f"**Manuscript Title (unchanged):** *{TITLE}*",
        "",
        "We thank the reviewers for their constructive feedback. We conducted a **targeted, surgical revision** keeping the exact original title, paper structure, voice, seven-model benchmark, and references `[1]`–`[12]`, while adding every requested metric, analysis, protocol detail, clarification, and audit fix.",
        "",
    ]
    import re
    def strip_html(s):
        return re.sub(r"</?(b|i|sub|sup)>", "", s).replace("&amp;", "&").replace("&lt;", "<")
    for heading, prompt, resp, loc in ITEMS:
        lines += [
            f"## {heading}",
            f"> **Reviewer:** {prompt}",
            "",
            f"**Response:** {strip_html(resp)}",
            "",
            f"*Location in revised manuscript:* {loc}",
            "",
        ]
    out_m.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    p = REV / "ncci2026_response_to_reviewers.pdf"
    m = REV / "ncci2026_response_to_reviewers.md"
    build_pdf(p)
    build_md(m)
    import pymupdf
    d = pymupdf.open(str(p))
    print(f"Built Response PDF: {p} ({p.stat().st_size/1024:.1f} KB, {len(d)} pages, author={d.metadata.get('author')!r})")
    print(f"Built Response MD:  {m} ({m.stat().st_size/1024:.1f} KB)")
