#!/usr/bin/env python3
"""Build the distinct six-page A4 condensation of the first submitted paper.

Source baseline: 02J41Q8G (1).pdf through the already-audited 10-page surgical
revision. This script never writes the 10-page deliverables. All physical
ESP32-S3 cells remain [PENDING: COM6 capture].
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / "final_submission"
sys.path.insert(0, str(FINAL))

import build_esp32_ieee_revision as base
from content_6 import C
from PIL import Image as PILImage
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, Spacer, Table, TableStyle

PW, PH = A4
ML, MR, MT, MB = base.ML, base.MR, base.MT, base.MB
CW, COL_W = base.CW, base.COL_W
FIG = base.FIG
BLACK = base.BLACK
PAPER_TITLE = base.PAPER_TITLE
REFS = base.REFS
OUT_PDF = HERE / "conference_paper_6page.pdf"
OUT_DOCX = HERE / "conference_paper_6page.docx"
OUT_TEX = HERE / "conference_paper_6page.tex"


def make_styles():
    st = base.make_styles()
    st["body"] = ParagraphStyle(
        "body6", parent=st["body"], fontSize=9.15, leading=10.1,
        firstLineIndent=3.2 * mm, spaceAfter=0.55)
    st["body_noindent"] = ParagraphStyle(
        "body6n", parent=st["body_noindent"], fontSize=9.15, leading=10.1,
        spaceAfter=0.55)
    st["abs"] = ParagraphStyle(
        "abs6", parent=st["abs"], fontSize=8.25, leading=9.25,
        firstLineIndent=3.2 * mm, spaceAfter=2.2)
    st["kw"] = ParagraphStyle(
        "kw6", parent=st["kw"], fontSize=8.2, leading=9.2,
        firstLineIndent=3.2 * mm, spaceAfter=2.8)
    st["h1"] = ParagraphStyle(
        "h16", parent=st["h1"], fontSize=9.25, leading=10.2,
        spaceBefore=4.6, spaceAfter=1.5)
    st["h2"] = ParagraphStyle(
        "h26", parent=st["h2"], fontSize=9.0, leading=10.0,
        spaceBefore=3.1, spaceAfter=1.0)
    st["eq"] = ParagraphStyle(
        "eq6", parent=st["eq"], fontSize=8.85, leading=9.9)
    st["eq_num"] = ParagraphStyle(
        "eqn6", parent=st["eq_num"], fontSize=8.85, leading=9.9)
    st["fcap"] = ParagraphStyle(
        "fcap6", parent=st["fcap"], fontSize=6.9, leading=7.85,
        spaceBefore=1.2)
    st["tnum"] = ParagraphStyle(
        "tnum6", parent=st["tnum"], fontSize=7.25, leading=8.0,
        spaceAfter=0.1)
    st["tcap"] = ParagraphStyle(
        "tcap6", parent=st["tcap"], fontSize=7.15, leading=8.0,
        spaceAfter=1.0)
    st["tnote"] = ParagraphStyle(
        "tnote6", parent=st["tnote"], fontSize=5.9, leading=6.75,
        spaceBefore=0.8)
    st["ref"] = ParagraphStyle(
        "ref6", parent=st["ref"], fontSize=6.85, leading=7.75,
        leftIndent=4.5 * mm, firstLineIndent=-4.5 * mm, spaceAfter=0.65)
    return st


def _tbl(roman, title, hdr, rows, widths, st, aligns, note="", font=5.55, pad=0.72):
    return base.VStack([
        base.safe_p(f"TABLE {roman}", st["tnum"]),
        base.safe_p(base.small_caps_markup(title, 7.15, 5.85), st["tcap"]),
        base.ieee_table(hdr, rows, widths, st, aligns=aligns,
                        font_sz=font, pad_v=pad),
        base.safe_p(note, st["tnote"]),
    ], CW)


def _fig_box(fname, width_mm, caption, st):
    p = FIG / fname
    with PILImage.open(p) as im:
        w, h = im.size
    img = Image(str(p), width=width_mm * mm, height=width_mm * mm * h / w)
    img.hAlign = "CENTER"
    return base.VStack([img, base.safe_p(caption, st["fcap"])], width_mm * mm)


def _img_only(fname, width_mm):
    p = FIG / fname
    with PILImage.open(p) as im:
        w, h = im.size
    img = Image(str(p), width=width_mm * mm, height=width_mm * mm * h / w)
    img.hAlign = "CENTER"
    return img


def _strip(items, widths, caption, st, gutter=4.0):
    cells = []
    col_widths = []
    for i, (item, width) in enumerate(zip(items, widths)):
        if i:
            cells.append("")
            col_widths.append(gutter * mm)
        cells.append(item)
        col_widths.append(width * mm)
    t = Table([cells], colWidths=col_widths)
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return base.VStack([t, base.safe_p(caption, st["fcap"])], CW)


def _pair(a, b, wa, wb):
    t = Table([[a, "", b]], colWidths=[wa * mm, 5.0 * mm, wb * mm])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return base.VStack([t], CW)


def _fig(fname, width_mm, caption, st):
    return base.VStack([_fig_box(fname, width_mm, caption, st)], CW)


def build_float_map(T, st):
    title = base.VStack([
        base.safe_p(
            "Balancing Classification Performance and<br/>"
            "Computational Efficiency in ECG<br/>"
            "Arrhythmia Classification", st["title"]),
        Spacer(1, 16),
    ], CW)

    t1_box = base.VStack([
        base.safe_p("TABLE I", st["tnum"]),
        base.safe_p(base.small_caps_markup(
            "Dataset and Experimental Configuration", 7.15, 5.85), st["tcap"]),
        base.ieee_table(T["t1"][0], T["t1"][1], [29 * mm, 64 * mm], st,
                        aligns=["L", "L"], font_sz=5.8, pad_v=0.65),
    ], 93 * mm)
    t2_box = base.VStack([
        base.safe_p("TABLE II", st["tnum"]),
        base.safe_p(base.small_caps_markup(
            "Number of Beats per Class (Verified Exact)", 7.15, 5.85), st["tcap"]),
        base.ieee_table(T["t2"][0], T["t2"][1],
                        [28 * mm, 14 * mm, 12.5 * mm, 13.5 * mm, 15.4 * mm],
                        st, aligns=["L", "R", "R", "R", "R"],
                        font_sz=5.8, mid_rules=[3], pad_v=0.8),
        base.safe_p(
            "All 38 MLII+V1 records are disjoint across subsets; 65.11% of DS1 S "
            "beats (586/900) are in validation, leaving 314 training S beats "
            "(N:S = 107.2:1) versus 1,801 in DS2 (5.74× test/train ratio).",
            st["tnote"]),
    ], 83.4 * mm)
    t1t2 = _pair(t1_box, t2_box, 93, 83.4)

    f2 = _fig_box(
        "fig2_authentic_stft_waveforms.jpg", 96,
        "Fig. 2. Representative two-lead ECG waveforms (MLII, V1) and STFT "
        "log-magnitude spectrograms for N, S, and V beats.", st)
    f3 = _fig_box(
        "fig2_authentic_segmentation.png", 80.4,
        "Fig. 3. Two-lead ECG heartbeat segmentation around annotated R-peak "
        "position n<sub>i</sub> (108 pre-R = 300 ms; 216 post-R = 600 ms buffer).", st)
    f2f3 = _pair(f2, f3, 96, 80.4)

    t3 = _tbl(
        "III", "Models, Input Shapes, Layer Dimensions, Complexity, and Training Hyperparameters",
        *T["t3"], [23 * mm, 19 * mm, 63 * mm, 28 * mm, CW - 133 * mm], st,
        ["L", "C", "L", "C", "L"],
        note="All DL: AdamW (lr = 10−3, weight decay = 10−4, batch 128), early stopping "
             "on validation macro-F1. BN = batch normalization; GAP = global/adaptive average "
             "pooling; FC = fully connected; pat. = patience. Classical models used median "
             "imputation and z-scaling fitted on training data only.",
        font=5.7, pad=0.65)

    t4 = _tbl(
        "IV", "Binary Classification Performance (N vs. S+V) on Held-Out DS2 (N = 41,889, Seed 42)",
        *T["t4"],
        [23.5 * mm, 13.5 * mm, 15 * mm, 16 * mm, 14 * mm, 14 * mm, 13.5 * mm,
         15.5 * mm, 15 * mm, 14.5 * mm, CW - 154.5 * mm], st,
        ["L"] + ["C"] * 10,
        note="Supports: 36,872 N and 5,017 abnormal (S+V). Bold = column best. All metrics "
             "verified against confusion matrices (<10−6% discrepancy). *AUC for MLP and 2D-CNN "
             "uses score-logged float32 runs; other columns use primary FP32 with FP16-cached "
             "STFT. — = no saved continuous scores.",
        font=5.7, pad=0.62)

    t5 = _tbl(
        "V", "Three-Class Classification Performance (N / S / V) on Held-Out DS2 — Complete Per-Class Metrics (Seed 42)",
        *T["t5"],
        [23 * mm, 13.5 * mm, 15 * mm, 16 * mm, 29 * mm, 29 * mm, 29 * mm,
         CW - 154.5 * mm], st, ["L"] + ["C"] * 7,
        note="Supports: 36,872 N, 1,801 S, 3,216 V (41,889; 9.03 h). Per-class columns "
             "are Precision/Recall/F1 (%). Last column routes all 1,801 true S beats. Primary "
             "= seed-42 FP32 with FP16-cached STFT (30-epoch cap/patience 6); Table VI uses "
             "the distinct legacy float32 STFT schedule.",
        font=5.7, pad=0.62)

    f5f6f7 = _strip(
        [_img_only("fig3_binary_performance.png", 70),
         _img_only("fig5_three_class_metrics_heatmap.png", 53),
         _img_only("fig6_s_class_error_and_cm.png", 53)],
        [70, 53, 53],
        "Fig. 5. Binary aggregate and abnormal-class P/R/F1 across all models. "
        "Fig. 6. Three-class aggregate metrics and per-class P/R/F1 heatmap. "
        "Fig. 7. (a) Three-class 2D-CNN confusion matrix and (b) routing of all "
        "1,801 true S beats with false-S alarms.",
        st, gutter=2.7)

    t6 = _tbl(
        "VI", "Three-Seed Repeatability on DS2 — Legacy Float32 STFT (Seeds {42, 123, 2026}, Mean ± SD)",
        *T["t6"],
        [28 * mm, 19.5 * mm, 19.5 * mm, 19.5 * mm, 20.5 * mm, 20 * mm,
         18.5 * mm, 21.5 * mm, CW - 167 * mm], st,
        ["L"] + ["C"] * 7 + ["R"],
        note="Legacy float32 STFT repeat (15-epoch cap/patience 4); Tables IV–V use the "
             "distinct primary FP32/FP16-cached schedule. Primary 3C MF1 56.17% and S recall "
             "7.55% are +2.19/+13.41 sample SD from legacy means. Last column = identical "
             "3-seed mean setup+fit+DS2 prediction seconds to Table VIII. Heavy models were "
             "not repeated on the 2-vCPU budget; per-epoch profiles are not total training time.",
        font=5.65, pad=0.6)

    t7 = _tbl(
        "VII", "Imbalance-Handling and Validation Threshold-Tuning Ablation — 2D-CNN (DS2, Seed 42, Float32)",
        *T["t7"],
        [44 * mm, 15.5 * mm, 15.5 * mm, 31.5 * mm, 16 * mm, 33.5 * mm,
         CW - 156 * mm], st, ["L"] + ["C"] * 5 + ["R"],
        note="Same split (314 training S beats, no RR features). [arg] = argmax; "
             "[val.-tuned] = multipliers selected only on DS1 validation macro-F1. S columns "
             "= Precision/Recall/F1 (%). Balanced oversampling + tuning gives the highest "
             "macro-F1 (62.80%).",
        font=5.6, pad=0.58)

    f8 = _fig(
        "fig_origrev_per_record_imbal.png", 137,
        "Fig. 8. (a) Per-record DS2 accuracy/macro-F1 for representative float32 2D-CNN; "
        "record 232 has 1,382 S beats (76.7%) and 22.5% accuracy. (b) S-F1 under default "
        "argmax versus validation-tuned thresholds for 10 imbalance strategies.", st)

    f9 = _fig(
        "fig_origrev_latency_7models.png", 137,
        "Fig. 9. Controlled single-thread x86 CPU three-class E2E latency at "
        "(a) B = 1 and (b) B = 128, with preprocessing share; (c) five-stage STFT profile.", st)

    t8 = _tbl(
        "VIII", "Model Size, MACs, Training Time, and Controlled Single-Thread x86 CPU Latency (All Seven Models)",
        *T["t8"],
        [21.5 * mm, 14 * mm, 17.5 * mm, 18 * mm, 16.5 * mm, 16.5 * mm,
         11.5 * mm, 12 * mm, 18.5 * mm, 10.5 * mm, CW - 156.5 * mm], st,
        ["L", "C", "C", "C", "C", "C", "R", "R", "C", "R", "C"],
        note="Intel Xeon @ 2.60 GHz cloud VM, one thread; median (P95) ms/beat for 3-class "
             "B = 1 and median for both tasks at B = 128. FP32 = raw tensor memory; Disk = "
             "saved .pt/.joblib. *Same 3-seed mean setup+fit+DS2 prediction seconds as Table "
             "VI. N/L = total fit wall-clock not logged; ~247/~1,003 s/epoch are separate "
             "profiles, not totals. On-device values remain pending Section IV-E.",
        font=5.55, pad=0.55)

    f10 = _fig(
        "fig_origrev_pareto_7models.png", 139,
        "Fig. 10. Pareto trade-offs: (a) binary macro-F1 and (b) balanced accuracy versus "
        "serialized disk size; (c) three-class macro-F1 versus B = 1 latency (hollow = "
        "model-only; solid = end-to-end).", st)

    t9 = _tbl(
        "IX", "ESP32-S3 On-Device Validation — 2D-CNN First, Then MLP (No Values Imputed)",
        *T["t9"],
        [30 * mm, 20.5 * mm, 20.5 * mm, 20.5 * mm, 22 * mm, 22 * mm, 17 * mm,
         CW - 152.5 * mm], st, ["L"] + ["C"] * 7,
        note="All entries await recomputation from raw COM6 logs at 240 MHz. Fixed stratified "
             "DS2 subset = 20 beats/class, seed 20261210; deployment check only, not full-DS2 "
             "performance. RAM/Flash = working arena + free heap/model bytes. Power requires "
             "an external meter.",
        font=5.55, pad=0.55)

    return {
        1: [title],
        2: [t1t2],
        3: [f2f3, t3, t4],
        4: [t5, f5f6f7, t6],
        5: [t7, f8, t8],
        6: [f9, f10, t9],
    }


def _eq_row(lhs, num, st):
    t = Table([[base.safe_p(lhs, st["eq"]), base.safe_p(f"({num})", st["eq_num"])]],
              colWidths=[COL_W - 8.5 * mm, 8.5 * mm])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 0.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def make_story(st):
    def h1(roman, title):
        pre = f"{roman}.&nbsp;&nbsp;" if roman else ""
        return base.safe_p(pre + base.small_caps_markup(title, 9.25, 7.2), st["h1"])

    def h2(letter, title):
        return base.safe_p(f"{letter}.&nbsp;&nbsp;{title}", st["h2"])

    def body(key, noindent=False):
        return base.safe_p(C[key], st["body_noindent" if noindent else "body"])

    s = [
        base.safe_p(C["abstract"], st["abs"]),
        base.safe_p(C["keywords"], st["kw"]),
        h1("I", "Introduction"), body("intro1"), body("intro2"),
        h1("II", "Related Work"), body("related1"), body("related2"),
        h1("III", "Methodology"),
        h2("A", "Dataset, Segmentation, and Tasks"),
        body("methods_intro"), body("methods_data"), body("methods_split"),
        body("methods_buffer"),
        h2("B", "Models"), body("methods_models"),
        h2("C", "Training and Evaluation"),
        body("methods_train"), body("methods_eval"),
        _eq_row("Recall<sub><i>c</i></sub> = TP<sub><i>c</i></sub> / (TP<sub><i>c</i></sub> + FN<sub><i>c</i></sub>)", "1", st),
        _eq_row("F1<sub><i>c</i></sub> = 2 × (Precision<sub><i>c</i></sub> × Recall<sub><i>c</i></sub>) / (Precision<sub><i>c</i></sub> + Recall<sub><i>c</i></sub>)", "2", st),
        base.safe_p(C["methods_eval_after"], st["body_noindent"]),
        h2("D", "Computational Efficiency"), body("methods_eff"),
        _eq_row("<i>t</i><sub>beat</sub> = (<i>t</i><sub>test</sub> / <i>N</i><sub>test</sub>) × 1000", "3", st),
        base.safe_p(C["methods_protocol"], st["body_noindent"]),
        h1("IV", "Results and Discussion"), body("results_intro"),
        h2("A", "Binary Classification Analysis"), body("binary"),
        h2("B", "Three-Class Classification Analysis"),
        body("three"), body("s_failure"), body("multiseed"),
        body("ablation"), body("perrecord"),
        h2("C", "Computational Efficiency"),
        body("efficiency"), body("efficiency_size"),
        h2("D", "Performance–Efficiency Trade-Off and Limitations"),
        body("tradeoff"), body("limitations"),
        h2("E", "On-Device Validation (ESP32-S3; Pending Raw COM6 Capture)"),
        body("esp32_1"), body("esp32_2"),
        h1("V", "Conclusion"), body("conclusion"),
        h1("", "References"),
    ]
    s += [base.safe_p(r, st["ref"]) for r in REFS]
    return s


def build_pdf():
    T = base.load_tables()
    st = make_styles()
    floats = build_float_map(T, st)
    doc = base.IEEEDocTemplate(
        str(OUT_PDF), floats, pagesize=A4,
        leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
        title=PAPER_TITLE, author="", subject="IEEE Conference Double-Blind Manuscript",
        creator="", max_pages=6)
    doc.build(make_story(st), canvasmaker=base.IEEEBlankCanvas)
    return doc.page


def build_tex():
    def esc(x):
        return base._tex_esc(x)

    def tex_table(label, caption, key, spec, note=""):
        T = base.load_tables()
        hdr, rows = T[key]
        clean = lambda v: re.sub(r"<[^>]+>", "", v).replace("&amp;", "\\&").replace("%", "\\%")
        out = ["\\begin{table*}[!t]\\centering", f"\\caption{{{caption}}}\\label{{{label}}}",
               "\\scriptsize\\setlength{\\tabcolsep}{2.2pt}\\renewcommand{\\arraystretch}{0.92}",
               f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
               " & ".join(clean(h) for h in hdr) + " \\\\midrule"]
        for row in rows:
            out.append(" & ".join(clean(str(v)) for v in row) + " \\\\")
        out += ["\\bottomrule", "\\end{tabular}"]
        if note:
            out.append("\\parbox{0.97\\textwidth}{\\scriptsize " + esc(note) + "}")
        out.append("\\end{table*}")
        return "\n".join(out)

    refs = "\n".join("\\bibitem{r%d} %s" % (i + 1, base._tex_esc(re.sub(r"^\[\d+\]\s*", "", r), False))
                     for i, r in enumerate(REFS))
    figs = {
        "wf": "\\begin{figure*}[!t]\\centering\\includegraphics[width=0.70\\textwidth]{figures/fig2_authentic_stft_waveforms.jpg}\\caption{Representative two-lead ECG waveforms and STFT log-magnitude spectrograms for N, S, and V beats. Original Fig.~2 is paired with segmentation in the compact layout.}\\label{fig:stft}\\end{figure*}",
    }
    tex = f"""% Six-page A4 condensation; the 10-page revision is preserved separately.
% Physical ESP32-S3 values intentionally remain pending raw COM6 capture.
\\documentclass[conference,a4paper,10pt]{{IEEEtran}}
\\usepackage{{cite,amsmath,amssymb,amsfonts,graphicx,booktabs,textcomp}}
\\begin{{document}}
\\title{{{PAPER_TITLE}}}
\\author{{\\IEEEauthorblockN{{\\phantom{{Anonymous}}}}\\IEEEauthorblockA{{\\phantom{{Affiliation}}}}}}
\\maketitle
\\begin{{abstract}}
{esc(re.sub(r'^<i>Abstract</i>—', '', C['abstract']))}
\\end{{abstract}}
\\begin{{IEEEkeywords}}
{esc(re.sub(r'^<i>Keywords</i>—', '', C['keywords']))}
\\end{{IEEEkeywords}}
\\section{{Introduction}}
{esc(C['intro1'])}

{esc(C['intro2'])}
\\section{{Related Work}}
{esc(C['related1'])}

{esc(C['related2'])}
\\section{{Methodology}}
\\subsection{{Dataset, Segmentation, and Tasks}}
{esc(C['methods_intro'])}

{esc(C['methods_data'])}

{esc(C['methods_split'])}

{esc(C['methods_buffer'])}
{tex_table('tab:cfg','Dataset and Experimental Configuration','t1','ll')}
{tex_table('tab:counts','Number of Beats per Class (Verified Exact)','t2','lrrrr')}
\\begin{{figure*}}[!t]\\centering
\\includegraphics[width=0.52\\textwidth]{{figures/fig2_authentic_stft_waveforms.jpg}}\\
\\includegraphics[width=0.40\\textwidth]{{figures/fig2_authentic_segmentation.png}}
\\caption{{Representative two-lead waveforms/STFTs (original Fig.~2) and 324-sample R-peak segmentation (original Fig.~3; 108 pre-R, 216 post-R = 600 ms).}}\\label{{fig:inputs}}
\\end{{figure*}}
\\subsection{{Models}}
{esc(C['methods_models'])}
{tex_table('tab:models','Models, Input Shapes, Layer Dimensions, Complexity, and Training Hyperparameters','t3','lclcl')}
\\subsection{{Training and Evaluation}}
{esc(C['methods_train'])}

{esc(C['methods_eval'])}
\\begin{{equation}}\\mathrm{{Recall}}_c=\\frac{{\\mathrm{{TP}}_c}}{{\\mathrm{{TP}}_c+\\mathrm{{FN}}_c}}\\end{{equation}}
\\begin{{equation}}\\mathrm{{F1}}_c=2\\frac{{\\mathrm{{Precision}}_c\\times\\mathrm{{Recall}}_c}}{{\\mathrm{{Precision}}_c+\\mathrm{{Recall}}_c}}\\end{{equation}}
\\noindent {esc(C['methods_eval_after'])}
\\subsection{{Computational Efficiency}}
{esc(C['methods_eff'])}
\\begin{{equation}}t_{{\\mathrm{{beat}}}}=\\frac{{t_{{\\mathrm{{test}}}}}}{{N_{{\\mathrm{{test}}}}}}\\times1000\\end{{equation}}
\\noindent {esc(C['methods_protocol'])}
\\section{{Results and Discussion}}
{esc(C['results_intro'])}
\\subsection{{Binary Classification Analysis}}
{esc(C['binary'])}
{tex_table('tab:bin','Binary Classification Performance (N vs. S+V) on Held-Out DS2 (N = 41,889, Seed 42)','t4','lcccccccccc')}
\\begin{{figure*}}[!t]\\centering
\\includegraphics[width=0.31\\textwidth]{{figures/fig3_binary_performance.png}}\\
\\includegraphics[width=0.31\\textwidth]{{figures/fig5_three_class_metrics_heatmap.png}}\\
\\includegraphics[width=0.31\\textwidth]{{figures/fig6_s_class_error_and_cm.png}}
\\caption{{Binary aggregate and abnormal-class P/R/F1 (original Fig.~5); three-class aggregate and per-class P/R/F1 heatmap (Fig.~6); and three-class confusion matrix with routing of all 1,801 true S beats (Fig.~7).}}\\label{{fig:bin}}\\end{{figure*}}
\\subsection{{Three-Class Classification Analysis}}
{esc(C['three'])}
{tex_table('tab:3c','Three-Class Classification Performance (N/S/V) on Held-Out DS2 — Complete Per-Class Metrics (Seed 42)','t5','lccccccc')}
{esc(C['s_failure'])}

{esc(C['multiseed'])}
{tex_table('tab:mseed','Three-Seed Repeatability on DS2 — Legacy Float32 STFT, Mean ± SD','t6','lcccccccr')}
{esc(C['ablation'])}
{tex_table('tab:imbal','Imbalance-Handling and Validation Threshold-Tuning Ablation — 2D-CNN (DS2, Seed 42, Float32)','t7','lcccccr')}
\\begin{{figure*}}[!t]\\centering\\includegraphics[width=0.70\\textwidth]{{figures/fig_origrev_per_record_imbal.png}}\\caption{{Per-record DS2 generalization and S-F1 for 10 imbalance-handling strategies (original Fig.~8).}}\\label{{fig:records}}\\end{{figure*}}
{esc(C['perrecord'])}
\\subsection{{Computational Efficiency}}
{esc(C['efficiency'])}
{tex_table('tab:eff','Model Size, MACs, Training Time, and Controlled Single-Thread x86 CPU Latency','t8','lcccccrrcrc')}
\\begin{{figure*}}[!t]\\centering\\includegraphics[width=0.70\\textwidth]{{figures/fig_origrev_latency_7models.png}}\\caption{{Controlled x86 E2E latency at B=1/B=128 and five-stage STFT profile (original Fig.~9).}}\\label{{fig:latency}}\\end{{figure*}}
{esc(C['efficiency_size'])}
\\subsection{{Performance--Efficiency Trade-Off and Limitations}}
{esc(C['tradeoff'])}
\\begin{{figure*}}[!t]\\centering\\includegraphics[width=0.70\\textwidth]{{figures/fig_origrev_pareto_7models.png}}\\caption{{Serialized-size/latency Pareto trade-offs (original Fig.~10).}}\\label{{fig:pareto}}\\end{{figure*}}
{esc(C['limitations'])}
\\subsection{{On-Device Validation (ESP32-S3; Pending Raw COM6 Capture)}}
{esc(C['esp32_1'])}
{tex_table('tab:esp32','ESP32-S3 On-Device Validation — 2D-CNN First, Then MLP (No Values Imputed)','t9','lccccccc')}
{esc(C['esp32_2'])}
\\section{{Conclusion}}
{esc(C['conclusion'])}
\\begin{{thebibliography}}{{99}}
{refs}
\\end{{thebibliography}}
\\end{{document}}
"""
    OUT_TEX.write_text(tex, encoding="utf-8")


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    n = build_pdf()
    build_tex()
    print(f"PDF_PAGES={n}")
    print(f"PDF={OUT_PDF}")
    print(f"TEX={OUT_TEX}")
    if n != 6:
        raise SystemExit(f"Expected exactly 6 pages, got {n}")




def build_docx():
    """Create the editable Word version with explicit six-page section layout.

    The PDF is the authoritative fixed-layout rendering. Word processors may
    repaginate tables/figures, but all content and pending markers are synced.
    """
    import docx
    from docx.enum.section import WD_SECTION
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    from docx.shared import Mm, Pt, RGBColor

    T = base.load_tables()
    d = docx.Document()
    cp = d.core_properties
    cp.author = ""; cp.last_modified_by = ""; cp.title = PAPER_TITLE
    cp.subject = "IEEE Conference Double-Blind Manuscript — Six-Page Condensation"
    cp.comments = ""; cp.keywords = ""
    sec = d.sections[0]
    base._cfg_sec(sec); base._set_cols(sec, 1)

    def new_page():
        sc = d.add_section(WD_SECTION.NEW_PAGE)
        base._cfg_sec(sc); base._set_cols(sc, 1)

    def body_cols():
        sc = d.add_section(WD_SECTION.CONTINUOUS)
        base._cfg_sec(sc); base._set_cols(sc, 2, 5.0)

    def para(txt, size=8.2, leading=9.25, indent=3.2, after=0.45,
             align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, italic=False,
             container=None):
        c = container if container is not None else d
        p = c.add_paragraph(); p.alignment = align
        p.paragraph_format.first_line_indent = Mm(indent)
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = Pt(leading)
        p.paragraph_format.widow_control = False
        base._add_runs(p, txt, size, bold, italic)
        return p

    def h1(roman, title):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(1.2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{roman}.  {title}" if roman else title)
        r.font.name = "Times New Roman"; r.font.size = Pt(9.2); r.font.small_caps = True
        r.font.color.rgb = RGBColor(0, 0, 0)

    def h2(letter, title):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(2.6); p.paragraph_format.space_after = Pt(0.8)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{letter}.  {title}")
        r.font.name = "Times New Roman"; r.font.size = Pt(8.7); r.italic = True
        r.font.color.rgb = RGBColor(0, 0, 0)

    def body(key, noindent=False):
        return para(C[key], indent=0 if noindent else 3.2)

    def equation(txt):
        return para(txt, indent=0, align=WD_ALIGN_PARAGRAPH.CENTER, after=0.4)

    def _zero_cell_margins(cell):
        cell._tc.get_or_add_tcPr().append(parse_xml(
            f'<w:tcMar {nsdecls("w")}>'
            '<w:top w:w="0" w:type="dxa"/><w:left w:w="0" w:type="dxa"/>'
            '<w:bottom w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/>'
            '</w:tcMar>'))

    def table(roman, cap, hdrs, rows, note="", fsz=5.45, container=None):
        c = container if container is not None else d
        pn = c.add_paragraph(); pn.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pn.paragraph_format.space_before = Pt(2); pn.paragraph_format.space_after = Pt(0.1)
        pn.paragraph_format.keep_with_next = True
        rn = pn.add_run(f"TABLE {roman}")
        rn.font.name = "Times New Roman"; rn.font.size = Pt(7.1); rn.font.color.rgb = RGBColor(0, 0, 0)
        pc = c.add_paragraph(); pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc.paragraph_format.space_after = Pt(0.8); pc.paragraph_format.keep_with_next = True
        rc = pc.add_run(cap)
        rc.font.name = "Times New Roman"; rc.font.size = Pt(7.0); rc.font.small_caps = True
        rc.font.color.rgb = RGBColor(0, 0, 0)
        tb = c.add_table(rows=1 + len(rows), cols=len(hdrs))
        tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        tb.autofit = True
        tb._tbl.tblPr.append(parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:insideH w:val="single" w:sz="2" w:space="0" w:color="666666"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'))
        for ci, h in enumerate(hdrs):
            cell = tb.rows[0].cells[ci]; _zero_cell_margins(cell)
            cell._tc.get_or_add_tcPr().append(parse_xml(
                f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders>'))
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0.4); p.paragraph_format.space_after = Pt(0.4)
            p.paragraph_format.line_spacing = Pt(fsz + 0.7)
            base._add_runs(p, h, fsz, base_bold=True)
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                cell = tb.rows[ri + 1].cells[ci]; _zero_cell_margins(cell)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(0.35); p.paragraph_format.space_after = Pt(0.35)
                p.paragraph_format.line_spacing = Pt(fsz + 0.7)
                base._add_runs(p, str(val), fsz - 0.05)
        if note:
            np_ = c.add_paragraph(); np_.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            np_.paragraph_format.space_before = Pt(0.5); np_.paragraph_format.space_after = Pt(0.8)
            np_.paragraph_format.line_spacing = Pt(6.2)
            base._add_runs(np_, note, 5.65, base_italic=True)

    def figure(fname, width_mm, cap, container=None):
        c = container if container is not None else d
        p = c.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1.5); p.paragraph_format.space_after = Pt(0.5)
        p.add_run().add_picture(str(FIG / fname), width=Mm(width_mm))
        cp_ = c.add_paragraph(); cp_.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        cp_.paragraph_format.space_after = Pt(0.8); cp_.paragraph_format.line_spacing = Pt(7.1)
        base._add_runs(cp_, cap, 6.55)

    def outer_pair(wa, wb):
        tb = d.add_table(rows=1, cols=2); tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        tb.autofit = False
        tb.columns[0].width = Mm(wa); tb.columns[1].width = Mm(wb)
        for cell in tb.rows[0].cells:
            _zero_cell_margins(cell)
        return tb.cell(0, 0), tb.cell(0, 1)

    # Page 1: title and opening two-column narrative.
    tp = d.add_paragraph(); tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(14); tp.paragraph_format.line_spacing = Pt(24)
    r = tp.add_run(PAPER_TITLE)
    r.font.name = "Times New Roman"; r.font.size = Pt(22); r.font.color.rgb = RGBColor(0, 0, 0)
    body_cols()
    para(C["abstract"], size=7.9, leading=8.9, after=1.8, bold=True)
    para(C["keywords"], size=7.9, leading=8.9, after=2.2, bold=True, italic=True)
    h1("I", "Introduction"); body("intro1"); body("intro2")
    h1("II", "Related Work"); body("related1"); body("related2")
    h1("III", "Methodology"); h2("A", "Dataset, Segmentation, and Tasks")
    body("methods_intro"); body("methods_data")

    # Page 2: configuration and the remaining methods/opening results.
    new_page()
    lc, rc = outer_pair(93, 83.4)
    table("I", "Dataset and Experimental Configuration", *T["t1"], container=lc)
    table("II", "Number of Beats per Class (Verified Exact)", *T["t2"],
          note="All 38 MLII+V1 records are disjoint; 314 training S beats (N:S = 107.2:1) "
               "versus 1,801 in DS2 (5.74× test/train ratio).", container=rc)
    body_cols()
    body("methods_split"); body("methods_buffer")
    h2("B", "Models"); body("methods_models")
    h2("C", "Training and Evaluation"); body("methods_train"); body("methods_eval")
    equation("Recall<sub><i>c</i></sub> = TP<sub><i>c</i></sub>/(TP<sub><i>c</i></sub> + FN<sub><i>c</i></sub>)        (1)")
    equation("F1<sub><i>c</i></sub> = 2 × Precision<sub><i>c</i></sub> × Recall<sub><i>c</i></sub>/(Precision<sub><i>c</i></sub> + Recall<sub><i>c</i></sub>)        (2)")
    body("methods_eval_after", noindent=True)
    h2("D", "Computational Efficiency"); body("methods_eff")
    equation("<i>t</i><sub>beat</sub> = (<i>t</i><sub>test</sub>/<i>N</i><sub>test</sub>) × 1000        (3)")
    body("methods_protocol", noindent=True)
    h1("IV", "Results and Discussion"); body("results_intro")
    h2("A", "Binary Classification Analysis"); body("binary")
    h2("B", "Three-Class Classification Analysis"); body("three"); body("s_failure")

    # Page 3: input figures and model/binary tables, then repeat/ablation analysis.
    new_page()
    lc, rc = outer_pair(96, 80.4)
    figure("fig2_authentic_stft_waveforms.jpg", 96,
           "Fig. 2. Representative two-lead ECG waveforms and STFT spectrograms for N, S, and V beats.", lc)
    figure("fig2_authentic_segmentation.png", 80.4,
           "Fig. 3. Two-lead ECG heartbeat segmentation around annotated R-peak n<sub>i</sub> (108 pre-R = 300 ms; 216 post-R = 600 ms).", rc)
    table("III", "Models, Input Shapes, Layer Dimensions, Complexity, and Training Hyperparameters",
          *T["t3"], note="All DL: AdamW, batch 128, early stopping on validation macro-F1. Classical models used training-only median imputation and z-scaling.")
    table("IV", "Binary Classification Performance (N vs. S+V) on Held-Out DS2 (N = 41,889, Seed 42)",
          *T["t4"], note="Supports: 36,872 N and 5,017 abnormal. *AUC uses score-logged runs; other columns use primary FP32 with FP16-cached STFT. — = unavailable scores.")
    body_cols()
    body("multiseed"); body("ablation"); body("perrecord")

    # Page 4: three-class table, S-routing/binary figures, multi-seed table, then efficiency/limits.
    new_page()
    table("V", "Three-Class Classification Performance (N/S/V) on Held-Out DS2 — Complete Per-Class Metrics (Seed 42)",
          *T["t5"], note="Per-class entries = Precision/Recall/F1 (%). Last column routes all 1,801 true S beats. Primary = FP32/FP16-cached STFT; Table VI uses legacy float32 STFT.")
    outer = d.add_table(rows=1, cols=3); outer.alignment = WD_TABLE_ALIGNMENT.CENTER
    outer.autofit = False
    for i, w in enumerate([70, 53, 53]):
        outer.columns[i].width = Mm(w); _zero_cell_margins(outer.cell(0, i))
    figure("fig3_binary_performance.png", 70,
           "Fig. 5. Binary aggregate and abnormal-class P/R/F1 across all models.", outer.cell(0, 0))
    figure("fig5_three_class_metrics_heatmap.png", 53,
           "Fig. 6. Three-class aggregate metrics and per-class P/R/F1 heatmap.", outer.cell(0, 1))
    figure("fig6_s_class_error_and_cm.png", 53,
           "Fig. 7. (a) Three-class 2D-CNN confusion matrix; (b) true-S routing across seven models.", outer.cell(0, 2))
    table("VI", "Three-Seed Repeatability on DS2 — Legacy Float32 STFT (Mean ± SD)",
          *T["t6"], note="Mean ± SD over seeds {42, 123, 2026}. Primary 3C MF1/S recall = 56.17%/7.55%, or +2.19/+13.41 sample SD from legacy means. Last column = same setup+fit+DS2 prediction definition as Table VIII.")
    body_cols()
    h2("C", "Computational Efficiency"); body("efficiency"); body("efficiency_size")
    h2("D", "Performance–Efficiency Trade-Off and Limitations")
    body("tradeoff"); body("limitations")

    # Page 5: ablation, record/latency figures, full resource table, edge protocol and conclusion.
    new_page()
    table("VII", "Imbalance-Handling and Validation Threshold-Tuning Ablation — 2D-CNN (DS2, Seed 42, Float32)",
          *T["t7"], note="Same split (314 training S beats, no RR features). [arg] = argmax; [val.-tuned] = multipliers selected only on DS1 validation macro-F1. S columns = Precision/Recall/F1 (%).")
    figure("fig_origrev_per_record_imbal.png", 137,
           "Fig. 8. (a) Per-record DS2 accuracy/macro-F1 for representative float32 2D-CNN; record 232 has 1,382 S beats (76.7%) and 22.5% accuracy. (b) S-F1 under argmax versus validation-tuned thresholds.")
    table("VIII", "Model Size, MACs, Training Time, and Controlled Single-Thread x86 CPU Latency (All Seven Models)",
          *T["t8"], note="Intel Xeon @ 2.60 GHz cloud VM, one thread; median (P95) ms/beat for 3-class B = 1 and medians for both tasks at B = 128. FP32 = raw tensor memory; Disk = saved artifact. *Same 3-seed setup+fit+DS2 prediction seconds as Table VI. N/L = total fit wall-clock not logged.")
    body_cols()
    h2("E", "On-Device Validation (ESP32-S3; Pending Raw COM6 Capture)")
    body("esp32_1"); body("esp32_2")
    h1("V", "Conclusion"); body("conclusion")
    h1("", "References")
    for rf in REFS[:4]:
        para(rf, size=6.55, leading=7.25, indent=-4.5, after=0.45)

    # Page 6: latency/Pareto figures, pending ESP32 table, remaining references.
    new_page()
    figure("fig_origrev_latency_7models.png", 137,
           "Fig. 9. Controlled single-thread x86 CPU three-class E2E latency at (a) B = 1 and (b) B = 128, with preprocessing share; (c) five-stage STFT profile.")
    figure("fig_origrev_pareto_7models.png", 139,
           "Fig. 10. Pareto trade-offs: (a) binary macro-F1 and (b) balanced accuracy versus serialized disk size; (c) three-class macro-F1 versus B = 1 latency (hollow = model-only; solid = end-to-end).")
    table("IX", "ESP32-S3 On-Device Validation — 2D-CNN First, Then MLP (No Values Imputed)",
          *T["t9"], note="All entries await recomputation from raw COM6 logs at 240 MHz. Fixed DS2 subset = 20 beats/class, seed 20261210; deployment check only. Power requires an external meter.")
    body_cols()
    for rf in REFS[4:]:
        para(rf, size=6.55, leading=7.25, indent=-4.5, after=0.45)
    d.save(str(OUT_DOCX))


_old_main = main
def main():
    HERE.mkdir(parents=True, exist_ok=True)
    n = build_pdf()
    build_tex()
    build_docx()
    print(f"PDF_PAGES={n}")
    print(f"PDF={OUT_PDF}")
    print(f"DOCX={OUT_DOCX}")
    print(f"TEX={OUT_TEX}")
    if n != 6:
        raise SystemExit(f"Expected exactly 6 pages, got {n}")


if __name__ == "__main__":
    main()
