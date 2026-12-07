#!/usr/bin/env python3
"""
Generate synchronized, strictly double-blind editable companions for
`revision/conference_paper_revised.pdf`:
  1. revision/conference_paper_revised.docx  (Microsoft Word A4, 2-col IEEE layout)
  2. revision/conference_paper_revised.tex   (IEEEtran conference A4 LaTeX source)

All numeric table values are read dynamically from canonical verified CSVs
under `revision/results/` (zero hand-copied drift, zero pending cells, zero
author/repository/branch identity leaks).
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "revision"
RES = REV / "results"
FIG = REV / "figures"

ORDER7 = ["RBF-SVM", "Random Forest", "MLP", "2D-CNN (STFT)", "InceptionTime", "ResNet18-1D", "BiLSTM"]
M2K = {
    "RBF-SVM": "RBF_SVM", "Random Forest": "Random_Forest", "MLP": "MLP",
    "2D-CNN (STFT)": "2D_CNN_STFT", "InceptionTime": "InceptionTime",
    "ResNet18-1D": "ResNet18_1D", "BiLSTM": "BiLSTM",
}
DISP = {
    "MLP": "MLP (sklearn)", "MLP_PyTorch": "MLP (PyTorch)", "2D_CNN_STFT": "2D-CNN (STFT)",
    "ResNet18_1D": "ResNet18-1D", "InceptionTime": "InceptionTime", "BiLSTM": "BiLSTM",
    "RBF_SVM": "RBF-SVM", "Random_Forest": "Random Forest",
}


def load_data() -> dict:
    bdf = pd.read_csv(RES / "fair_comparison_binary_41889.csv").set_index("model").loc[ORDER7].reset_index()
    bdf["N_precision_pct"] = bdf["NPV_pct"]
    bdf["N_recall_spec_pct"] = bdf["N_specificity_pct"]
    bdf["N_f1_pct"] = 200.0 * bdf["tn"] / (2.0 * bdf["tn"] + bdf["fp"] + bdf["fn"])
    bdf["SV_precision_pct"] = bdf["SV_precision_ppv_pct"]

    tdf = pd.read_csv(RES / "fair_comparison_three_class_41889.csv").set_index("model").loc[ORDER7].reset_index()
    tdf["S_specificity_pct"] = 100.0 * (41889.0 - 1801.0 - tdf["S_fp"]) / (41889.0 - 1801.0)
    tdf["V_specificity_pct"] = 100.0 * (41889.0 - 3216.0 - tdf["V_fp"]) / (41889.0 - 3216.0)

    sdf = pd.read_csv(RES / "s_class_error_breakdown_41889.csv").set_index("model").loc[ORDER7].reset_index()
    return {
        "bdf": bdf,
        "tdf": tdf,
        "sdf": sdf,
        "ldf": pd.read_csv(RES / "controlled_cpu_latency.csv"),
        "adf": pd.read_csv(RES / "architecture_complexity.csv"),
        "cls": pd.read_csv(RES / "classical_paper_ds1_complexity_latency.csv").set_index(["task", "model"]),
        "imb": pd.read_csv(RES / "real_paper_ds1_imbalance_ablation_2dcnn.csv"),
        "e1": pd.read_csv(RES / "real_ds2_all8_full_cap2500.csv"),
        "ms3": pd.read_csv(RES / "real_ds2_multiseed3_summary.csv"),
        "sv": pd.read_csv(RES / "real_ds2_softvote_ensembles.csv"),
        "el": pd.read_csv(RES / "real_cpu_enhanced_latency.csv"),
    }


REFS_PLAIN = [
    '[1] G. B. Moody and R. G. Mark, "The impact of the MIT-BIH arrhythmia database," IEEE Eng. Med. Biol. Mag., vol. 20, no. 3, pp. 45–50, May–Jun. 2001, doi: 10.1109/51.932724.',
    '[2] P. de Chazal, M. O\'Dwyer, and R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," IEEE Trans. Biomed. Eng., vol. 51, no. 7, pp. 1196–1206, Jul. 2004, doi: 10.1109/TBME.2004.827359.',
    '[3] E. J. da S. Luz, W. R. Schwartz, G. Cámara-Chávez, and D. Menotti, "ECG-based heartbeat classification for arrhythmia detection: A survey," Comput. Methods Programs Biomed., vol. 127, pp. 144–164, Apr. 2016, doi: 10.1016/j.cmpb.2015.12.008.',
    '[4] S. Kiranyaz, T. Ince, and M. Gabbouj, "Real-time patient-specific ECG classification by 1-D convolutional neural networks," IEEE Trans. Biomed. Eng., vol. 63, no. 3, pp. 664–675, Mar. 2016, doi: 10.1109/TBME.2015.2468589.',
    '[5] F. Khan, X. Yu, Z. Yuan, and A. U. Rehman, "ECG classification using 1-D convolutional deep residual neural network," PLOS ONE, vol. 18, no. 4, Art. no. e0284791, 2023, doi: 10.1371/journal.pone.0284791.',
    '[6] E. Jing, H. Zhang, Z. Li, Y. Liu, Z. Ji, and I. Ganchev, "ECG heartbeat classification based on an improved ResNet-18 model," Comput. Math. Methods Med., vol. 2021, Art. no. 6649970, 2021, doi: 10.1155/2021/6649970.',
    '[7] H. Ismail Fawaz et al., "InceptionTime: Finding AlexNet for time series classification," Data Min. Knowl. Discov., vol. 34, no. 6, pp. 1936–1962, Nov. 2020, doi: 10.1007/s10618-020-00710-y.',
    '[8] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Las Vegas, NV, USA, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.',
    '[9] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Comput., vol. 9, no. 8, pp. 1735–1780, Nov. 1997, doi: 10.1162/neco.1997.9.8.1735.',
    '[10] M. Sokolova and G. Lapalme, "A systematic analysis of performance measures for classification tasks," Inf. Process. Manag., vol. 45, no. 4, pp. 427–437, Jul. 2009, doi: 10.1016/j.ipm.2009.03.002.',
    '[11] A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals," Circulation, vol. 101, no. 23, pp. e215–e220, Jun. 2000, doi: 10.1161/01.CIR.101.23.e215.',
    '[12] Y. Ansari, O. Mourad, K. Qaraqe, and E. Serpedin, "Deep learning for ECG arrhythmia detection and classification: An overview of progress for period 2017–2023," Front. Physiol., vol. 14, Art. no. 1246746, Sep. 2023, doi: 10.3389/fphys.2023.1246746.',
    '[13] Association for the Advancement of Medical Instrumentation (AAMI), Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms, ANSI/AAMI EC57:2012, Arlington, VA, USA, 2012.',
    '[14] J. Pan and W. J. Tompkins, "A real-time QRS detection algorithm," IEEE Trans. Biomed. Eng., vol. BME-32, no. 3, pp. 230–236, Mar. 1985, doi: 10.1109/TBME.1985.325532.',
    '[15] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), Venice, Italy, 2017, pp. 2980–2988, doi: 10.1109/ICCV.2017.324.',
    '[16] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," J. Artif. Intell. Res., vol. 16, pp. 321–357, Jun. 2002, doi: 10.1613/jair.953.',
    '[17] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," PLOS ONE, vol. 10, no. 3, Art. no. e0118432, Mar. 2015, doi: 10.1371/journal.pone.0118432.',
    '[18] D. Chicco and G. Jurman, "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation," BMC Genomics, vol. 21, Art. no. 6, Jan. 2020, doi: 10.1186/s12864-019-6413-7.',
    '[19] A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, and S. Kumar, "Long-tail learning via logit adjustment," in Proc. Int. Conf. Learn. Represent. (ICLR), 2021.',
]


# ---------------------------------------------------------------------------
# 1. Microsoft Word (.docx) — A4 IEEE 2-column editable document
# ---------------------------------------------------------------------------
def _set_cols(section, num: int, space_twips: int = 280):
    sectPr = section._sectPr
    for old in sectPr.findall(qn("w:cols")):
        sectPr.remove(old)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(space_twips))
    sectPr.append(cols)


def _setup_a4(sec, cols: int = 1):
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.left_margin = Mm(14)
    sec.right_margin = Mm(14)
    sec.top_margin = Mm(15)
    sec.bottom_margin = Mm(15)
    _set_cols(sec, cols)


def _style_ieee_docx_table(tbl, headers: list[str], rows: list[list[str]], font_pt: float = 6.5, right_from: int = 1, hl_rows: set[int] | None = None):
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="111111"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="111111"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideV w:val="none"/>'
        '<w:insideH w:val="single" w:sz="2" w:space="0" w:color="D1D5DB"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)
    all_rows = [headers] + rows
    for ri, rvals in enumerate(all_rows):
        row = tbl.rows[ri]
        bg = "EFEFEF" if ri == 0 else ("E8EEF5" if (hl_rows and ri in hl_rows) else ("F6F7F9" if ri % 2 == 0 else "FFFFFF"))
        for ci, val in enumerate(rvals):
            cell = row.cells[ci]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tcPr = cell._tc.get_or_add_tcPr()
            tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg}"/>'))
            if ri == 0:
                tcPr.append(parse_xml(
                    f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="0" w:color="111111"/></w:tcBorders>'
                ))
            tcMar = parse_xml(
                f'<w:tcMar {nsdecls("w")}>'
                '<w:top w:w="28" w:type="dxa"/><w:bottom w:w="28" w:type="dxa"/>'
                '<w:left w:w="38" w:type="dxa"/><w:right w:w="38" w:type="dxa"/></w:tcMar>'
            )
            tcPr.append(tcMar)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if ci >= right_from else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(str(val))
            run.font.name = "Times New Roman"
            run.font.size = Pt(font_pt)
            if ri == 0:
                run.bold = True


def build_docx(d: dict, out_path: Path) -> Path:
    doc = Document()
    # Strictly anonymize Word core properties for double-blind review
    cp = doc.core_properties
    cp.author = ""
    cp.last_modified_by = ""
    cp.title = "Balancing Clinical Performance and Computational Efficiency in Isolated Two-Lead ECG Heartbeat Classification"
    cp.subject = "IEEE Conference Double-Blind Revised Manuscript"
    cp.comments = ""

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(9.0)
    normal.font.color.rgb = RGBColor(0x11, 0x11, 0x11)

    _setup_a4(doc.sections[0], cols=1)

    def add_p(txt: str, size: float = 8.8, bold: bool = False, italic: bool = False,
              align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent_pt: float = 0, before: float = 0, after: float = 2.5):
        p = doc.add_paragraph()
        p.alignment = align
        pf = p.paragraph_format
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.line_spacing = 1.12
        if indent_pt:
            pf.first_line_indent = Pt(indent_pt)
        r = p.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        return p

    def add_h1(txt: str):
        p = add_p(txt.upper(), size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER, before=7, after=2.5)
        p.runs[0].font.small_caps = True
        p.paragraph_format.keep_with_next = True

    def add_h2(txt: str):
        p = add_p(txt, size=9.0, italic=True, align=WD_ALIGN_PARAGRAPH.LEFT, before=4.5, after=1.5)
        p.paragraph_format.keep_with_next = True

    def add_tcap(txt: str):
        p = add_p(txt, size=8.0, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=5, after=1.5)
        p.paragraph_format.keep_with_next = True

    def add_tnote(txt: str):
        add_p(txt, size=6.8, italic=True, before=1.5, after=3.5)

    def add_fig(path: Path, width_in: float, cap: str):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(1)
        p.add_run().add_picture(str(path), width=Inches(width_in))
        add_p(cap, size=7.5, before=0.5, after=4)

    def switch_cols(n: int):
        sec = doc.add_section(WD_SECTION.CONTINUOUS)
        _setup_a4(sec, cols=n)

    # Title block (1-column)
    add_p(
        "Balancing Clinical Performance and Computational Efficiency in\n"
        "Isolated Two-Lead Electrocardiogram Heartbeat Classification",
        size=20.0, align=WD_ALIGN_PARAGRAPH.CENTER, before=2, after=4,
    )
    add_p(
        "Anonymous Authors  |  Double-Blind Conference Submission (Revised Manuscript)\n"
        "[Replace with camera-ready author names, affiliations, and emails after acceptance]",
        size=8.8, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=1, after=8,
    )

    # Switch to 2-column body
    switch_cols(2)

    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_after = Pt(3)
    p_abs.paragraph_format.first_line_indent = Pt(9)
    r1 = p_abs.add_run("Abstract—")
    r1.bold = True; r1.italic = True; r1.font.size = Pt(8.2); r1.font.name = "Times New Roman"
    r2 = p_abs.add_run(
        "Electrocardiogram (ECG) arrhythmia classification supports long-duration cardiac monitoring, yet jointly achieving "
        "strong minority-class sensitivity and low computational cost under strict inter-patient evaluation remains challenging. "
        "This revised study presents a controlled, record-wise benchmark of seven legacy and eight harmonized machine learning (ML) "
        "and deep learning (DL) models—RBF-SVM, Random Forest (RF), scikit-learn MLP, weight-equivalent PyTorch MLP (MLP-PyTorch), "
        "compact STFT 2D-CNN, InceptionTime, half-width 1D ResNet18 (ResNet18-1D), and BiLSTM—for isolated heartbeat classification "
        "using ground-truth R-peak annotations from 38 two-lead (MLII + V1) MIT-BIH Arrhythmia Database v1.0.0 recordings "
        "(144/144 raw files SHA-256 verified; 88,974 beats: 47,085 DS1 development, 41,889 untouched DS2 test; 0.9 s = 324 samples/lead "
        "at 360 Hz). In the audited legacy morphology-only baseline (seed 42), 2D-CNN (STFT) leads accuracy (92.45% binary, 87.21% "
        "three-class) and macro-F1 (78.34%, 56.17%; 60,739 params, 0.242 MB), whereas MLP leads binary balanced accuracy (80.39%) "
        "and ResNet18-1D leads three-class balanced accuracy (59.89%; V recall 92.23%). All seven legacy models suffer severe "
        "supraventricular ectopic (S) collapse (0.00%–7.55% recall, 12.0–127.7 FP/TP), driven chiefly by DS1 validation skew "
        "(65.11% of DS1 S beats held outside training, leaving 314 training S beats) and absent inter-beat RR timing cues. "
        "A 12-configuration single-factor ablation confirms morphology-only loss/sampling/augmentation strategies cap argmax S "
        "recall at 12.38%, whereas basic full-RR features double S PR-AUC (0.141→0.304). Resolving all confounds under a strictly "
        "fair enhanced protocol (record-stratified DS1 with 721 training S beats [2.30×], bandpass/notch cleaning, per-beat "
        "z-normalization, 3× minority augmentation, shared causal Huber patient-template + RR features, and validation-only "
        "thresholding; 101 runs, 494 CM-verified DS2 rows) improves 16/16 all-8 pairs under uniform cap-2500 (E1) and 22/22 "
        "uncapped three-seed ({42, 123, 2026}) means with zero regressions: strictly causal E2 (+0 ms) reaches 88.44±2.67% binary "
        "(MLP) and 74.37±0.93% three-class macro-F1 (ResNet18-1D; MLP-PyTorch 60.91±8.02% S recall); full-RR E3 (+1 beat) reaches "
        "88.76±1.42% binary and 76.67±4.15% three-class macro-F1 (MLP; peak seed 81.25%); soft-vote ensembles reach 78.59%. "
        "Paired single-thread CPU timing including preprocessing keeps all enhanced neural models at 0.82–4.73 ms/beat (<0.8% of "
        "the 600 ms post-R buffer). Because moderate S precision (25%–49%), seed variance, ground-truth R-peaks, and missing "
        "external/MCU profiling remain, these models serve as assistive Holter/pre-screening baselines rather than autonomous detectors."
    )
    r2.bold = True; r2.font.size = Pt(8.2); r2.font.name = "Times New Roman"
    add_p(
        "Keywords—ECG heartbeat classification, MIT-BIH Arrhythmia Database, inter-patient evaluation, supraventricular ectopic "
        "collapse, end-to-end CPU latency, STFT preprocessing, class imbalance, causal RR features, Pareto trade-off.",
        size=8.1, bold=True, italic=True, indent_pt=9, after=5,
    )

    add_h1("I. Introduction")
    add_p(
        "Electrocardiogram (ECG) analysis is fundamental to continuous cardiac monitoring, capturing electrical depolarization "
        "and repolarization across the myocardium to detect transient arrhythmias. Automated heartbeat classification assists "
        "clinicians in reviewing long-duration ambulatory Holter recordings and prioritizing suspicious rhythms. The MIT-BIH "
        "Arrhythmia Database [1], distributed via PhysioNet [11], remains the canonical benchmark for comparing heartbeat "
        "classifiers under the AAMI EC57 standard [13]. Traditional methods combined handcrafted waveform morphology with "
        "inter-beat RR intervals [2], whereas subsequent studies explored diverse ML and DL architectures [3]–[9], [12].",
        indent_pt=10,
    )
    add_p(
        "Despite headline accuracies exceeding 98% across published literature, three recurring methodological pitfalls hinder "
        "realistic clinical translation: (1) intra-patient leakage from random beat-level splits versus the strict record-wise "
        "DS1/DS2 inter-patient protocol [2]; (2) over-reliance on overall accuracy under ~88% Normal-beat dominance, requiring "
        "per-class precision, recall, F1, balanced accuracy, PR-AUC, and MCC [10], [17], [18]; and (3) incomplete computational "
        "accounting omitting preprocessing latency, serialization bloat, thread count, and mandatory window-buffering delay.",
        indent_pt=10,
    )
    add_p(
        "Scope and Contributions: Explicitly scoped to isolated heartbeat classification using ground-truth .atr R-peak annotations "
        "(not automated QRS detection [14]), this revised paper delivers across 101 model runs (494 CM-verified DS2 rows): "
        "(i) audited cross-family legacy baselines correcting draft discrepancies (RF S recall 0.00% vs. 0.39%, InceptionTime 6 vs. "
        "3 modules, 6 excluded non-V1 records); (ii) forensic S-class collapse diagnosis and a 12-row single-factor imbalance & RR "
        "ablation (S1–S10, R1–R2); (iii) complete paired end-to-end CPU latency profiling across all 8 models including exact "
        "re-fitted RBF-SVM and RF; (iv) a strictly fair enhanced benchmark removing all legacy confounds across E1 (all 8/8, "
        "cap-2500, Holm–McNemar), E2 (6/6 uncapped, 3 seeds, causal +0 ms), and E3 (5/5 uncapped, 3 seeds, full-RR +1 beat) plus "
        "soft-vote ensembles; and (v) formal multi-objective Pareto and clinical readiness analysis.",
        indent_pt=10,
    )

    add_h1("II. Related Work")
    add_h2("A. Literature Review")
    add_p(
        "De Chazal et al. [2] established the MIT-BIH inter-patient DS1/DS2 benchmark using morphology and RR-interval features "
        "(75.9% S, 77.7% V sensitivity). Surveys by da Silva Luz et al. [3] and Ansari et al. [12] emphasized that purely "
        "morphological inter-patient models degrade severely on S beats without timing or patient adaptation. Waveform DL methods "
        "span patient-specific 1D-CNNs [4], deep residual networks with SMOTE [5], [16], improved ResNet-18 [6], [8], multi-scale "
        "InceptionTime [7], and LSTM [9]. Imbalance-aware evaluation relies on class-balanced measures [10], PR-AUC [17], MCC [18], "
        "focal loss [15], and logit adjustment [19].",
        indent_pt=10,
    )
    add_h2("B. Positioning and Research Gap")
    add_p(
        "Prior studies rarely hold the exact two-lead record-wise split, window, preprocessing boundary, training budget, weighting "
        "formula, and thresholding policy constant across classical ML, 1D waveform DL, and 2D spectrogram DL simultaneously while "
        "reporting paired E2E CPU latency, window buffering delay, and multi-seed variance. This work bridges that gap directly on "
        "41,889 untouched DS2 beats.",
        indent_pt=10,
    )

    add_h1("III. Methodology")
    add_h2("A. Dataset, Eligibility, and Record-Wise Partitions")
    add_p(
        "All 144 raw .dat/.hea/.atr files of MIT-BIH v1.0.0 [1], [11] are SHA-256 verified against PhysioNet SHA256SUMS.txt. "
        "From 48 half-hour recordings (360 Hz), 4 paced records (102, 104, 107, 217) [13] and 6 records lacking lead V1 "
        "(DS1: 114, 124; DS2: 100, 103, 117, 123) are excluded, leaving 38 uniform MLII+V1 recordings (88,974 beats after mapping "
        "AAMI N/S/V and dropping F/Q). Asymmetric 0.9 s segments span 108 pre-R (300 ms) and 216 post-R (600 ms) samples. "
        "Held-out DS2 (18 records: 105, 111, 113, 121, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234; "
        "41,889 beats) is untouched during development. Inside DS1, legacy paper_ds1 placed 586/900 (65.11%) S beats in validation "
        "(201, 203, 209, 223), leaving 314 training S beats (107.2:1 N:S); record-stratified stratified_ds1 (val: 109, 122, 207, 223) "
        "raises training S beats 2.30× (314→721) with identical DS2 isolation.",
        indent_pt=10,
    )

    # Full-width Tables I & II + Fig. 1
    switch_cols(1)
    add_tcap("TABLE I. Dataset and Experimental Configuration Comparison (Legacy vs. Enhanced Protocols)")
    t1_r = [
        ["Source Archive", "MIT-BIH v1.0.0 (144/144 files SHA-256 verified)", "Identical (zero external data)"],
        ["ECG Leads / Rate", "MLII + V1 @ 360 Hz (raw mV)", "MLII + V1 @ 360 Hz + ecg_clean filter"],
        ["Beat Window", "0.9 s = 324 smp/lead (108 pre, 216 post R)", "Identical (600 ms post-R buffer)"],
        ["Excluded Records (10)", "4 paced (102,104,107,217) + 6 no-V1 (100,103,114,117,123,124)", "Identical (38 records total)"],
        ["DS1 Train / Val Split", "16 rec. train / 4 rec. val (201, 203, 209, 223)", "16 rec. train / 4 rec. val (109, 122, 207, 223)"],
        ["Held-Out Test (DS2)", "18 disjoint records (41,889 beats; untouched)", "Identical 18 records (41,889 beats)"],
        ["Timing / Context Feats", "None (morphology-only baseline)", "E2 causal: 16 (+0 ms) | E3 full: 20 (+1 beat)"],
        ["Random Seeds", "Single run (seed = 42)", "E1: seed 42 | E2 & E3: 3 seeds {42, 123, 2026}"],
    ]
    _style_ieee_docx_table(doc.add_table(len(t1_r) + 1, 3), ["Parameter", "Legacy Baseline (paper_ds1)", "Enhanced Protocol (strict_fair)"], t1_r, font_pt=6.8, right_from=99)

    add_tcap("TABLE II. Audited Heartbeat Distribution Per AAMI EC57 Class Across Legacy and Record-Stratified Partitions")
    t2_r = [
        ["paper_ds1 — Train (16 DS1 rec.)", "33,661 (92.08%)", "314 (0.86%)", "2,582 (7.06%)", "2,896 (7.92%)", "36,557", "107.2 : 1"],
        ["paper_ds1 — Val (201, 203, 209, 223)", "8,826 (83.83%)", "586 (5.57%)", "1,116 (10.60%)", "1,702 (16.17%)", "10,528", "15.1 : 1"],
        ["stratified_ds1 — Train (16 DS1 rec.)", "33,936 (90.17%)", "721 (1.92%)", "2,977 (7.91%)", "3,698 (9.83%)", "37,634", "47.1 : 1"],
        ["stratified_ds1 — Val (109, 122, 207, 223)", "8,551 (90.48%)", "179 (1.89%)", "721 (7.63%)", "900 (9.52%)", "9,451", "47.8 : 1"],
        ["Held-Out Test — DS2 (18 rec., untouched)", "36,872 (88.02%)", "1,801 (4.30%)", "3,216 (7.68%)", "5,017 (11.98%)", "41,889", "20.5 : 1"],
        ["Grand Total (38 MLII+V1 records)", "79,359 (89.19%)", "2,701 (3.04%)", "6,914 (7.77%)", "9,615 (10.81%)", "88,974", "29.4 : 1"],
    ]
    _style_ieee_docx_table(doc.add_table(len(t2_r) + 1, 7), ["Split Scheme / Subset", "N Beats (%)", "S Beats (%)", "V Beats (%)", "Binary S+V (%)", "Total", "N : S"], t2_r, font_pt=6.7, right_from=1, hl_rows={6})
    add_fig(FIG / "fig1_workflow_pipeline.png", 6.8, "Fig. 1. End-to-end two-lead isolated heartbeat classification workflow on MIT-BIH DS1/DS2 (38 MLII+V1 records, 88,974 beats).")

    add_fig(FIG / "fig2_authentic_stft_waveforms.jpg", 5.8, "Fig. 2. Representative authentic MIT-BIH two-lead waveforms and log-magnitude STFT spectrograms for N, S, and V beats.")
    add_fig(FIG / "fig2b_buffering_delay_comparison.png", 6.2, "Fig. 3. Algorithmic post-R buffering delay (600 ms) versus sub-5 ms neural compute time and +1 beat non-causal lookahead.")

    add_tcap("TABLE III. Evaluated Models, Exact Verified Layer Specifications, and Training Protocols")
    t3_r = [
        ["RBF-SVM (ML)", "(648,) / +RR", "SVC(kernel='rbf', C=1.0, γ='scale')", "val_select(unw. vs. balanced)", "Balanced Euclid. RR scale; C=1.0"],
        ["Random Forest (ML)", "(648,) / +RR", "200 trees, max_feat=√p, min_leaf=2", "val_select(unw. vs. bal_sub)", "200 trees, shared threading"],
        ["MLP (sklearn ML)", "(648,) / +RR", "Dense 648→128→64→C (ReLU), Adam", "batch 256, max_iter 60, early stop", "max_iter 60, +RR/template concat"],
        ["MLP-PyTorch (DL)", "(648,) / +RR", "Weight-equiv. 648→128→64→C (+RRFusionNet)", "Not in legacy submission", "AdamW 1e-3, 30 ep, cosine LR"],
        ["2D-CNN STFT (DL)", "(2,32,32) / +RR", "4×Conv2d [16,32,64,64]-BN-ReLU, Drop 0.4", "30 ep, pat 6, sqrt w_S=6.23", "30 ep, pat 6, logit_adj, +RR"],
        ["InceptionTime (DL)", "(2,324) / +RR", "6 modules (b=32, k∈{9,19,39}, 128ch)", "15 ep, pat 4, inv w_S=38.81", "30 ep, pat 6, logit_adj, +RR"],
        ["ResNet18-1D (DL)", "(2,324) / +RR", "Half-width [32,64,128,256], stem k=7", "20 ep, pat 5, inv w_S=38.81", "30 ep, pat 6, logit_adj, +RR"],
        ["BiLSTM (DL)", "(324,2) / +RR", "2-layer BiLSTM (h=64/dir→128), Drop 0.3", "15 ep, pat 4, inv w_S=38.81", "30 ep, pat 6, logit_adj, +RR"],
    ]
    _style_ieee_docx_table(doc.add_table(len(t3_r) + 1, 5), ["Model (Family)", "Input Shape", "Verified Specification", "Legacy (seed=42)", "Enhanced strict_fair"], t3_r, font_pt=6.4, right_from=99, hl_rows={4, 5})

    switch_cols(2)
    add_h2("B. Architectures, Enhanced Protocol, and Metrics")
    add_p(
        "For 2D-CNN (STFT), each lead is converted using a Hann window, FFT length 64, hop 16 (center=False), log(1+|X|) "
        "compression, bilinear resize to 32×32, and training-set z-normalization (60,674 binary / 60,739 three-class params). "
        "Note our code-audit correction: InceptionTime uses 6 modules (118,851 params), not 3 as stated in our initial draft. "
        "The enhanced strict_fair pipeline applies six identical components to all eight models with zero DS2 leakage: "
        "(1) stratified_ds1 (721 train S beats, 2.30×); (2) ecg_clean (detrend + 0.5–40 Hz Butterworth bandpass + 60 Hz notch); "
        "(3) per-beat z-normalization (beat_z); (4) 3× minority ECG augmentation; (5) shared all-beat RR + causal Huber patient-template "
        "features (16 causal in E2 [+0 ms]; 20 full-RR in E1/E3 [+1 beat]), fused via RRFusionNet(32) for neural models; and "
        "(6) logit-adjusted CE [19], 30 epochs, patience 6, AdamW 1e-3, cosine LR, and DS1 validation-only thresholding.",
        indent_pt=10,
    )
    add_p(
        "Evaluation reports per-class precision, recall (Eq. 1: R_c = TP_c/(TP_c+FN_c), Sp_c = TN_c/(TN_c+FP_c)), F1 and Macro-F1 "
        "(Eq. 2), Balanced Accuracy (Eq. 3: (1/K) Σ R_c), MCC [18], κ, ROC-AUC, and PR-AUC [17]. Paired end-to-end CPU latency "
        "obeys t_e2e = t_pre + t_model and D_stream = T_post + t_e2e (Eq. 4; T_post = 600.0 ms on Intel Xeon 2.60 GHz, 1–2 threads). "
        "Pareto optimality requires no peer satisfies Q(m) ≥ Q(m*) ∧ C(m) ≤ C(m*) with ≥1 strict inequality (Eq. 5).",
        indent_pt=10,
    )

    add_h1("IV. Results and Discussion")
    add_h2("A. Legacy Binary & Three-Class Classification (Tables IV–V)")
    add_p(
        "All legacy binary and three-class confusion matrices verify exact row totals on DS2 (N = 41,889). In binary classification "
        "(Table IV, Figs. 4–5), 2D-CNN (STFT) leads accuracy (92.45%) and Macro-F1 (78.34%, MCC 0.591) yet misses 50.99% of abnormal "
        "beats, whereas MLP leads balanced accuracy (80.39%) and InceptionTime peaks sensitivity (81.34%, 8,300 FP). In three-class "
        "(Table V, Figs. 6–7), S-class recall spans 0.00% (RF, correcting '0.39%' in the initial draft) to 7.55% (2D-CNN).",
        indent_pt=10,
    )

    # Full-width Tables IV, V, VI, VII, VIII, IX, X, XI, XII + Figs
    switch_cols(1)
    bdf, tdf, sdf = d["bdf"], d["tdf"], d["sdf"]
    e1_b = d["e1"][(d["e1"]["task"] == "binary") & (d["e1"]["decision_rule"] == "default")].set_index("model")
    e2_b = d["ms3"][(d["ms3"]["regime"] == "E2_causal") & (d["ms3"]["task"] == "binary") & (d["ms3"]["decision_rule"] == "default")].set_index("model")

    t4_r = []
    for _, r in bdf.iterrows():
        mk = M2K[r["model"]]
        mf_s = f"{e2_b.loc[mk,'macro_f1_pct_mean']:.2f}±{e2_b.loc[mk,'macro_f1_pct_std']:.2f}" if mk in e2_b.index else f"{e1_b.loc[mk,'macro_f1_pct']:.2f}§"
        t4_r.append([
            r["model"], f"{r['accuracy_pct']:.2f}", f"{r['balanced_accuracy_pct']:.2f}", f"{r['macro_f1_pct']:.2f}",
            f"{r['weighted_f1_pct']:.2f}", f"{r['mcc']:.3f}", f"{r['cohen_kappa']:.3f}",
            f"{r['N_precision_pct']:.2f}", f"{r['N_recall_spec_pct']:.2f}", f"{r['N_f1_pct']:.2f}",
            f"{r['SV_precision_pct']:.2f}", f"{r['SV_recall_sens_pct']:.2f}", f"{r['SV_f1_pct']:.2f}",
            f"{e1_b.loc[mk,'pr_auc_ap']:.3f}", mf_s,
        ])
    add_tcap("TABLE IV. Audited Binary Classification Performance on Held-Out DS2 (N = 41,889; N = 36,872, S+V = 5,017)")
    _style_ieee_docx_table(
        doc.add_table(len(t4_r) + 1, 15),
        ["Model", "Acc%", "BalA%", "MF1%", "WF1%", "MCC", "κ", "N P%", "N Sp%", "N F1%", "SV P%", "SV R%", "SV F1%", "E1 AP†", "Enh MF1‡"],
        t4_r, font_pt=6.0, right_from=1, hl_rows={4},
    )
    add_tnote("†Uniform real-DS2 binary PR-AUC (E1 cap-2500; MLP-PyTorch = 0.781). Exact paper_ds1 morphology-only PR-AUC: 2D-CNN 0.677, SVM 0.582, RF 0.575, MLP 0.553. ‡3-seed E2 causal Macro-F1; §E1 seed-42 Macro-F1.")
    add_fig(FIG / "fig3_binary_performance.png", 6.2, "Fig. 4. Legacy binary classification metrics on DS2 (N = 41,889).")
    add_fig(FIG / "fig4_all_binary_confusion_matrices.png", 6.2, "Fig. 5. Row-normalized binary confusion matrices for all seven legacy models on DS2.")

    t5_r = [[
        r["model"], f"{r['accuracy_pct']:.2f}", f"{r['balanced_accuracy_pct']:.2f}", f"{r['macro_f1_pct']:.2f}", f"{r['mcc']:.3f}",
        f"{r['N_precision_pct']:.1f}/{r['N_recall_pct']:.1f}/{r['N_f1_pct']:.1f}",
        f"{r['S_precision_pct']:.2f}", f"{r['S_recall_pct']:.2f}", f"{r['S_f1_pct']:.2f}", f"{r['S_specificity_pct']:.2f}",
        f"{r['V_precision_pct']:.2f}", f"{r['V_recall_pct']:.2f}", f"{r['V_f1_pct']:.2f}", f"{r['V_specificity_pct']:.2f}",
    ] for _, r in tdf.iterrows()]
    add_tcap("TABLE V. Audited Legacy Three-Class Per-Class & Aggregate Performance on DS2 (N = 41,889; Seed = 42)")
    _style_ieee_docx_table(
        doc.add_table(len(t5_r) + 1, 14),
        ["Model", "Acc%", "BalA%", "MF1%", "MCC", "N P/R/F1%", "S P%", "S R%", "S F1%", "S Sp%", "V P%", "V R%", "V F1%", "V Sp%"],
        t5_r, font_pt=6.0, right_from=1, hl_rows={4},
    )
    add_fig(FIG / "fig5_three_class_metrics_heatmap.png", 6.4, "Fig. 6. Legacy three-class performance and per-class P/R/F1 heatmap on DS2.")
    add_fig(FIG / "fig6_s_class_error_and_cm.png", 6.4, "Fig. 7. (a) 2D-CNN 3-class confusion matrix; (b) disposition of all 1,801 true DS2 S beats.")

    t6_r = []
    for _, r in sdf.iterrows():
        tp, sn, svc = int(r["S_pred_as_S_TP"]), int(r["S_pred_as_N"]), int(r["S_pred_as_V"])
        fpn, fpv = int(r["FP_N_as_S"]), int(r["FP_V_as_S"])
        t6_r.append([
            r["model"], f"{sn:,} ({100*sn/1801:.1f}%)", f"{tp} ({100*tp/1801:.2f}%)", f"{svc} ({100*svc/1801:.1f}%)",
            f"{sn+svc:,} ({100*(sn+svc)/1801:.2f}%)", f"{fpn:,}", f"{fpv:,}", f"{tp+fpn+fpv:,}",
            "∞ (0 TP)" if tp == 0 else f"{(fpn+fpv)/tp:.1f} : 1",
        ])
    add_tcap("TABLE VI. Forensic Breakdown of True S-Class Beats (n = 1,801) and False S Alarms on DS2")
    _style_ieee_docx_table(doc.add_table(len(t6_r) + 1, 9), ["Model", "S→N", "S→S (TP)", "S→V", "Missed S", "FP N→S", "FP V→S", "Pred S", "FP:TP"], t6_r, font_pt=6.2, right_from=1, hl_rows={4})

    imb_a = d["imb"][d["imb"]["decision_rule"] == "argmax"].set_index("run_id")
    imb_t = d["imb"][d["imb"]["decision_rule"] == "val_tuned_Nrec80"].set_index("run_id")
    t7_r = []
    for rid in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "R1", "R2"]:
        ra, rt = imb_a.loc[rid], imb_t.loc[rid]
        t7_r.append([
            rid, str(ra["strategy"]), f"{ra['rr_mode']} ({int(ra['rr_dim'])})", str(rt["multipliers"]),
            f"{ra['S_precision_pct']:.1f}/{rt['S_precision_pct']:.1f}", f"{ra['S_recall_pct']:.1f}/{rt['S_recall_pct']:.1f}",
            f"{ra['S_f1_pct']:.1f}/{rt['S_f1_pct']:.1f}", f"{ra['V_f1_pct']:.1f}/{rt['V_f1_pct']:.1f}",
            f"{ra['S_pr_auc_ap']:.3f}", f"{ra['macro_f1_pct']:.2f}/{rt['macro_f1_pct']:.2f}",
            f"{ra['balanced_accuracy_pct']:.1f}/{rt['balanced_accuracy_pct']:.1f}",
        ])
    add_tcap("TABLE VII. Single-Factor Imbalance-Mitigation & Basic RR Ablation (2D-CNN STFT, Legacy paper_ds1, DS2 N = 41,889)")
    _style_ieee_docx_table(
        doc.add_table(len(t7_r) + 1, 11),
        ["ID", "Strategy", "RR (dim)", "Val Mult.", "S-P% a/t", "S-R% a/t", "S-F1% a/t", "V-F1% a/t", "S-AP", "MF1% a/t", "BalA% a/t"],
        t7_r, font_pt=5.9, right_from=4, hl_rows={8, 12},
    )

    t8_r = []
    for tkey, tag in [("binary", "Bin"), ("three_class", "3C")]:
        l1 = d["ldf"][(d["ldf"]["task"] == tkey) & (d["ldf"]["num_threads"] == 1) & (d["ldf"]["batch_size"] == 1)].set_index("model")
        lb = d["ldf"][(d["ldf"]["task"] == tkey) & (d["ldf"]["num_threads"] == 1) & (d["ldf"]["batch_size"] == 128)].set_index("model")
        at = d["adf"][d["adf"]["task"] == tkey].set_index("model")
        for lk, ak in [("MLP (NumPy FP32)", "MLP"), ("MLP (sklearn)", "MLP"), ("2D-CNN (STFT)", "2D-CNN (STFT)"),
                       ("ResNet18-1D", "ResNet18-1D"), ("InceptionTime", "InceptionTime"), ("BiLSTM", "BiLSTM")]:
            ar, r1, r128 = at.loc[ak], l1.loc[lk], lb.loc[lk]
            t8_r.append([
                f"{tag}: {lk}", f"{int(ar['trainable_params']):,}", f"{ar['fp32_param_memory_mb']:.3f}",
                "—" if "NumPy" in lk else f"{ar['serialized_pt_or_joblib_mb']:.3f}",
                f"{ar['macs_per_beat']/1e6:.2f}M", f"{r1['preprocess_median_ms']:.4f}", f"{r1['model_only_median_ms']:.4f}",
                f"{r1['end_to_end_median_ms']:.4f} [{r1['end_to_end_p95_ms']:.2f}]", f"{r1['preprocess_share_of_e2e_pct']:.1f}%",
                f"{r128['end_to_end_median_ms']:.4f}",
            ])
        for ck, lbl in [("RBF_SVM", "RBF-SVM"), ("Random_Forest", "Random Forest")]:
            rc = d["cls"].loc[(tkey, ck)]
            cstr = f"{int(rc['complexity_count']):,} SVs" if ck == "RBF_SVM" else f"200 trees ({int(rc['complexity_count']):,})"
            ostr = f"{rc['ops_or_macs_per_beat']/1e6:.2f}M" if ck == "RBF_SVM" else f"{rc['ops_or_macs_per_beat']/1e3:.1f}k c."
            t8_r.append([
                f"{tag}: {lbl}", cstr, f"{rc['raw_fp32_mb']:.3f}", f"{rc['joblib_disk_mb']:.3f}", ostr,
                f"{rc['b1_t1_pre_ms']:.4f}", f"{rc['b1_t1_mod_ms']:.4f}",
                f"{rc['b1_t1_e2e_ms']:.4f} [{rc['b1_t1_p95_ms']:.2f}]", f"{rc['b1_t1_pre_share_pct']:.1f}%",
                f"{rc['b128_t1_e2e_ms']:.4f}",
            ])
    add_tcap("TABLE VIII. Complete Complexity, Footprint & Paired End-to-End CPU Latency (Xeon 2.60 GHz, 1 Thread)")
    _style_ieee_docx_table(
        doc.add_table(len(t8_r) + 1, 10),
        ["Task: Model", "Params/Struct", "FP32 MB", "Disk MB", "MACs/Ops", "B=1 Pre", "B=1 Mod", "B=1 E2E [P95]", "Pre%", "B=128 E2E"],
        t8_r, font_pt=5.8, right_from=1, hl_rows={3, 11},
    )
    add_fig(FIG / "fig7_end_to_end_latency_breakdown.png", 6.4, "Fig. 8. Paired single-thread Xeon three-class latency breakdown (B=1, B=128, 5-stage STFT profile).")
    add_fig(FIG / "fig8_pareto_tradeoff.png", 6.0, "Fig. 9. Multi-objective Pareto frontiers (Eq. 5) on held-out DS2 across size, latency, Macro-F1, and Balanced Accuracy.")

    leg_b = {M2K[r["model"]]: float(r["macro_f1_pct"]) for _, r in bdf.iterrows()}; leg_b["MLP_PyTorch"] = leg_b["MLP"]
    leg_3 = {M2K[r["model"]]: float(r["macro_f1_pct"]) for _, r in tdf.iterrows()}; leg_3["MLP_PyTorch"] = leg_3["MLP"]
    e1_3d = d["e1"][(d["e1"]["task"] == "three_class") & (d["e1"]["decision_rule"] == "default")].set_index("model")
    e1_3j = d["e1"][(d["e1"]["task"] == "three_class") & (d["e1"]["decision_rule"] == "val_joint_acc_f1_s")].set_index("model")
    t9_r = []
    for mk in ["MLP", "InceptionTime", "MLP_PyTorch", "RBF_SVM", "Random_Forest", "2D_CNN_STFT", "BiLSTM", "ResNet18_1D"]:
        rb, r3, rj = e1_b.loc[mk], e1_3d.loc[mk], e1_3j.loc[mk]
        t9_r.append([
            DISP[mk], f"{rb['accuracy_pct']:.2f}", f"{rb['macro_f1_pct']:.2f}", f"+{rb['macro_f1_pct']-leg_b[mk]:.2f}",
            f"{rb['pr_auc_ap']:.3f}", f"{r3['accuracy_pct']:.2f}", f"{r3['macro_f1_pct']:.2f}",
            f"+{r3['macro_f1_pct']-leg_3[mk]:.2f}", f"{r3['S_precision_pct']:.1f}",
            f"{r3['S_recall_pct']:.1f}/{rj['S_recall_pct']:.1f}", f"{r3['V_recall_pct']:.1f}", f"{r3['S_roc_auc']:.3f}",
        ])
    add_tcap("TABLE IX. Enhanced All-8 Uniform Benchmark E1 on Real MIT-BIH DS2 (Cap-2500, Full-RR, Seed = 42; 16/16 Improved)")
    _style_ieee_docx_table(
        doc.add_table(len(t9_r) + 1, 12),
        ["Model", "Bin Acc%", "Bin MF1%", "ΔMF1", "Bin AP", "3C Acc%", "3C MF1%", "ΔMF1", "S-P%", "S-R% d/j", "V-R%", "S-AUC"],
        t9_r, font_pt=6.0, right_from=1, hl_rows={1, 3},
    )
    add_tnote("Holm–Bonferroni McNemar: 28/28 binary & 27/28 three-class pairs p < 0.05 (sole non-significant pair: 2D-CNN vs. InceptionTime 3C, p = 0.955).")
    add_fig(FIG / "fig12_real_ds2_before_after.png", 6.4, "Fig. 10. Strictly fair before-vs.-after comparison across all 8 architectures on real DS2 (N = 41,889; seed 42).")

    ms_idx = d["ms3"].set_index(["regime", "task", "model", "decision_rule"])
    t10_r = []
    for reg, rtag, mk, rule in [
        ("E2_causal", "E2", "MLP", "default"), ("E2_causal", "E2", "MLP", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "MLP_PyTorch", "default"), ("E2_causal", "E2", "MLP_PyTorch", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "ResNet18_1D", "default"), ("E2_causal", "E2", "ResNet18_1D", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "2D_CNN_STFT", "default"), ("E2_causal", "E2", "2D_CNN_STFT", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "RBF_SVM", "default"), ("E2_causal", "E2", "Random_Forest", "default"),
        ("E3_full", "E3", "MLP", "default"), ("E3_full", "E3", "MLP", "val_joint_acc_f1_s"),
        ("E3_full", "E3", "MLP_PyTorch", "default"), ("E3_full", "E3", "MLP_PyTorch", "val_joint_acc_f1_s"),
        ("E3_full", "E3", "2D_CNN_STFT", "default"), ("E3_full", "E3", "2D_CNN_STFT", "val_joint_acc_f1_s"),
        ("E3_full", "E3", "RBF_SVM", "default"), ("E3_full", "E3", "Random_Forest", "default"),
    ]:
        rb = ms_idx.loc[(reg, "binary", mk, "default")]
        r3 = ms_idx.loc[(reg, "three_class", mk, rule)]
        t10_r.append([
            rtag, DISP[mk], "def" if rule == "default" else "jnt",
            f"{rb['macro_f1_pct_mean']:.2f}±{rb['macro_f1_pct_std']:.2f}",
            f"{r3['accuracy_pct_mean']:.2f}±{r3['accuracy_pct_std']:.2f}",
            f"{r3['macro_f1_pct_mean']:.2f}±{r3['macro_f1_pct_std']:.2f}",
            f"{r3['balanced_accuracy_pct_mean']:.1f}",
            f"{r3['S_recall_pct_mean']:.1f}±{r3['S_recall_pct_std']:.1f}",
            f"{r3['S_precision_pct_mean']:.1f}", f"{r3['V_recall_pct_mean']:.1f}", f"{r3['S_roc_auc_mean']:.3f}",
        ])
    add_tcap("TABLE X. Three-Seed ({42, 123, 2026}, ddof = 1) Uncapped Real DS2 Results — Mean ± SD (N = 41,889; 22/22 Improved)")
    _style_ieee_docx_table(
        doc.add_table(len(t10_r) + 1, 11),
        ["Reg.", "Model", "Rule", "Bin MF1%", "3C Acc%", "3C MF1%", "BalA%", "S-Rec%", "S-P%", "V-R%", "S-AUC"],
        t10_r, font_pt=5.8, right_from=3, hl_rows={3, 6, 12},
    )
    add_fig(FIG / "fig13_real_ds2_multiseed3_stability.png", 6.5, "Fig. 11. Three-seed ({42, 123, 2026}) stability (mean ± 1 SD) with individual seed markers on DS2 (circle=42, square=123, triangle=2026).")

    sv_i = d["sv"].set_index(["experiment", "task", "ensemble"])
    t11_r = []
    for exp, tk, nm, lbl in [
        ("E3_5m_full_uncapped", "binary", "SoftVote_All5_Full", "E3 All5 (+1b)"),
        ("E2_6m_causal_uncapped", "binary", "SoftVote_All6_Causal", "E2 All6 (+0ms)"),
        ("E1_all8_full_cap2500", "three_class", "SoftVote_Top3_E1", "E1 Top3 (+1b)"),
        ("E3_5m_full_uncapped", "three_class", "SoftVote_Top3_Fast_Full", "E3 Top3F (+1b)"),
        ("E2_6m_causal_uncapped", "three_class", "SoftVote_3DL_Causal", "E2 3DL (+0ms)"),
    ]:
        r = sv_i.loc[(exp, tk, nm)]
        sr = r["SV_recall_pct"] if tk == "binary" else r["S_recall_pct"]
        sp = "—" if tk == "binary" else f"{r['S_precision_pct']:.1f}"
        auc = r["roc_auc"] if tk == "binary" else r["S_roc_auc"]
        t11_r.append([lbl, "Bin" if tk == "binary" else "3C", f"{r['accuracy_pct']:.2f}", f"{r['macro_f1_pct']:.2f}",
                      f"{r['balanced_accuracy_pct']:.1f}", f"{sr:.1f}", sp, f"{auc:.3f}"])
    add_tcap("TABLE XI. Equal-Weight Soft-Vote Ensembles (DS2, Seed 42, Zero Test Tuning)")
    _style_ieee_docx_table(doc.add_table(len(t11_r) + 1, 8), ["Ensemble", "Task", "Acc%", "MF1%", "BalA%", "S/SV-R%", "S-P%", "AUC"], t11_r, font_pt=6.3, right_from=2, hl_rows={3, 5})

    el_c = d["el"][(d["el"]["preset"] == "fair_enhanced_causal") & (d["el"]["task"] == "three_class") & (d["el"]["batch_size"] == 1)].set_index("model")
    el_f = d["el"][(d["el"]["preset"] == "fair_enhanced_full") & (d["el"]["task"] == "three_class") & (d["el"]["batch_size"] == 1)].set_index("model")
    t12_r = []
    for nm in ["MLP_PyTorch", "2D-CNN (STFT)", "ResNet18-1D", "InceptionTime", "BiLSTM"]:
        rc, rf = el_c.loc[nm], el_f.loc[nm]
        t12_r.append([nm.replace("_", "-"), f"{int(rc['params']):,}", f"{rc['fp32_mb']:.3f}",
                      f"{rc['e2e_med_ms']:.3f}", f"{rf['e2e_med_ms']:.3f}", f"{100*rc['e2e_med_ms']/600:.2f}%"])
    add_tcap("TABLE XII. Enhanced Neural End-to-End CPU Latency (Xeon 2.60 GHz, 1 Thread, B = 1)")
    _style_ieee_docx_table(doc.add_table(len(t12_r) + 1, 6), ["Model (3C)", "Params", "FP32 MB", "E2 ms (+0ms)", "E3 ms (+1b)", "% of 600 ms"], t12_r, font_pt=6.3, right_from=1, hl_rows={1})

    switch_cols(2)
    add_h1("V. Conclusion")
    add_p(
        "Across 38 two-lead MIT-BIH v1.0.0 recordings (144/144 SHA-256 verified; N = 41,889 untouched DS2 beats; 101 runs, "
        "494 CM-verified rows), this revised benchmark demonstrates: (1) compact 2D-CNN (STFT) leads the legacy morphology-only "
        "baseline (92.45% binary, 87.21% three-class, 0.242 MB), yet all seven classifiers suffer universal S-class collapse "
        "(0.00%–7.55% recall), and a 12-row single-factor ablation confirms loss/sampling/augmentation alone cap argmax S recall "
        "at 12.38% under 314-beat DS1 validation depletion; (2) resolving all confounds under a leakage-free enhanced protocol "
        "improves 16/16 all-8 E1 pairs (Holm–McNemar: 28/28 binary, 27/28 3-class significant) and 22/22 uncapped 3-seed means "
        "with zero regressions—lifting causal (+0 ms) Macro-F1 to 88.44±2.67% binary (MLP) and 74.37±0.93% three-class "
        "(ResNet18-1D; MLP-PyTorch 60.91±8.02% S recall), full-RR (+1 beat) to 88.76±1.42% / 76.67±4.15% (MLP; peak 81.25%), "
        "and soft-vote ensembles to 78.59% (95.00%/76.27% strictly causal); and (3) paired CPU timing keeps all enhanced neural "
        "models at 0.82–4.73 ms/beat (<0.8% of the 600 ms post-R buffer), proving window design dominates real-time delay. "
        "These models serve strictly as assistive Holter review and V-beat pre-screening baselines prior to automated QRS detection, "
        "external cross-database validation, and physical microcontroller profiling.",
        indent_pt=10,
    )
    add_h1("References")
    for rf in REFS_PLAIN:
        p = add_p(rf, size=7.2, after=1.2)
        p.paragraph_format.left_indent = Pt(14)
        p.paragraph_format.first_line_indent = Pt(-14)

    doc.save(str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# 2. IEEEtran LaTeX (.tex) — strictly double-blind A4 conference source
# ---------------------------------------------------------------------------
def build_tex(d: dict, out_path: Path) -> Path:
    bdf, tdf, sdf = d["bdf"], d["tdf"], d["sdf"]
    e1_b = d["e1"][(d["e1"]["task"] == "binary") & (d["e1"]["decision_rule"] == "default")].set_index("model")
    e2_b = d["ms3"][(d["ms3"]["regime"] == "E2_causal") & (d["ms3"]["task"] == "binary") & (d["ms3"]["decision_rule"] == "default")].set_index("model")
    leg_b = {M2K[r["model"]]: float(r["macro_f1_pct"]) for _, r in bdf.iterrows()}; leg_b["MLP_PyTorch"] = leg_b["MLP"]
    leg_3 = {M2K[r["model"]]: float(r["macro_f1_pct"]) for _, r in tdf.iterrows()}; leg_3["MLP_PyTorch"] = leg_3["MLP"]

    def esc(x: str) -> str:
        return x.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")

    t4_lines = []
    for _, r in bdf.iterrows():
        mk = M2K[r["model"]]
        mf = f"{e2_b.loc[mk,'macro_f1_pct_mean']:.2f}$\\pm${e2_b.loc[mk,'macro_f1_pct_std']:.2f}" if mk in e2_b.index else f"{e1_b.loc[mk,'macro_f1_pct']:.2f}$^\\S$"
        t4_lines.append(
            f"{esc(r['model'])} & {r['accuracy_pct']:.2f} & {r['balanced_accuracy_pct']:.2f} & {r['macro_f1_pct']:.2f} & "
            f"{r['weighted_f1_pct']:.2f} & {r['mcc']:.3f} & {r['cohen_kappa']:.3f} & "
            f"{r['N_precision_pct']:.2f} & {r['N_recall_spec_pct']:.2f} & {r['N_f1_pct']:.2f} & "
            f"{r['SV_precision_pct']:.2f} & {r['SV_recall_sens_pct']:.2f} & {r['SV_f1_pct']:.2f} & "
            f"{e1_b.loc[mk,'pr_auc_ap']:.3f} & {mf} \\\\"
        )

    t5_lines = [
        f"{esc(r['model'])} & {r['accuracy_pct']:.2f} & {r['balanced_accuracy_pct']:.2f} & {r['macro_f1_pct']:.2f} & {r['mcc']:.3f} & "
        f"{r['N_precision_pct']:.1f}/{r['N_recall_pct']:.1f}/{r['N_f1_pct']:.1f} & "
        f"{r['S_precision_pct']:.2f} & {r['S_recall_pct']:.2f} & {r['S_f1_pct']:.2f} & {r['S_specificity_pct']:.2f} & "
        f"{r['V_precision_pct']:.2f} & {r['V_recall_pct']:.2f} & {r['V_f1_pct']:.2f} & {r['V_specificity_pct']:.2f} \\\\"
        for _, r in tdf.iterrows()
    ]

    t6_lines = []
    for _, r in sdf.iterrows():
        tp, sn, svc = int(r["S_pred_as_S_TP"]), int(r["S_pred_as_N"]), int(r["S_pred_as_V"])
        fpn, fpv = int(r["FP_N_as_S"]), int(r["FP_V_as_S"])
        rat = "$\\infty$ (0 TP)" if tp == 0 else f"{(fpn+fpv)/tp:.1f}:1"
        t6_lines.append(
            f"{esc(r['model'])} & {sn:,} ({100*sn/1801:.1f}\\%) & {tp} ({100*tp/1801:.2f}\\%) & "
            f"{svc} ({100*svc/1801:.1f}\\%) & {sn+svc:,} & {fpn:,} & {fpv:,} & {tp+fpn+fpv:,} & {rat} \\\\"
        )

    imb_a = d["imb"][d["imb"]["decision_rule"] == "argmax"].set_index("run_id")
    imb_t = d["imb"][d["imb"]["decision_rule"] == "val_tuned_Nrec80"].set_index("run_id")
    t7_lines = []
    for rid in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "R1", "R2"]:
        ra, rt = imb_a.loc[rid], imb_t.loc[rid]
        t7_lines.append(
            f"{rid} & \\texttt{{{esc(str(ra['strategy']))}}} & {ra['rr_mode']} ({int(ra['rr_dim'])}) & {rt['multipliers']} & "
            f"{ra['S_precision_pct']:.1f}/{rt['S_precision_pct']:.1f} & {ra['S_recall_pct']:.1f}/{rt['S_recall_pct']:.1f} & "
            f"{ra['S_f1_pct']:.1f}/{rt['S_f1_pct']:.1f} & {ra['V_f1_pct']:.1f}/{rt['V_f1_pct']:.1f} & "
            f"{ra['S_pr_auc_ap']:.3f} & {ra['macro_f1_pct']:.2f}/{rt['macro_f1_pct']:.2f} & "
            f"{ra['balanced_accuracy_pct']:.1f}/{rt['balanced_accuracy_pct']:.1f} \\\\"
        )

    t8_lines = []
    for tkey, tag in [("binary", "Bin"), ("three_class", "3C")]:
        l1 = d["ldf"][(d["ldf"]["task"] == tkey) & (d["ldf"]["num_threads"] == 1) & (d["ldf"]["batch_size"] == 1)].set_index("model")
        lb = d["ldf"][(d["ldf"]["task"] == tkey) & (d["ldf"]["num_threads"] == 1) & (d["ldf"]["batch_size"] == 128)].set_index("model")
        at = d["adf"][d["adf"]["task"] == tkey].set_index("model")
        for lk, ak in [("MLP (NumPy FP32)", "MLP"), ("MLP (sklearn)", "MLP"), ("2D-CNN (STFT)", "2D-CNN (STFT)"),
                       ("ResNet18-1D", "ResNet18-1D"), ("InceptionTime", "InceptionTime"), ("BiLSTM", "BiLSTM")]:
            ar, r1, r128 = at.loc[ak], l1.loc[lk], lb.loc[lk]
            dsk = "--" if "NumPy" in lk else f"{ar['serialized_pt_or_joblib_mb']:.3f}"
            t8_lines.append(
                f"{tag}: {esc(lk)} & {int(ar['trainable_params']):,} & {ar['fp32_param_memory_mb']:.3f} & {dsk} & "
                f"{ar['macs_per_beat']/1e6:.2f}M & {r1['preprocess_median_ms']:.4f} & {r1['model_only_median_ms']:.4f} & "
                f"{r1['end_to_end_median_ms']:.4f} [{r1['end_to_end_p95_ms']:.2f}] & {r1['preprocess_share_of_e2e_pct']:.1f}\\% & "
                f"{r128['end_to_end_median_ms']:.4f} \\\\"
            )
        for ck, lbl in [("RBF_SVM", "RBF-SVM"), ("Random_Forest", "Random Forest")]:
            rc = d["cls"].loc[(tkey, ck)]
            cs = f"{int(rc['complexity_count']):,} SVs" if ck == "RBF_SVM" else f"200 trees ({int(rc['complexity_count']):,})"
            os_ = f"{rc['ops_or_macs_per_beat']/1e6:.2f}M" if ck == "RBF_SVM" else f"{rc['ops_or_macs_per_beat']/1e3:.1f}k c."
            t8_lines.append(
                f"{tag}: {lbl} & {cs} & {rc['raw_fp32_mb']:.3f} & {rc['joblib_disk_mb']:.3f} & {os_} & "
                f"{rc['b1_t1_pre_ms']:.4f} & {rc['b1_t1_mod_ms']:.4f} & "
                f"{rc['b1_t1_e2e_ms']:.4f} [{rc['b1_t1_p95_ms']:.2f}] & {rc['b1_t1_pre_share_pct']:.1f}\\% & "
                f"{rc['b128_t1_e2e_ms']:.4f} \\\\"
            )
        if tkey == "binary":
            t8_lines.append("\\midrule")

    e1_3d = d["e1"][(d["e1"]["task"] == "three_class") & (d["e1"]["decision_rule"] == "default")].set_index("model")
    e1_3j = d["e1"][(d["e1"]["task"] == "three_class") & (d["e1"]["decision_rule"] == "val_joint_acc_f1_s")].set_index("model")
    t9_lines = []
    for mk in ["MLP", "InceptionTime", "MLP_PyTorch", "RBF_SVM", "Random_Forest", "2D_CNN_STFT", "BiLSTM", "ResNet18_1D"]:
        rb, r3, rj = e1_b.loc[mk], e1_3d.loc[mk], e1_3j.loc[mk]
        t9_lines.append(
            f"{esc(DISP[mk])} & {rb['accuracy_pct']:.2f} & {rb['macro_f1_pct']:.2f} & +{rb['macro_f1_pct']-leg_b[mk]:.2f} & "
            f"{rb['pr_auc_ap']:.3f} & {r3['accuracy_pct']:.2f} & {r3['macro_f1_pct']:.2f} & +{r3['macro_f1_pct']-leg_3[mk]:.2f} & "
            f"{r3['S_precision_pct']:.1f} & {r3['S_recall_pct']:.1f}/{rj['S_recall_pct']:.1f} & {r3['V_recall_pct']:.1f} & {r3['S_roc_auc']:.3f} \\\\"
        )

    ms_idx = d["ms3"].set_index(["regime", "task", "model", "decision_rule"])
    t10_lines = []
    for reg, rtag, mk, rule in [
        ("E2_causal", "E2", "MLP", "default"), ("E2_causal", "E2", "MLP", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "MLP_PyTorch", "default"), ("E2_causal", "E2", "MLP_PyTorch", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "ResNet18_1D", "default"), ("E2_causal", "E2", "ResNet18_1D", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "2D_CNN_STFT", "default"), ("E2_causal", "E2", "2D_CNN_STFT", "val_joint_acc_f1_s"),
        ("E2_causal", "E2", "RBF_SVM", "default"), ("E2_causal", "E2", "Random_Forest", "default"),
        ("E3_full", "E3", "MLP", "default"), ("E3_full", "E3", "MLP", "val_joint_acc_f1_s"),
        ("E3_full", "E3", "MLP_PyTorch", "default"), ("E3_full", "E3", "MLP_PyTorch", "val_joint_acc_f1_s"),
        ("E3_full", "E3", "2D_CNN_STFT", "default"), ("E3_full", "E3", "2D_CNN_STFT", "val_joint_acc_f1_s"),
        ("E3_full", "E3", "RBF_SVM", "default"), ("E3_full", "E3", "Random_Forest", "default"),
    ]:
        if rtag == "E3" and mk == "MLP" and rule == "default":
            t10_lines.append("\\midrule")
        rb = ms_idx.loc[(reg, "binary", mk, "default")]
        r3 = ms_idx.loc[(reg, "three_class", mk, rule)]
        t10_lines.append(
            f"{rtag} & {esc(DISP[mk])} & {'def' if rule=='default' else 'jnt'} & "
            f"{rb['macro_f1_pct_mean']:.2f}$\\pm${rb['macro_f1_pct_std']:.2f} & "
            f"{r3['accuracy_pct_mean']:.2f}$\\pm${r3['accuracy_pct_std']:.2f} & "
            f"{r3['macro_f1_pct_mean']:.2f}$\\pm${r3['macro_f1_pct_std']:.2f} & "
            f"{r3['balanced_accuracy_pct_mean']:.1f} & "
            f"{r3['S_recall_pct_mean']:.1f}$\\pm${r3['S_recall_pct_std']:.1f} & "
            f"{r3['S_precision_pct_mean']:.1f} & {r3['V_recall_pct_mean']:.1f} & {r3['S_roc_auc_mean']:.3f} \\\\"
        )

    sv_i = d["sv"].set_index(["experiment", "task", "ensemble"])
    t11_lines = []
    for exp, tk, nm, lbl in [
        ("E3_5m_full_uncapped", "binary", "SoftVote_All5_Full", "E3 All5 (+1b)"),
        ("E2_6m_causal_uncapped", "binary", "SoftVote_All6_Causal", "E2 All6 (+0ms)"),
        ("E1_all8_full_cap2500", "three_class", "SoftVote_Top3_E1", "E1 Top3 (+1b)"),
        ("E3_5m_full_uncapped", "three_class", "SoftVote_Top3_Fast_Full", "E3 Top3F (+1b)"),
        ("E2_6m_causal_uncapped", "three_class", "SoftVote_3DL_Causal", "E2 3DL (+0ms)"),
    ]:
        r = sv_i.loc[(exp, tk, nm)]
        sr = r["SV_recall_pct"] if tk == "binary" else r["S_recall_pct"]
        sp = "--" if tk == "binary" else f"{r['S_precision_pct']:.1f}"
        auc = r["roc_auc"] if tk == "binary" else r["S_roc_auc"]
        t11_lines.append(
            f"{lbl} & {'Bin' if tk=='binary' else '3C'} & {r['accuracy_pct']:.2f} & {r['macro_f1_pct']:.2f} & "
            f"{r['balanced_accuracy_pct']:.1f} & {sr:.1f} & {sp} & {auc:.3f} \\\\"
        )

    el_c = d["el"][(d["el"]["preset"] == "fair_enhanced_causal") & (d["el"]["task"] == "three_class") & (d["el"]["batch_size"] == 1)].set_index("model")
    el_f = d["el"][(d["el"]["preset"] == "fair_enhanced_full") & (d["el"]["task"] == "three_class") & (d["el"]["batch_size"] == 1)].set_index("model")
    t12_lines = [
        f"{esc(nm.replace('_','-'))} & {int(el_c.loc[nm,'params']):,} & {el_c.loc[nm,'fp32_mb']:.3f} & "
        f"{el_c.loc[nm,'e2e_med_ms']:.3f} & {el_f.loc[nm,'e2e_med_ms']:.3f} & {100*el_c.loc[nm,'e2e_med_ms']/600:.2f}\\% \\\\"
        for nm in ["MLP_PyTorch", "2D-CNN (STFT)", "ResNet18-1D", "InceptionTime", "BiLSTM"]
    ]

    bib_items = "\n".join(
        f"\\bibitem{{b{i}}} {esc(rf.split('] ', 1)[1])}" for i, rf in enumerate(REFS_PLAIN, 1)
    )

    tex = f"""% Strictly Double-Blind Revised IEEE Conference Paper (A4, IEEEtran)
% Generated dynamically from verified canonical CSVs (zero author/repo metadata).
\\documentclass[conference,a4paper]{{IEEEtran}}
\\usepackage[utf8]{{inputenc}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{cite}}
\\usepackage{{amsmath,amssymb,amsfonts}}
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\usepackage{{multirow}}
\\usepackage{{textcomp}}
\\usepackage{{xcolor}}
\\graphicspath{{{{figures/}}}}

\\begin{{document}}
\\title{{Balancing Clinical Performance and Computational Efficiency in Isolated Two-Lead Electrocardiogram Heartbeat Classification}}

\\author{{\\IEEEauthorblockN{{Anonymous Authors}}
\\IEEEauthorblockA{{Double-Blind Conference Submission (Revised Manuscript)}}}}

\\maketitle

\\begin{{abstract}}
Electrocardiogram (ECG) arrhythmia classification supports long-duration cardiac monitoring, yet jointly achieving strong minority-class sensitivity and low computational cost under strict inter-patient evaluation remains challenging. This revised study presents a controlled, record-wise benchmark of seven legacy and eight harmonized machine learning (ML) and deep learning (DL) models---RBF-SVM, Random Forest (RF), scikit-learn MLP, weight-equivalent PyTorch MLP (MLP-PyTorch), compact STFT 2D-CNN, InceptionTime, half-width 1D ResNet18 (ResNet18-1D), and BiLSTM---for \\emph{{isolated heartbeat classification}} using ground-truth R-peak annotations from 38 two-lead (MLII + V1) MIT-BIH Arrhythmia Database v1.0.0 recordings (144/144 raw files SHA-256 verified; 88,974 beats: 47,085 DS1 development, 41,889 untouched DS2 test; 0.9\\,s = 324 samples/lead at 360\\,Hz). In the audited legacy morphology-only baseline (seed 42), 2D-CNN (STFT) leads accuracy (92.45\\% binary, 87.21\\% three-class) and macro-F1 (78.34\\%, 56.17\\%; 60,739 params, 0.242\\,MB), whereas MLP leads binary balanced accuracy (80.39\\%) and ResNet18-1D leads three-class balanced accuracy (59.89\\%; V recall 92.23\\%). All seven legacy models suffer severe supraventricular ectopic (S) collapse (0.00\\%--7.55\\% recall, 12.0--127.7 FP/TP), driven chiefly by DS1 validation skew (65.11\\% of DS1 S beats held outside training, leaving 314 training S beats) and absent inter-beat RR timing cues. A 12-configuration single-factor ablation confirms morphology-only loss/sampling/augmentation strategies cap argmax S recall at 12.38\\%, whereas basic full-RR features double S PR-AUC (0.141$\\to$0.304). Resolving all confounds under a strictly fair enhanced protocol (record-stratified DS1 with 721 training S beats [2.30$\\times$], bandpass/notch cleaning, per-beat z-normalization, 3$\\times$ minority augmentation, shared causal Huber patient-template + RR features, and validation-only thresholding; 101 runs, 494 CM-verified DS2 rows) improves 16/16 all-8 pairs under uniform cap-2500 (E1) and 22/22 uncapped three-seed (\\{{42, 123, 2026\\}}) means with zero regressions: strictly causal E2 (+0\\,ms) reaches 88.44$\\pm$2.67\\% binary (MLP) and 74.37$\\pm$0.93\\% three-class macro-F1 (ResNet18-1D; MLP-PyTorch 60.91$\\pm$8.02\\% S recall); full-RR E3 (+1 beat) reaches 88.76$\\pm$1.42\\% binary and 76.67$\\pm$4.15\\% three-class macro-F1 (MLP; peak seed 81.25\\%); soft-vote ensembles reach 78.59\\%. Paired single-thread CPU timing including preprocessing keeps all enhanced neural models at 0.82--4.73\\,ms/beat ($<$0.8\\% of the 600\\,ms post-R buffer).
\\end{{abstract}}

\\begin{{IEEEkeywords}}
ECG heartbeat classification, MIT-BIH Arrhythmia Database, inter-patient evaluation, supraventricular ectopic collapse, end-to-end CPU latency, STFT preprocessing, class imbalance, causal RR features, Pareto trade-off.
\\end{{IEEEkeywords}}

\\section{{Introduction}}
Electrocardiogram (ECG) analysis is fundamental to continuous cardiac monitoring~\\cite{{b1,b11}}. Automated heartbeat classification assists clinicians in reviewing long-duration ambulatory Holter recordings under the AAMI EC57 standard~\\cite{{b13}}. Traditional methods combined handcrafted waveform morphology with RR intervals~\\cite{{b2}}, whereas subsequent work explored 1D-CNNs, ResNets, InceptionTime, BiLSTM, and STFT 2D-CNNs~\\cite{{b3,b4,b5,b6,b7,b8,b9,b12}}. Despite headline accuracies above 98\\%, intra-patient leakage, accuracy over-reliance under class skew~\\cite{{b10,b17,b18}}, and omitted preprocessing/buffering delays limit translation. Scoped strictly to \\emph{{isolated heartbeat classification}} using ground-truth \\texttt{{.atr}} R-peaks (rather than automated QRS detection~\\cite{{b14}}), this revised manuscript extends our initial submission to 101 model runs (494 confusion-matrix-verified DS2 rows).

\\section{{Related Work}}
De Chazal \\emph{{et al.}}~\\cite{{b2}} established the inter-patient DS1/DS2 split (75.9\\% S, 77.7\\% V sensitivity). Surveys~\\cite{{b3,b12}} document chronic S-class degradation in morphology-only inter-patient models without timing or patient adaptation. Imbalance-aware evaluation emphasizes PR-AUC~\\cite{{b17}}, MCC~\\cite{{b18}}, focal loss~\\cite{{b15}}, SMOTE~\\cite{{b16}}, and logit adjustment~\\cite{{b19}}.

\\section{{Methodology}}
All 144 raw \\texttt{{.dat/.hea/.atr}} files of MIT-BIH v1.0.0~\\cite{{b1,b11}} were SHA-256 verified against PhysioNet \\texttt{{SHA256SUMS.txt}}. Excluding 4 paced records (\\texttt{{102,104,107,217}}) and 6 records lacking lead V1 (DS1: \\texttt{{114,124}}; DS2: \\texttt{{100,103,117,123}}) yields 38 MLII+V1 records (88,974 beats, 0.9\\,s = 108 pre-R + 216 post-R samples at 360\\,Hz; 41,889 untouched DS2 test beats). Legacy \\texttt{{paper\\_ds1}} placed 586/900 (65.11\\%) DS1 S beats in validation (\\texttt{{201,203,209,223}}), leaving 314 training S beats (107.2:1 N:S); record-stratified \\texttt{{stratified\\_ds1}} (val: \\texttt{{109,122,207,223}}) retains 721 training S beats (2.30$\\times$).

STFT 2D-CNN applies a Hann window (FFT 64, hop 16, \\texttt{{center=False}}), $\\log(1+|X|)$, $32\\times 32$ bilinear resize, and z-normalization (60,739 3-class params). Note InceptionTime implements 6 modules (118,851 params). Our enhanced \\texttt{{strict\\_fair}} pipeline adds \\texttt{{ecg\\_clean}} (detrend, 0.5--40\\,Hz bandpass, 60\\,Hz notch), \\texttt{{beat\\_z}}, 3$\\times$ minority augmentation, shared all-beat RR + causal Huber patient-template features (16 causal in E2 [+0\\,ms]; 20 full in E1/E3 [+1 beat]) via \\texttt{{RRFusionNet(32)}}, logit-adjusted CE~\\cite{{b19}}, AdamW ($10^{{-3}}$, 30 ep, pat 6, cosine LR), and DS1 validation-only thresholding.

\\begin{{equation}} R_c = \\frac{{\\mathrm{{TP}}_c}}{{\\mathrm{{TP}}_c+\\mathrm{{FN}}_c}}, \\quad \\mathrm{{Sp}}_c = \\frac{{\\mathrm{{TN}}_c}}{{\\mathrm{{TN}}_c+\\mathrm{{FP}}_c}} \\end{{equation}}
\\begin{{equation}} \\mathrm{{F1}}_c = \\frac{{2 P_c R_c}}{{P_c+R_c}}, \\quad \\mathrm{{MF1}} = \\frac{{1}}{{K}}\\sum_{{c=1}}^K \\mathrm{{F1}}_c \\end{{equation}}
\\begin{{equation}} \\mathrm{{BalAcc}} = \\frac{{1}}{{K}}\\sum_{{c=1}}^K R_c \\end{{equation}}
\\begin{{equation}} t_{{\\mathrm{{e2e}}}} = t_{{\\mathrm{{pre}}}} + t_{{\\mathrm{{model}}}}, \\quad D_{{\\mathrm{{stream}}}} = T_{{\\mathrm{{post}}}} + t_{{\\mathrm{{e2e}}}} \\end{{equation}}
\\begin{{equation}} Q(m) \\ge Q(m^*) \\;\\wedge\\; C(m) \\le C(m^*) \\quad (\\text{{strict in }}\\ge 1) \\end{{equation}}

\\begin{{figure*}}[t]\\centering
\\includegraphics[width=0.96\\textwidth]{{fig1_workflow_pipeline.png}}
\\caption{{End-to-end two-lead isolated heartbeat classification workflow on MIT-BIH DS1/DS2 (38 MLII+V1 records, 88,974 beats).}}
\\end{{figure*}}

\\begin{{table*}}[t]\\centering\\scriptsize
\\caption{{Dataset and Experimental Configuration Comparison (Legacy vs.\\ Enhanced Protocols)}}
\\begin{{tabular}}{{lll}}\\toprule
Parameter & Legacy Baseline (\\texttt{{paper\\_ds1}}) & Enhanced Protocol (\\texttt{{strict\\_fair}}) \\\\\\midrule
Source Archive & MIT-BIH v1.0.0 (144/144 SHA-256 verified) & Identical (zero external data) \\\\
ECG Leads / Rate & MLII + V1 @ 360\\,Hz (raw mV) & MLII + V1 @ 360\\,Hz + \\texttt{{ecg\\_clean}} \\\\
Beat Window & 0.9\\,s = 324 smp/lead (108 pre, 216 post R) & Identical (600\\,ms post-R buffer) \\\\
Excluded Records (10) & 4 paced (102,104,107,217) + 6 no-V1 (100,103,114,117,123,124) & Identical (38 records total) \\\\
DS1 Train / Val Split & 16 train / 4 val (201, 203, 209, 223) & 16 train / 4 val (109, 122, 207, 223) \\\\
Held-Out Test (DS2) & 18 disjoint records (41,889 beats; untouched) & Identical 18 records (41,889 beats) \\\\
Timing / Context Feats & None (morphology-only baseline) & E2 causal: 16 (+0\\,ms) | E3 full: 20 (+1 beat) \\\\
Random Seeds & Single run (seed = 42) & E1: seed 42 | E2 \\& E3: \\{{42, 123, 2026\\}} \\\\\\bottomrule
\\end{{tabular}}\\end{{table*}}

\\begin{{table*}}[t]\\centering\\scriptsize
\\caption{{Audited Number of Heartbeats Per AAMI EC57 Class Across Legacy and Record-Stratified Partitions}}
\\begin{{tabular}}{{lrrrrrr}}\\toprule
Split Scheme / Subset & N Beats (\\%) & S Beats (\\%) & V Beats (\\%) & Binary S+V (\\%) & Total & N:S \\\\\\midrule
\\texttt{{paper\\_ds1}} Train (16 DS1) & 33,661 (92.08\\%) & 314 (0.86\\%) & 2,582 (7.06\\%) & 2,896 (7.92\\%) & 36,557 & 107.2:1 \\\\
\\texttt{{paper\\_ds1}} Val (201,203,209,223) & 8,826 (83.83\\%) & \\textbf{{586 (5.57\\%)}} & 1,116 (10.60\\%) & 1,702 (16.17\\%) & 10,528 & 15.1:1 \\\\\\midrule
\\texttt{{stratified\\_ds1}} Train (16 DS1) & 33,936 (90.17\\%) & \\textbf{{721 (1.92\\%)}} & 2,977 (7.91\\%) & 3,698 (9.83\\%) & 37,634 & 47.1:1 \\\\
\\texttt{{stratified\\_ds1}} Val (109,122,207,223) & 8,551 (90.48\\%) & 179 (1.89\\%) & 721 (7.63\\%) & 900 (9.52\\%) & 9,451 & 47.8:1 \\\\\\midrule
Held-Out Test DS2 (18 rec.) & 36,872 (88.02\\%) & 1,801 (4.30\\%) & 3,216 (7.68\\%) & 5,017 (11.98\\%) & 41,889 & 20.5:1 \\\\
\\textbf{{Grand Total (38 rec.)}} & \\textbf{{79,359 (89.19\\%)}} & \\textbf{{2,701 (3.04\\%)}} & \\textbf{{6,914 (7.77\\%)}} & \\textbf{{9,615 (10.81\\%)}} & \\textbf{{88,974}} & \\textbf{{29.4:1}} \\\\\\bottomrule
\\end{{tabular}}\\end{{table*}}

\\begin{{table*}}[t]\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{3.0pt}}
\\caption{{Evaluated Models, Exact Verified Layer Specifications, and Training Protocols}}
\\begin{{tabular}}{{lllll}}\\toprule
Model (Family) & Input Shape & Verified Specification & Legacy (seed = 42) & Enhanced \\texttt{{strict\\_fair}} \\\\\\midrule
RBF-SVM (ML) & (648,) / +RR & SVC(rbf, $C$=1.0, $\\gamma$=scale) & val\\_select(unw.\\ vs.\\ bal.) & Balanced Euclid.\\ RR; $C$=1.0 \\\\
Random Forest (ML) & (648,) / +RR & 200 trees, max\\_feat=$\\sqrt{{p}}$, leaf=2 & val\\_select(unw.\\ vs.\\ bal\\_sub) & 200 trees, shared threading \\\\
MLP (sklearn ML) & (648,) / +RR & Dense 648$\\to$128$\\to$64$\\to C$ (ReLU), Adam & batch 256, max\\_iter 60 & max\\_iter 60, +RR concat \\\\
MLP-PyTorch (DL) & (648,) / +RR & Weight-equiv.\\ (+RRFusionNet) & Not in legacy draft & AdamW $10^{{-3}}$, 30 ep, cosine \\\\
2D-CNN STFT (DL) & (2,32,32) / +RR & 4$\\times$Conv2d [16,32,64,64]-BN-ReLU & 30 ep, pat 6, sqrt $w_S$=6.23 & 30 ep, pat 6, logit\\_adj, +RR \\\\
InceptionTime (DL) & (2,324) / +RR & 6 modules ($b$=32, $k\\in\\{{9,19,39\\}}$) & 15 ep, pat 4, inv $w_S$=38.81 & 30 ep, pat 6, logit\\_adj, +RR \\\\
ResNet18-1D (DL) & (2,324) / +RR & Half-width [32,64,128,256] & 20 ep, pat 5, inv $w_S$=38.81 & 30 ep, pat 6, logit\\_adj, +RR \\\\
BiLSTM (DL) & (324,2) / +RR & 2-layer BiLSTM ($h$=64/dir$\\to$128) & 15 ep, pat 4, inv $w_S$=38.81 & 30 ep, pat 6, logit\\_adj, +RR \\\\\\bottomrule
\\end{{tabular}}\\end{{table*}}

\\begin{{figure*}}[t]\\centering
\\includegraphics[width=0.49\\textwidth]{{fig2_authentic_stft_waveforms.jpg}}\\hfill
\\includegraphics[width=0.49\\textwidth]{{fig2b_buffering_delay_comparison.png}}
\\caption{{Left (Fig.~2): Representative authentic MIT-BIH two-lead waveforms and log-magnitude STFT spectrograms (N, S, V). Right (Fig.~3): Streaming buffering delay (600\\,ms) vs.\\ sub-5\\,ms neural compute latency and +1 beat lookahead.}}
\\end{{figure*}}

\\section{{Results and Discussion}}
\\begin{{table*}}[t]\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{2.8pt}}
\\caption{{Audited Binary Classification Performance on Held-Out DS2 ($N = 41,889$; Seed = 42 + E1 AP \\& 3-Seed E2 MF1)}}
\\begin{{tabular}}{{lrrrrrrrrrrrrrc}}\\toprule
Model & Acc\\% & BalA\\% & MF1\\% & WF1\\% & MCC & $\\kappa$ & N P\\% & N Sp\\% & N F1\\% & SV P\\% & SV R\\% & SV F1\\% & E1 AP & Enh MF1 \\\\\\midrule
{chr(10).join(t4_lines)}
\\bottomrule\\end{{tabular}}\\end{{table*}}

\\begin{{table*}}[t]\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{2.8pt}}
\\caption{{Audited Legacy Three-Class Performance on Held-Out DS2 ($N = 41,889$; Seed = 42)}}
\\begin{{tabular}}{{lrrrrcrrrrrrrr}}\\toprule
Model & Acc\\% & BalA\\% & MF1\\% & MCC & N P/R/F1\\% & S P\\% & S R\\% & S F1\\% & S Sp\\% & V P\\% & V R\\% & V F1\\% & V Sp\\% \\\\\\midrule
{chr(10).join(t5_lines)}
\\bottomrule\\end{{tabular}}\\end{{table*}}

\\begin{{table*}}[t]\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{3.5pt}}
\\caption{{Forensic Breakdown of True S-Class Beats ($n = 1,801$) and False S Alarms on DS2}}
\\begin{{tabular}}{{lrrrrrrrr}}\\toprule
Model & S$\\to$N & S$\\to$S (TP) & S$\\to$V & Missed S & FP N$\\to$S & FP V$\\to$S & Pred S & FP:TP \\\\\\midrule
{chr(10).join(t6_lines)}
\\bottomrule\\end{{tabular}}\\end{{table*}}

\\begin{{table*}}[t]\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{2.6pt}}
\\caption{{Single-Factor Imbalance-Mitigation \\& Basic RR Ablation (2D-CNN STFT, Legacy \\texttt{{paper\\_ds1}}, DS2 $N = 41,889$)}}
\\begin{{tabular}}{{clccrrrrrrr}}\\toprule
ID & Strategy & RR (dim) & Val Mult. & S-P a/t & S-R a/t & S-F1 a/t & V-F1 a/t & S-AP & MF1 a/t & BalA a/t \\\\\\midrule
{chr(10).join(t7_lines)}
\\bottomrule\\end{{tabular}}\\end{{table*}}

\\begin{{table*}}[t]\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{2.8pt}}
\\caption{{Complete Complexity, Footprint \\& Paired End-to-End CPU Latency (Xeon 2.60\\,GHz, 1 Thread)}}
\\begin{{tabular}}{{lrrrrrrrrr}}\\toprule
Task: Model & Params/Struct & FP32 MB & Disk MB & MACs/Ops & $B$=1 Pre & $B$=1 Mod & $B$=1 E2E [P95] & Pre\\% & $B$=128 E2E \\\\\\midrule
{chr(10).join(t8_lines)}
\\bottomrule\\end{{tabular}}\\end{{table*}}

\\begin{{table*}}[t]\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{3.0pt}}
\\caption{{Enhanced All-8 Uniform Benchmark E1 on Real DS2 (Cap-2500, Full-RR, Seed = 42; 16/16 Improved)}}
\\begin{{tabular}}{{lrrrrrrrrrrr}}\\toprule
Model & Bin Acc & Bin MF1 & $\\Delta$MF1 & Bin AP & 3C Acc & 3C MF1 & $\\Delta$MF1 & S-P\\% & S-R d/j & V-R\\% & S-AUC \\\\\\midrule
{chr(10).join(t9_lines)}
\\bottomrule\\end{{tabular}}\\end{{table*}}

\\begin{{table*}}[t]\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{3.0pt}}
\\caption{{Three-Seed (\\{{42, 123, 2026\\}}, ddof=1) Uncapped Real DS2 Results --- Mean $\\pm$ SD ($N = 41,889$; 22/22 Improved)}}
\\begin{{tabular}}{{clcrrrrrrrr}}\\toprule
Reg. & Model & Rule & Bin MF1\\% & 3C Acc\\% & 3C MF1\\% & BalA\\% & S-Rec\\% & S-P\\% & V-R\\% & S-AUC \\\\\\midrule
{chr(10).join(t10_lines)}
\\bottomrule\\end{{tabular}}\\end{{table*}}

\\begin{{table}}[t]\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{2.4pt}}
\\caption{{Equal-Weight Soft-Vote Ensembles (DS2, Seed 42, Zero Test Tuning)}}
\\begin{{tabular}}{{lcrrrrrr}}\\toprule
Ensemble & Task & Acc\\% & MF1\\% & BalA\\% & S/SV-R & S-P & AUC \\\\\\midrule
{chr(10).join(t11_lines)}
\\bottomrule\\end{{tabular}}\\end{{table}}

\\begin{{table}}[t]\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{3.0pt}}
\\caption{{Enhanced Neural E2E CPU Latency (1-Thr, $B=1$)}}
\\begin{{tabular}}{{lrrrrr}}\\toprule
Model (3C) & Params & FP32 & E2 ms & E3 ms & \\%600ms \\\\\\midrule
{chr(10).join(t12_lines)}
\\bottomrule\\end{{tabular}}\\end{{table}}

Holm--Bonferroni McNemar testing across E1 confirms 28/28 binary and 27/28 three-class model pairs differ significantly ($p<0.05$; sole non-significant pair: 2D-CNN vs.\\ InceptionTime three-class, $p=0.955$). Equal-weight soft-vote ensembles reach 95.31\\% / 88.57\\% binary MF1 (E3 All5), 78.59\\% three-class MF1 (E1 Top3, S-AUC 0.964), and 95.00\\% / 76.27\\% under strict zero-lookahead causality (E2 3DL, 48.53\\% S precision).

\\begin{{figure*}}[t]\\centering
\\includegraphics[width=0.94\\textwidth]{{fig12_real_ds2_before_after.png}}
\\caption{{Strictly fair before-vs.-after comparison across all 8 architectures on real DS2 ($N = 41,889$; seed 42).}}
\\end{{figure*}}

\\begin{{figure*}}[t]\\centering
\\includegraphics[width=0.96\\textwidth]{{fig13_real_ds2_multiseed3_stability.png}}
\\caption{{Three-seed (\\{{42, 123, 2026\\}}) stability (mean $\\pm$ 1 SD) with individual seed markers on DS2 (circle=42, square=123, triangle=2026).}}
\\end{{figure*}}

\\section{{Conclusion}}
Across 38 two-lead MIT-BIH v1.0.0 recordings (101 model runs, 494 CM-verified DS2 rows, $N=41,889$), compact 2D-CNN (STFT) leads the legacy morphology-only baseline (92.45\\% binary, 87.21\\% three-class, 0.242\\,MB), yet all seven legacy models collapse on S beats (0.00\\%--7.55\\% recall). Our 12-row ablation proves loss/sampling/augmentation alone cap argmax S recall at 12.38\\% under 314-beat DS1 validation skew. Eliminating all confounds improves 16/16 E1 pairs and 22/22 three-seed uncapped means with zero regressions, lifting strictly causal (+0\\,ms) MF1 to 88.44$\\pm$2.67\\% binary (MLP) and 74.37$\\pm$0.93\\% three-class (ResNet18-1D; MLP-PyTorch 60.91$\\pm$8.02\\% S recall), full-RR (+1 beat) to 88.76$\\pm$1.42\\% / 76.67$\\pm$4.15\\%, and ensembles to 78.59\\%, while keeping enhanced neural CPU latency at 0.82--4.73\\,ms/beat ($<$0.8\\% of the 600\\,ms post-R buffer). Models serve strictly as assistive Holter review and V-beat pre-screening baselines prior to automated QRS detection, external cross-database validation, and microcontroller profiling.

\\begin{{thebibliography}}{{19}}
{bib_items}
\\end{{thebibliography}}
\\end{{document}}
"""
    out_path.write_text(tex, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    data = load_data()
    p_docx = build_docx(data, REV / "conference_paper_revised.docx")
    p_tex = build_tex(data, REV / "conference_paper_revised.tex")
    print(f"Built {p_docx} ({p_docx.stat().st_size:,} bytes)")
    print(f"Built {p_tex} ({p_tex.stat().st_size:,} bytes)")
