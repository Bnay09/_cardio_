#!/usr/bin/env python3
"""Content, provenance, and fixed-layout audit for the six-page condensation."""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pymupdf
from docx import Document
from docx.enum.section import WD_SECTION

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FINAL = HERE.parent / "final_submission"
sys.path.insert(0, str(FINAL))
import build_esp32_ieee_revision as base
from content_6 import C

PDF = HERE / "conference_paper_6page.pdf"
DOCX = HERE / "conference_paper_6page.docx"
TEX = HERE / "conference_paper_6page.tex"
REPORT = HERE / "audit_report_6page.txt"

checks: list[tuple[str, bool, str]] = []
def check(name, cond, detail=""):
    checks.append((name, bool(cond), detail))

def norm(s):
    return re.sub(r"\s+", " ", s).strip()

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    doc = pymupdf.open(PDF)
    text = "\n".join(p.get_text() for p in doc)
    flat = norm(text)
    check("PDF has exactly six pages", len(doc) == 6, f"pages={len(doc)}")
    check("Every page is A4", all(abs(p.rect.width - 595.276) < 0.02 and
                                  abs(p.rect.height - 841.890) < 0.02 for p in doc),
          f"{doc[0].rect.width:.3f} × {doc[0].rect.height:.3f} pt")
    check("Double-blind metadata", doc.metadata.get("author", "") == "" and
          doc.metadata.get("creator", "") == "", str(doc.metadata))

    # Existing deliverables must remain byte-identical to HEAD and keep their page counts.
    protected = [
        FINAL / "conference_paper_esp32_revised.pdf",
        FINAL / "conference_paper_esp32_revised.docx",
        FINAL / "conference_paper_esp32_revised.tex",
        FINAL / "response_to_reviewers.pdf",
        FINAL / "response_to_reviewers.md",
    ]
    for p in protected:
        rel = p.relative_to(ROOT)
        r = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(rel)], cwd=ROOT)
        check(f"Preserved original: {p.name}", r.returncode == 0,
              "unchanged" if r.returncode == 0 else "DIFFERS FROM HEAD")
    old = pymupdf.open(FINAL / "conference_paper_esp32_revised.pdf")
    check("Existing 10-page PDF retained", len(old) == 10, f"pages={len(old)}")

    # Scientific baseline checks: the first-submission models/protocol, not the causal-RR rewrite.
    forbidden = ["Decision Tree", "XGBoost", "1D-ResNet", "47-dimensional", "22 records", "256 Hz"]
    for term in forbidden:
        check(f"Causal/alternate rewrite term absent: {term}", term not in flat)
    for model in ["RBF-SVM", "InceptionTime", "ResNet18-1D", "BiLSTM", "2D-CNN (STFT)"]:
        check(f"Original model retained: {model}", model in flat)
    for term in ["38 recordings", "41,889", "0.9 s at 360 Hz", "600 ms post-R buffering delay",
                 "92.45%", "78.34%", "56.17%", "80.39%", "0.00%–7.55%", "0.241–0.242 MB"]:
        check(f"Original result/protocol: {term}", term in flat)

    # Reviewer-required scientific content.
    required = [
        "per-class precision/recall/F1", "exact routing of all 1,801 true S beats",
        "single-feature S-vs-N ROC-AUC", "0.562", "0.988", "pre-RR ratio ROC-AUC 0.690",
        "pause ratio 0.742", "64.5%–97.9%", "39.40 ± 3.82%", "50.89 ± 2.41%",
        "3.61 ± 0.29%", "72.26 ± 14.01%", "2.19 and 13.41 sample-SD units",
        "10-strategy 2D-CNN ablation", "19.48%", "62.80%", "38.7% precision",
        "2/13", "76.74%", "22.5%", "0.168 ms", "21.4%", "0.084 ms",
        "0.586 ms", "59.0%", "7.92 ms/beat", "0.082 ms/beat", "35.5× lower",
        "0.349 MB", "0.458 MB", "38.05M MACs", "no evaluated isolated-beat model",
        "DS1 201 and DS2 202", "not a standalone arrhythmia detector",
    ]
    for term in required:
        check(f"Reviewer-required content: {term[:45]}", term in flat)
    for term in ["t_pre", "t_mod", "t_e2e", "B = 1", "B = 128", "median", "P95",
                 "Intel Xeon @ 2.60 GHz", "Python 3.11.2", "PyTorch 2.15.0",
                 "scikit-learn 1.9.1", "NumPy 2.4.6", "SciPy 1.17.1", "joblib 1.6.0"]:
        check(f"Timing protocol: {term}", term in flat)

    # Original tables I–IX and equations (1)–(3), original numbering retained.
    for roman in ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]:
        check(f"Table {roman} present", re.search(rf"TABLE {roman}\b", text) is not None)
    for n in [1, 2, 3]:
        check(f"Equation ({n}) present", re.search(rf"\({n}\)", text) is not None)
    for n in range(1, 17):
        check(f"Reference [{n}] complete", f"[{n}]" in text)
    for n in [2, 3, 5, 6, 7, 8, 9, 10]:
        check(f"Retained original Fig. {n}", re.search(rf"Fig\. {n}\b", text) is not None)
    for n in [1, 4]:
        check(f"Redundant figure omitted without false citation: Fig. {n}", re.search(rf"Fig\. {n}\b", text) is None)
    check("Eight retained figure images embedded", sum(len(p.get_images(full=True)) for p in doc) == 8,
          f"images={sum(len(p.get_images(full=True)) for p in doc)}")

    # ESP32 results remain entirely pending, never fabricated.
    T = base.load_tables()
    pend = "[PENDING:<br/>COM6 capture]"
    check("All 32 physical ESP32 table cells pending",
          all(cell == pend for row in T["t9"][1] for cell in row[1:]),
          f"rows={len(T['t9'][1])}")
    check("Raw COM6 statement present", "no on-device value is estimated or fabricated" in flat)
    check("No measured power claim", "No power claim is made without an external meter" in flat)
    for phrase in ["edge-ready", "real-time"]:
        for m in re.finditer(re.escape(phrase), flat, re.I):
            ctx = flat[max(0, m.start()-55):m.end()+55]
            check(f"Qualified use of {phrase}", ("no “real-time,” “edge-ready,”" in ctx or "not" in ctx.lower() or "Real-time patient-specific" in ctx), ctx)

    # Fixed-layout checks: no clipping, sane bottom margins, content on every page.
    for i, p in enumerate(doc, 1):
        spans = [s for b in p.get_text("dict")["blocks"] if b["type"] == 0
                 for line in b["lines"] for s in line["spans"]]
        outside = [s for s in spans if s["bbox"][0] < -0.5 or s["bbox"][2] > p.rect.width + 0.5
                   or s["bbox"][1] < -0.5 or s["bbox"][3] > p.rect.height + 0.5]
        check(f"Page {i}: no text outside media box", not outside, f"spans={len(outside)}")
        maxy = max(s["bbox"][3] for s in spans)
        check(f"Page {i}: bottom margin", p.rect.height - maxy >= 45.0,
              f"bottom={p.rect.height-maxy:.1f} pt")
        check(f"Page {i}: substantive content", len(p.get_text()) > 2500,
              f"chars={len(p.get_text())}")
    check("References end on page 6", "Long-tail" in doc[-1].get_text() and "ICLR" in doc[-1].get_text())

    # Editable deliverables and synchronized pending markers.
    wd = Document(DOCX)
    check("DOCX opens", True)
    check("DOCX title", wd.core_properties.title == base.PAPER_TITLE)
    check("DOCX double blind", (wd.core_properties.author or "") == "" and
          (wd.core_properties.last_modified_by or "") == "")
    check("DOCX has initial page + five NEW_PAGE section breaks",
          sum(1 for s in wd.sections if s.start_type == WD_SECTION.NEW_PAGE) == 6,
          f"sections={len(wd.sections)}")
    check("DOCX has eight retained figures", len(wd.inline_shapes) == 8,
          f"figures={len(wd.inline_shapes)}")
    with zipfile.ZipFile(DOCX) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    wtxt = norm(re.sub(r"<[^>]+>", " ", xml))
    check("DOCX retains physical pending cells", wtxt.count("[PENDING: COM6 capture]") >= 29,
          f"count={wtxt.count('[PENDING: COM6 capture]')}")
    for term in ["0.00%–7.55%", "600 ms", "39.40 ± 3.82%", "19.48%", "62.80%", "76.74%"]:
        check(f"DOCX synchronized: {term}", term in wtxt)
    check("TeX source present", TEX.exists() and TEX.stat().st_size > 20000)
    tex = TEX.read_text(encoding="utf-8")
    check("TeX synchronized pending", "[PENDING:" in tex and "COM6 capture" in tex)

    passed = sum(ok for _, ok, _ in checks)
    lines = [f"SIX-PAGE MANUSCRIPT AUDIT: {passed}/{len(checks)} checks passed", ""]
    for name, ok, detail in checks:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    lines += [
        "",
        f"PDF: {PDF.name} — pages={len(doc)}, bytes={PDF.stat().st_size}, sha256={sha(PDF)}",
        f"DOCX: {DOCX.name} — bytes={DOCX.stat().st_size}, sha256={sha(DOCX)}",
        f"TEX: {TEX.name} — bytes={TEX.stat().st_size}, sha256={sha(TEX)}",
        f"Preserved 10-page PDF sha256={sha(FINAL / 'conference_paper_esp32_revised.pdf')}",
        "Note: PDF is the verified fixed six-page A4 rendering. DOCX mirrors the six NEW_PAGE sections; Word may repaginate on open.",
        "Figures 1 (workflow) and 4 (binary confusion matrix) are omitted as redundant with the methods/Table IV; the other eight original figures, all nine tables, three equations, and sixteen references are retained with original numbering.",
        "All physical ESP32-S3 results remain [PENDING: COM6 capture].",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:3]))
    print(f"REPORT={REPORT}")
    if passed != len(checks):
        for name, ok, detail in checks:
            if not ok:
                print("FAIL:", name, detail)
        raise SystemExit(1)

if __name__ == "__main__":
    main()
