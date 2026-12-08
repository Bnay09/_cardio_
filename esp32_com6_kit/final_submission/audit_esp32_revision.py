#!/usr/bin/env python3
"""Audit the synchronized ESP32-S3 IEEE PDF/DOCX/TEX deliverables."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import fitz
import docx

OUT = Path(__file__).resolve().parent
PDF = OUT / "conference_paper_esp32_revised.pdf"
DOCX = OUT / "conference_paper_esp32_revised.docx"
TEX = OUT / "conference_paper_esp32_revised.tex"
RESPONSE = OUT / "response_to_reviewers.pdf"
TITLE = ("Balancing Classification Performance and Computational Efficiency "
         "in ECG Arrhythmia Classification")


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    def ck(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))

    d = fitz.open(PDF)
    text = "\n".join(p.get_text() for p in d)
    ck("PDF has 10 pages", len(d) == 10, f"pages={len(d)}")
    ck("PDF metadata title", d.metadata.get("title") == TITLE, d.metadata.get("title", ""))
    ck("PDF blank author", d.metadata.get("author", "") == "", repr(d.metadata.get("author")))
    ck("PDF blank creator", d.metadata.get("creator", "") == "", repr(d.metadata.get("creator")))
    ck("All pages A4", all(abs(p.rect.width - 595.276) < 1 and abs(p.rect.height - 841.89) < 1 for p in d))

    # No non-grayscale text/vector color.
    color_bad = []
    for pi, p in enumerate(d, 1):
        for b in p.get_text("dict")["blocks"]:
            if b.get("type") == 0:
                for line in b["lines"]:
                    for s in line["spans"]:
                        c = s["color"]
                        rgb = ((c >> 16) & 255, (c >> 8) & 255, c & 255)
                        if len(set(rgb)) > 1:
                            color_bad.append((pi, s["text"][:20], rgb))
        for dr in p.get_drawings():
            for key in ("color", "fill"):
                c = dr.get(key)
                if c is not None and len(set(c)) > 1:
                    color_bad.append((pi, key, c))
    ck("Monochrome text/vector content", not color_bad, str(color_bad[:3]))

    abstract = text.split("Abstract—", 1)[1].split("Keywords—", 1)[0]
    nwords = len(re.sub(r"\s+", " ", abstract).strip().split())
    ck("Abstract <= 250 words", nwords <= 250, f"words={nwords}")

    for phrase in [
        "0.06%–5.94%", "0.11%–6.24%", "81.1 / 258.4", "18.4 / 20.2",
        "N/L† / N/L†", "+2.19 and +13.41", "0.349 MB", "0.458 MB",
        "cloud-VM CPU", "Section IV-E", "BENCHMARK_DONE",
    ]:
        ck(f"Contains {phrase}", phrase in text)
    for bad in [
        "desktop CPU", "correcting an earlier", "fresh score-logged",
        "uniquely Pareto-optimal", "proving S-class", "Original seed-42 neural",
        "\ufffd", "`", "NaN",
    ]:
        ck(f"Absent {bad!r}", bad not in text)

    ck("16 references present", all(f"[{i}]" in text for i in range(1, 17)))
    # Render order of first occurrences.
    tpos = [text.find(f"TABLE {r}") for r in ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]]
    fpos = [text.find(f"Fig. {i}.") for i in range(1, 11)]
    ck("Tables I–IX present/ordered", all(x >= 0 for x in tpos) and tpos == sorted(tpos), str(tpos))
    ck("Figures 1–10 present/ordered", all(x >= 0 for x in fpos) and fpos == sorted(fpos), str(fpos))
    ck("No doubled citations", not re.search(r"\[(\d+)\]\s+\[\1\]", text))
    ck("Pending on-device cells retained", len(re.findall(r"\[PENDING:\s*COM6 capture\]", text)) >= 28)

    # Bounds check for text blocks (allow small font-bearing rounding).
    out_of_bounds = []
    for pi, p in enumerate(d, 1):
        for b in p.get_text("blocks"):
            x0, y0, x1, y1 = b[:4]
            if x0 < -1 or x1 > p.rect.width + 1 or y0 < -1 or y1 > p.rect.height + 1:
                out_of_bounds.append((pi, (x0, y0, x1, y1)))
    ck("No out-of-page text blocks", not out_of_bounds, str(out_of_bounds[:3]))

    wd = docx.Document(DOCX)
    wtext = "\n".join(p.text for p in wd.paragraphs)
    ck("DOCX title", wd.core_properties.title == TITLE, wd.core_properties.title or "")
    ck("DOCX blank author", (wd.core_properties.author or "") == "", repr(wd.core_properties.author))
    ck("DOCX blank last_modified_by", (wd.core_properties.last_modified_by or "") == "")
    ck("DOCX has Table IX", "TABLE IX" in wtext)
    ck("DOCX has pending note", "PENDING: COM6 capture" in wtext)
    ck("DOCX has corrected ranges", "0.06%–5.94%" in wtext and "0.11%–6.24%" in wtext)

    tex = TEX.read_text(encoding="utf-8")
    ck("TEX has new title", TITLE in tex)
    ck("TEX has ESP32 section", "On-Device Validation" in tex and "tab:esp32" in tex)
    ck("TEX no desktop CPU", "desktop CPU" not in tex)

    rd = fitz.open(RESPONSE)
    rtext = "\n".join(p.get_text() for p in rd)
    ck("Response PDF exists/3 pages", len(rd) == 3, f"pages={len(rd)}")
    ck("Response blank author", rd.metadata.get("author", "") == "")
    ck("Response blank creator", rd.metadata.get("creator", "") == "")
    ck("Response blank producer", rd.metadata.get("producer", "") == "")
    for phrase in [
        "Balancing Classification Performance", "0.06%–5.94%", "0.11%–6.24%",
        "+2.19 and +13.41", "0.349 MB", "0.458 MB", "3.99e-6",
        "N/L / N/L", "[PENDING: COM6 capture]", "226 words",
    ]:
        ck(f"Response contains {phrase}", phrase in rtext)
    for bad in ["desktop CPU", "Title (unchanged)", "correcting an earlier", "NaN", "\ufffd"]:
        ck(f"Response absent {bad!r}", bad not in rtext)
    r_out = []
    for pi, p in enumerate(rd, 1):
        for b in p.get_text("blocks"):
            x0, y0, x1, y1 = b[:4]
            if x0 < -1 or x1 > p.rect.width + 1 or y0 < -1 or y1 > p.rect.height + 1:
                r_out.append((pi, (x0, y0, x1, y1)))
    ck("Response no out-of-page blocks", not r_out, str(r_out[:3]))

    n_ok = sum(ok for _, ok, _ in checks)
    lines = [f"ESP32-S3 revision audit: {n_ok}/{len(checks)} checks passed", ""]
    for name, ok, detail in checks:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    report = "\n".join(lines) + "\n"
    (OUT / "audit_report.txt").write_text(report)
    print(report)
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
