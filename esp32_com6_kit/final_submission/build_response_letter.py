#!/usr/bin/env python3
"""Build an anonymous PDF response letter from response_to_reviewers.md."""
from __future__ import annotations

import html
import re
from pathlib import Path

import matplotlib
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer

HERE = Path(__file__).resolve().parent
MD = HERE / "response_to_reviewers.md"
PDF = HERE / "response_to_reviewers.pdf"
TITLE = ("Response to Reviewers — Balancing Classification Performance and "
         "Computational Efficiency in ECG Arrhythmia Classification")

_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, file in [("STIX", "STIXGeneral.ttf"),
                   ("STIX-Bold", "STIXGeneralBol.ttf"),
                   ("STIX-Italic", "STIXGeneralItalic.ttf"),
                   ("STIX-BoldItalic", "STIXGeneralBolIta.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(_TTF_DIR / file)))
registerFontFamily("STIX", normal="STIX", bold="STIX-Bold",
                   italic="STIX-Italic", boldItalic="STIX-BoldItalic")


class ResponseCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setTitle(TITLE)
        self.setAuthor("")
        self.setCreator("")
        self.setProducer("")
        self.setSubject("Anonymous point-by-point response to reviewers")


def _inline(text: str) -> str:
    text = html.escape(text.strip(), quote=False)
    text = re.sub(r"`([^`]+)`", r'<font name="Courier" size="8.2">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    return text


def _styles():
    return dict(
        title=ParagraphStyle("RTitle", fontName="STIX-Bold", fontSize=15,
                             leading=18, alignment=TA_CENTER, spaceAfter=10),
        subtitle=ParagraphStyle("RSub", fontName="STIX", fontSize=9.5,
                                leading=12.5, alignment=TA_CENTER, spaceAfter=10),
        heading=ParagraphStyle("RH", fontName="STIX-Bold", fontSize=11.2,
                               leading=14, spaceBefore=10, spaceAfter=4,
                               keepWithNext=True),
        body=ParagraphStyle("RB", fontName="STIX", fontSize=9.15,
                            leading=12.05, alignment=TA_JUSTIFY, spaceAfter=5),
        quote=ParagraphStyle("RQ", fontName="STIX-Italic", fontSize=8.9,
                             leading=11.5, leftIndent=8, rightIndent=8,
                             spaceBefore=2, spaceAfter=5),
        bullet=ParagraphStyle("RBul", fontName="STIX", fontSize=9.0,
                              leading=11.8, alignment=TA_JUSTIFY,
                              leftIndent=13, firstLineIndent=-8, spaceAfter=4),
        loc=ParagraphStyle("RLoc", fontName="STIX-Italic", fontSize=8.35,
                           leading=10.8, alignment=TA_LEFT,
                           leftIndent=4, spaceAfter=6),
    )


def build() -> int:
    st = _styles()
    flow = []
    lines = MD.read_text(encoding="utf-8").splitlines()
    paragraph = []

    def flush():
        nonlocal paragraph
        if paragraph:
            txt = " ".join(x.strip() for x in paragraph)
            flow.append(Paragraph(_inline(txt), st["body"]))
            paragraph = []

    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            flush()
            continue
        if line.startswith("# "):
            flush()
            flow.append(Paragraph(_inline(line[2:]), st["title"]))
            continue
        if line.startswith("## "):
            flush()
            flow.append(Spacer(1, 2))
            flow.append(Paragraph(_inline(line[3:]), st["heading"]))
            continue
        if line.startswith("> "):
            flush()
            flow.append(Paragraph(_inline(line[2:]), st["quote"]))
            continue
        if line.startswith("- "):
            flush()
            flow.append(Paragraph("• " + _inline(line[2:]), st["bullet"]))
            continue
        if line.startswith("*Location:"):
            flush()
            flow.append(Paragraph(_inline(line), st["loc"]))
            continue
        if line.startswith("**Revised manuscript title:**"):
            flush()
            flow.append(Paragraph(_inline(line), st["subtitle"]))
            continue
        paragraph.append(line)
    flush()

    doc = BaseDocTemplate(
        str(PDF), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=17 * mm, bottomMargin=17 * mm,
        title=TITLE, author="", creator="", producer="",
        subject="Anonymous response to reviewers",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin,
                  doc.width, doc.height, id="response")
    doc.addPageTemplates([PageTemplate(id="response", frames=[frame])])
    doc.build(flow, canvasmaker=ResponseCanvas)
    print(f"Built {PDF} ({PDF.stat().st_size/1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(build())
