"""Render the print version from the Quarto source on macOS."""

import hashlib
import html
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from PIL import Image
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

mpl.rcParams["mathtext.fontset"] = "stix"
scratch = TemporaryDirectory()
D = Path(scratch.name)
Path("output/pdf").mkdir(parents=True, exist_ok=True)
s = json.loads(
    subprocess.check_output(["pandoc", "-f", "markdown", "-t", "json", "firm-note.qmd"])
)
c = canvas.Canvas("output/pdf/firm-note.pdf", pagesize=(612, 792), pageCompression=1)
title = "Using firm histories to estimate Fama-MacBeth standard errors"
c.setTitle(title)
c.setAuthor("Research note")
F = Path("/System/Library/Fonts/Supplemental")
for key, font in [("Georgia", "Georgia"), ("Sans", "Arial")]:
    for suffix, label in [
        ("", ""),
        (" Bold", "B"),
        (" Italic", "I"),
        (" Bold Italic", "BI"),
    ]:
        pdfmetrics.registerFont(TTFont(key + label, str(F / (font + suffix + ".ttf"))))
    pdfmetrics.registerFontFamily(
        key, normal=key, bold=key + "B", italic=key + "I", boldItalic=key + "BI"
    )
ink = "#172F3F"
green = "#00695F"
soft = "#496173"
hair = "#C3D5D7"
x = 55
W = 612 - 2 * x


@lru_cache(None)
def math(m, size):
    m = " ".join(m.split())
    fn = D / (hashlib.md5((m + str(size)).encode()).hexdigest() + ".png")
    depth = math_to_image(
        "$" + m + "$", str(fn), prop=FontProperties(size=size), dpi=432, color=ink
    )
    w, h = Image.open(fn).size
    return str(fn), w / 6, h / 6, depth


def inline(e):
    out = ""
    for item in e:
        k = item["t"]
        a = item.get("c")
        if k == "Str":
            out += html.escape(a, quote=False)
        elif k in ["Space", "SoftBreak"]:
            out += " "
        elif k == "Code":
            out += '<font name="Courier" size="10.3">' + html.escape(a[1]) + "</font>"
        elif k == "Emph":
            out += "<i>" + inline(a) + "</i>"
        elif k == "Strong":
            out += "<b>" + inline(a) + "</b>"
        elif k == "Link":
            out += (
                '<link color="'
                + green
                + '" href="'
                + html.escape(a[2][0])
                + '">'
                + inline(a[1])
                + "</link>"
            )
        elif k == "Math":
            f, w, h, depth = math(a[1], 11.9 if "\\sum" not in a[1] else 10.2)
            out += f'<img src="{f}" width="{w}" height="{h}" valign="{-depth}" />'
        else:
            raise ValueError(k)
    return out


def para(st, font="Georgia", size=10.8, leading=15.1, color=ink, align=0):
    return Paragraph(
        st,
        ParagraphStyle(
            "p",
            fontName=font,
            fontSize=size,
            leading=leading,
            textColor=HexColor(color),
            alignment=align,
            splitLongWords=0,
        ),
    )


def header(i):
    c.setFillColor(HexColor(green))
    c.setFont("SansB", 8.4)
    c.drawString(x, 751, "EMPIRICAL METHODS     /     RESEARCH NOTE")
    c.setFont("Sans", 8.4)
    c.setFillColor(HexColor(soft))
    c.drawRightString(612 - x, 751, "FAMA-MACBETH INFERENCE")
    c.setStrokeColor(HexColor(hair))
    c.setLineWidth(0.6)
    c.line(x, 739, 612 - x, 739)
    c.line(x, 51, 612 - x, 51)
    c.setFont("Sans", 8.6)
    c.drawString(x, 32, "Using firm histories to estimate Fama-MacBeth standard errors")
    c.setFont("SansB", 9)
    c.setFillColor(HexColor(green))
    c.drawRightString(612 - x, 32, f"{i}   /   {len(pages)}")


def grid(a):
    header = a[3][1]
    body = a[4][0][3]

    def row(r):
        return [inline(cell[4][0]["c"]) for cell in r[1]]

    raw = list(map(row, header + body))
    widths = {
        1: [0.49, 0.16, 0.35],
        4: [0.49, 0.15, 0.16, 0.20],
        5: [0.17, 0.09, 0.115, 0.15, 0.17, 0.19, 0.115],
        6: [0.12, 0.10, 0.105, 0.155, 0.12, 0.16, 0.13, 0.11],
        7: [0.21, 0.11, 0.09, 0.11, 0.13, 0.10, 0.105, 0.145]
        if len(raw[0]) == 8
        else [0.19, 0.09, 0.08, 0.085, 0.085, 0.12, 0.11, 0.115, 0.125],
        8: [0.19, 0.11, 0.10, 0.135, 0.10, 0.14, 0.12, 0.105],
        9: [0.185, 0.095, 0.10, 0.14, 0.11, 0.145, 0.12, 0.105],
        10: [0.12, 0.08, 0.09, 0.135, 0.10, 0.14, 0.11, 0.09, 0.135],
    }[page]
    cells = [
        [
            para(
                txt,
                "SansB" if i == 0 else "Sans",
                (8.0 if page in [7, 8, 9, 10] else 8.7) if i == 0 else 9.5,
                11.2,
                "#ffffff" if not i else ink,
                TA_RIGHT if j else 0,
            )
            for j, txt in enumerate(rr)
        ]
        for i, rr in enumerate(raw)
    ]
    table = Table(cells, colWidths=[W * d for d in widths])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HexColor("#124554")),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [HexColor("#f0f5f5"), HexColor("#ffffff")],
                ),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LINEBELOW", (0, -1), (-1, -1), 0.5, HexColor(hair)),
                ("TOPPADDING", (0, 0), (-1, -1), 3 if page in [7, 9] else 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3 if page in [7, 9] else 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4 if page in [7, 8, 9, 10] else 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4 if page in [7, 8, 9, 10] else 6),
            ]
        )
    )
    if page == 7 and len(raw[0]) == 9:
        table.setStyle(
            TableStyle([("LINEBEFORE", (5, 0), (5, -1), 0.6, HexColor(hair))])
        )
    if page == 9:
        table.setStyle(
            TableStyle([("LINEABOVE", (0, 6), (-1, 6), 0.7, HexColor(green))])
        )
    return table


pages = [[dict(t="Title")]]
for bl in s["blocks"]:
    if bl["t"] == "Header" and bl["c"][0] == 2:
        pages.append([])
    pages[-1].append(bl)
for page, blocks in enumerate(pages, 1):
    header(page)
    lines = []
    for b in blocks:
        typ = b["t"]
        a = b.get("c")
        if typ == "Title":
            lines.append(
                (
                    para(
                        "Using firm histories to estimate<br/>Fama-MacBeth standard errors",
                        "GeorgiaB",
                        23.7,
                        29.2,
                    ),
                    0,
                    14,
                )
            )
        elif typ == "Header":
            if a[0] == 2:
                lines.append((para(inline(a[2]), "GeorgiaB", 19.6, 24), 0, 15))
            else:
                lines.append((para(inline(a[2]), "SansB", 12.1, 15, green), 5, 6))
        elif typ == "Table":
            lines.append((grid(a), 2, 12))
        elif typ == "Para":
            if (
                len(a) == 1
                and a[0]["t"] == "Math"
                and a[0]["c"][0]["t"] == "DisplayMath"
            ):
                eq = math(a[0]["c"][1], 13.4)
                lines.append((eq, 3, 11))
            else:
                lines.append((para(inline(a)), 0, 8))
        else:
            raise ValueError(typ)
    heights = [
        element[2] if isinstance(element, tuple) else element.wrap(W, 760)[1]
        for element, _, _ in lines
    ]
    total = sum(heights) + sum(a + b for _, a, b in lines) - lines[-1][2]
    scale = min(1.0, 650 / total)
    print(page, round(total, 1), "scale", round(scale, 3))
    c.saveState()
    c.translate(x, 716)
    c.scale(1, scale)
    y = 0
    for (element, bef, aft), h in zip(lines, heights):
        y -= bef + h
        if isinstance(element, tuple):
            p, w, h, _ = element
            assert w < W
            c.drawImage(p, (W - w) / 2, y, width=w, height=h)
        else:
            element.drawOn(c, 0, y)
        y -= aft
    c.restoreState()
    c.showPage()
c.save()
pdf = PdfReader("output/pdf/firm-note.pdf")
print("links:", sum(len(p.get("/Annots", [])) for p in pdf.pages))
print("characters:", [len(p.extract_text()) for p in pdf.pages])

scratch.cleanup()
