#!/usr/bin/env python3
"""Drawing primitives and writers (drawio, svg, png), copied from the paper_figures template."""
from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")   # metric-compatible with Arial
SCALE = 4                                                  # PNG pixels per diagram unit
SW = 1.5                                                   # default stroke width

# ----------------------------------------------------------------------------
# Rich-text mini markup inside labels:  {i:x} italic,  {_:abc} subscript,  \n new line
# ----------------------------------------------------------------------------
TOKEN = re.compile(r"\{(i|_):([^{}]*)\}")


def spans(line: str):
    """Split a line into (text, italic, sub) spans."""
    out, pos = [], 0
    for m in TOKEN.finditer(line):
        if m.start() > pos:
            out.append((line[pos:m.start()], False, False))
        out.append((m.group(2), m.group(1) == "i", m.group(1) == "_"))
        pos = m.end()
    if pos < len(line):
        out.append((line[pos:], False, False))
    return out


def to_html(text: str) -> str:
    lines = []
    for line in text.split("\n"):
        parts = []
        for t, it, sb in spans(line):
            t = html.escape(t, quote=False)
            parts.append(f"<i>{t}</i>" if it else f"<sub>{t}</sub>" if sb else t)
        lines.append("".join(parts))
    return "<br>".join(lines)


# ----------------------------------------------------------------------------
# Primitives
# ----------------------------------------------------------------------------
@dataclass
class Box:
    x: float; y: float; w: float; h: float
    rounded: bool = True
    dashed: bool = False
    fill: str = "#FFFFFF"
    stroke: str = "#000000"
    sw: float = SW


@dataclass
class Text:
    x: float; y: float; w: float; h: float
    text: str
    size: float = 13
    bold: bool = False
    italic: bool = False
    align: str = "center"          # left | center | right
    valign: str = "middle"         # top | middle


@dataclass
class Line:
    pts: list
    arrow_end: bool = True
    arrow_start: bool = False
    dashed: bool = False
    sw: float = SW


@dataclass
class Ellipse:
    x: float; y: float; w: float; h: float
    fill: str = "#9E9E9E"
    stroke: str = "#555555"


@dataclass
class Fig:
    name: str
    w: float
    h: float
    items: list = field(default_factory=list)

    def add(self, *it):
        self.items.extend(it)
        return self


# ----------------------------------------------------------------------------
# Writers
# ----------------------------------------------------------------------------
def write_drawio(fig: Fig, path: Path):
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for n, it in enumerate(fig.items, 2):
        cid = f"c{n}"
        if isinstance(it, Box):
            st = (f"rounded={1 if it.rounded else 0};arcSize=6;whiteSpace=wrap;html=1;fillColor={it.fill};"
                  f"strokeColor={it.stroke};strokeWidth={it.sw};" + ("dashed=1;" if it.dashed else ""))
            cells.append(f'<mxCell id="{cid}" value="" style="{st}" vertex="1" parent="1">'
                         f'<mxGeometry x="{it.x}" y="{it.y}" width="{it.w}" height="{it.h}" as="geometry"/></mxCell>')
        elif isinstance(it, Ellipse):
            st = f"ellipse;whiteSpace=wrap;html=1;fillColor={it.fill};strokeColor={it.stroke};"
            cells.append(f'<mxCell id="{cid}" value="" style="{st}" vertex="1" parent="1">'
                         f'<mxGeometry x="{it.x}" y="{it.y}" width="{it.w}" height="{it.h}" as="geometry"/></mxCell>')
        elif isinstance(it, Text):
            fs = (1 if it.bold else 0) | (2 if it.italic else 0)
            st = (f"text;html=1;whiteSpace=nowrap;align={it.align};verticalAlign={it.valign};spacing=0;"
                  f"fontFamily=Arial;fontSize={it.size};fontStyle={fs};fontColor=#000000;")
            val = html.escape(to_html(it.text), quote=True)
            cells.append(f'<mxCell id="{cid}" value="{val}" style="{st}" vertex="1" parent="1">'
                         f'<mxGeometry x="{it.x}" y="{it.y}" width="{it.w}" height="{it.h}" as="geometry"/></mxCell>')
        elif isinstance(it, Line):
            st = (f"html=1;rounded=0;strokeWidth={it.sw};strokeColor=#000000;"
                  f"endArrow={'block' if it.arrow_end else 'none'};endFill=1;"
                  f"startArrow={'block' if it.arrow_start else 'none'};startFill=1;"
                  + ("dashed=1;dashPattern=6 4;" if it.dashed else ""))
            (sx, sy), (tx, ty), mid = it.pts[0], it.pts[-1], it.pts[1:-1]
            pts = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in mid)
            arr = f'<Array as="points">{pts}</Array>' if mid else ""
            cells.append(f'<mxCell id="{cid}" style="{st}" edge="1" parent="1">'
                         f'<mxGeometry relative="1" as="geometry"><mxPoint x="{sx}" y="{sy}" as="sourcePoint"/>'
                         f'<mxPoint x="{tx}" y="{ty}" as="targetPoint"/>{arr}</mxGeometry></mxCell>')
    xml = ('<mxfile host="app.diagrams.net"><diagram id="{0}" name="{0}">'
           '<mxGraphModel dx="{1}" dy="{2}" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" '
           'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{1}" pageHeight="{2}" math="0" shadow="0">'
           '<root>{3}</root></mxGraphModel></diagram></mxfile>\n').format(
        fig.name, int(fig.w), int(fig.h), "".join(cells))
    path.write_text(xml, encoding="utf-8")


def text_lines(it: Text):
    lh = it.size * 1.2
    lines = it.text.split("\n")
    if it.valign == "top":
        y0 = it.y
    else:
        y0 = it.y + it.h / 2 - len(lines) * lh / 2
    return lines, lh, y0


def write_svg(fig: Fig, path: Path):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{fig.w}" height="{fig.h}" '
           f'viewBox="0 0 {fig.w} {fig.h}" font-family="Arial">',
           '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#000"/>'
           '</marker></defs>',
           f'<rect x="0" y="0" width="{fig.w}" height="{fig.h}" fill="#FFFFFF"/>']
    for it in fig.items:
        if isinstance(it, Box):
            r = 8 if it.rounded else 0
            d = ' stroke-dasharray="6 4"' if it.dashed else ""
            out.append(f'<rect x="{it.x}" y="{it.y}" width="{it.w}" height="{it.h}" rx="{r}" ry="{r}" '
                       f'fill="{it.fill}" stroke="{it.stroke}" stroke-width="{it.sw}"{d}/>')
        elif isinstance(it, Ellipse):
            out.append(f'<ellipse cx="{it.x + it.w / 2}" cy="{it.y + it.h / 2}" rx="{it.w / 2}" ry="{it.h / 2}" '
                       f'fill="{it.fill}" stroke="{it.stroke}" stroke-width="1"/>')
        elif isinstance(it, Line):
            pts = " ".join(f"{x},{y}" for x, y in it.pts)
            d = ' stroke-dasharray="6 4"' if it.dashed else ""
            me = ' marker-end="url(#ah)"' if it.arrow_end else ""
            ms = ' marker-start="url(#ah)"' if it.arrow_start else ""
            out.append(f'<polyline points="{pts}" fill="none" stroke="#000" stroke-width="{it.sw}"{d}{me}{ms}/>')
        elif isinstance(it, Text):
            # One <text> per run at an absolute x (measured with Arial-metric Liberation Sans).
            # LibreOffice's SVG import mis-spaces digits in anchored/tspan text, so avoid both.
            lines, lh, y0 = text_lines(it)
            for k, line in enumerate(lines):
                lw = span_width(line, it)
                x = {"left": it.x, "center": it.x + (it.w - lw) / 2, "right": it.x + it.w - lw}[it.align]
                base = y0 + k * lh + lh / 2 + it.size * 0.35
                for t, ital, sb in spans(line):
                    size = it.size * (0.72 if sb else 1)
                    f = font(size, it.bold, it.italic or ital)
                    by = base + (it.size * 0.25 if sb else 0)
                    for chunk in re.split(r"(∈)", t):
                        if not chunk:
                            continue
                        if chunk == "∈":
                            fam, cw = "Cambria Math, DejaVu Sans", ImageFont.truetype(
                                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", round(size * SCALE)).getlength(chunk)
                        else:
                            fam, cw = "Liberation Sans, Arial", f.getlength(chunk)
                        attrs = (f'font-family="{fam}" font-size="{size:.1f}"'
                                 + (' font-weight="bold"' if it.bold else "")
                                 + (' font-style="italic"' if (it.italic or ital) else ""))
                        if chunk.strip():
                            out.append(f'<text x="{x:.1f}" y="{by:.1f}" {attrs}>'
                                       f'{html.escape(chunk.strip(), quote=False)}</text>' if chunk == chunk.strip()
                                       else f'<text x="{x + f.getlength(chunk[:len(chunk) - len(chunk.lstrip())]) / SCALE:.1f}" '
                                            f'y="{by:.1f}" {attrs}>{html.escape(chunk.strip(), quote=False)}</text>')
                        x += cw / SCALE
    out.append("</svg>\n")
    path.write_text("\n".join(out), encoding="utf-8")


_FONTS = {}


def font(size: float, bold=False, italic=False):
    name = "LiberationSans-" + {(0, 0): "Regular", (1, 0): "Bold", (0, 1): "Italic", (1, 1): "BoldItalic"}[(bold, italic)]
    key = (name, round(size * SCALE))
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(str(FONT_DIR / f"{name}.ttf"), key[1])
    return _FONTS[key]


def span_width(line: str, it: Text) -> float:
    w = 0.0
    for t, ital, sb in spans(line):
        f = font(it.size * (0.72 if sb else 1), it.bold, it.italic or ital)
        w += f.getlength(t) / SCALE
    return w


def dashed_poly(dr, pts, width, dash=(6, 4)):
    on, off = dash
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        L = math.hypot(x2 - x1, y2 - y1)
        if L == 0:
            continue
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        s = 0.0
        while s < L:
            e = min(s + on, L)
            dr.line([((x1 + ux * s) * SCALE, (y1 + uy * s) * SCALE),
                     ((x1 + ux * e) * SCALE, (y1 + uy * e) * SCALE)], fill="black", width=width)
            s = e + off


def arrowhead(dr, p_from, p_to):
    (x1, y1), (x2, y2) = p_from, p_to
    a = math.atan2(y2 - y1, x2 - x1)
    L, Wd = 10, 3.6
    pts = [(x2, y2),
           (x2 - L * math.cos(a) + Wd * math.sin(a), y2 - L * math.sin(a) - Wd * math.cos(a)),
           (x2 - L * math.cos(a) - Wd * math.sin(a), y2 - L * math.sin(a) + Wd * math.cos(a))]
    dr.polygon([(x * SCALE, y * SCALE) for x, y in pts], fill="black")


def write_png(fig: Fig, path: Path, warn):
    im = Image.new("RGB", (int(fig.w * SCALE), int(fig.h * SCALE)), "white")
    dr = ImageDraw.Draw(im)
    for it in fig.items:
        if isinstance(it, Box):
            w = max(1, int(it.sw * SCALE))
            box = [it.x * SCALE, it.y * SCALE, (it.x + it.w) * SCALE, (it.y + it.h) * SCALE]
            r = 8 * SCALE if it.rounded else 0
            dr.rounded_rectangle(box, radius=r, fill=it.fill, outline=None if it.dashed else it.stroke, width=w)
            if it.dashed:
                x0, y0, x1, y1 = it.x, it.y, it.x + it.w, it.y + it.h
                dashed_poly(dr, [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], w)
        elif isinstance(it, Ellipse):
            dr.ellipse([it.x * SCALE, it.y * SCALE, (it.x + it.w) * SCALE, (it.y + it.h) * SCALE],
                       fill=it.fill, outline=it.stroke, width=SCALE)
        elif isinstance(it, Line):
            w = max(1, int(it.sw * SCALE))
            pts = list(it.pts)
            # shorten the drawn line under the arrowheads so the tip stays sharp
            draw_pts = pts[:]
            def pull(a, b, d=8):
                L = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
                return (b[0] - (b[0] - a[0]) * d / L, b[1] - (b[1] - a[1]) * d / L)
            if it.arrow_end:
                draw_pts[-1] = pull(pts[-2], pts[-1])
            if it.arrow_start:
                draw_pts[0] = pull(pts[1], pts[0])
            if it.dashed:
                dashed_poly(dr, draw_pts, w)
            else:
                dr.line([(x * SCALE, y * SCALE) for x, y in draw_pts], fill="black", width=w, joint="curve")
            if it.arrow_end:
                arrowhead(dr, pts[-2], pts[-1])
            if it.arrow_start:
                arrowhead(dr, pts[1], pts[0])
        elif isinstance(it, Text):
            lines, lh, y0 = text_lines(it)
            for k, line in enumerate(lines):
                lw = span_width(line, it)
                if lw > it.w + 0.5:
                    warn(f"{fig.name}: text overflows its cell by {lw - it.w:.0f}: {line!r}")
                x = {"left": it.x, "center": it.x + (it.w - lw) / 2, "right": it.x + it.w - lw}[it.align]
                base = y0 + k * lh + lh / 2 + it.size * 0.35
                for t, ital, sb in spans(line):
                    size = it.size * (0.72 if sb else 1)
                    f = font(size, it.bold, it.italic or ital)
                    by = base + (it.size * 0.25 if sb else 0)
                    for chunk in re.split(r"(∈)", t):       # Liberation Sans lacks U+2208
                        if not chunk:
                            continue
                        ff = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                                                round(size * SCALE)) if chunk == "∈" else f
                        dr.text((x * SCALE, by * SCALE), chunk, font=ff, fill="black", anchor="ls")
                        x += ff.getlength(chunk) / SCALE
    im.save(path, dpi=(300, 300))


# ----------------------------------------------------------------------------
# Helpers for the layered "title / separator / body" boxes
# ----------------------------------------------------------------------------
def hline(x1, x2, y, sw=1.2):
    return Line([(x1, y), (x2, y)], arrow_end=False, sw=sw)


def arrow(*pts, dashed=False, start=False):
    return Line(list(pts), arrow_end=True, arrow_start=start, dashed=dashed)


