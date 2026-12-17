"""Small python-pptx toolkit: one slide frame (title top-left, slide number), text with real bullets,
pictures that keep their aspect ratio, plain tables. Every colour comes from style.py."""
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from style import FIG_DIR, GREY, GREY_LIGHT, INK, ORANGE

FONT = "Arial"
W, H = 13.333, 7.5
MARGIN = 0.6
TITLE_Y, TITLE_H = 0.38, 0.85
BODY_Y = 1.4


def rgb(hex_):
    return RGBColor.from_string(hex_)


def new_deck():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    return prs


def blank(prs, number=True, dark=False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    if dark:
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb(INK)
    if number:
        n = len(prs.slides)
        add_text(s, W - 1.1, H - 0.5, 0.6, 0.3, [(str(n), {"size": 10, "color": GREY})], align=PP_ALIGN.RIGHT)
    return s


def _style_run(run, size=16, color=INK, bold=False, italic=False, font=FONT):
    f = run.font
    f.name, f.size, f.bold, f.italic = font, Pt(size), bold, italic
    f.color.rgb = rgb(color)


def _bullet(paragraph, level=0, char="•", color=ORANGE):
    """Real PowerPoint bullet (buChar), hanging indent; no literal bullet in the text."""
    pPr = paragraph._p.get_or_add_pPr()
    indent = 0.28 + 0.3 * level
    pPr.set("marL", str(Emu(Inches(indent))))
    pPr.set("indent", str(-Emu(Inches(0.28))))
    for tag in ("a:buNone", "a:buChar", "a:buClr"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    clr = pPr.makeelement(qn("a:buClr"), {})
    srgb = clr.makeelement(qn("a:srgbClr"), {"val": color})
    clr.append(srgb)
    pPr.append(clr)
    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": char}))


def add_text(slide, x, y, w, h, paras, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space_after=6, name=None):
    """paras: list of paragraphs. A paragraph is a str, a (str, opts) pair, or a list of (str, opts) runs.
    opts: size, color, bold, italic, bullet (True or level), space_after."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = [para] if isinstance(para, (str, tuple)) else para
        runs = [(r, {}) if isinstance(r, str) else r for r in runs]
        popts = runs[0][1]
        for txt, o in runs:
            r = p.add_run()
            r.text = txt
            _style_run(r, size=o.get("size", 16), color=o.get("color", INK), bold=o.get("bold", False),
                       italic=o.get("italic", False))
        p.space_after = Pt(popts.get("space_after", space_after))
        if popts.get("bullet") is not None and popts.get("bullet") is not False:
            _bullet(p, level=0 if popts["bullet"] is True else popts["bullet"])
    return tb


def title(slide, text, color=INK):
    return add_text(slide, MARGIN, TITLE_Y, W - 2 * MARGIN, TITLE_H, [(text, {"size": 28, "bold": True, "color": color})],
                    anchor=MSO_ANCHOR.MIDDLE, name="Title")


def picture(slide, name, x, y, w=None, h=None):
    """Insert fig/<name>.png; give w or h (or both as a box: the picture is fitted and centred in it)."""
    from PIL import Image
    path = FIG_DIR / f"{name}.png"
    iw, ih = Image.open(path).size
    ar = iw / ih
    if w and h:
        if w / h > ar:
            nw, nh = h * ar, h
        else:
            nw, nh = w, w / ar
        x, y, w, h = x + (w - nw) / 2, y + (h - nh) / 2, nw, nh
    elif w:
        h = w / ar
    else:
        w = h * ar
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    pic.name = name
    return pic


def table(slide, x, y, w, rows, col_w, size=13, header_color=INK, row_h=0.42):
    """Plain table: bold header, thin rules only (no filled boxes)."""
    nr, nc = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    for attr in ("firstRow", "bandRow"):
        tblPr.set(attr, "0")
    style_id = tblPr.find(qn("a:tableStyleId"))
    if style_id is None:
        style_id = tblPr.makeelement(qn("a:tableStyleId"), {})
        tblPr.append(style_id)
    style_id.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"   # "No Style, Table Grid" -> we restyle cells
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.background()
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            runs = val if isinstance(val, list) else [(val, {})]
            p = tf.paragraphs[0]
            for txt, o in [(r, {}) if isinstance(r, str) else r for r in runs]:
                r = p.add_run()
                r.text = txt
                _style_run(r, size=o.get("size", size), color=o.get("color", header_color if i == 0 else INK),
                           bold=o.get("bold", i == 0))
            _cell_borders(cell, top=(i == 0), bottom=True, heavy=(i == 0))
    return shape


def _cell_borders(cell, top=False, bottom=True, heavy=False):
    tcPr = cell._tc.get_or_add_tcPr()
    for side in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for el in tcPr.findall(qn(side)):
            tcPr.remove(el)
    def line(tag, show, width_pt, color):
        ln = tcPr.makeelement(qn(tag), {"w": str(int(width_pt * 12700)) if show else "0"})
        if show:
            fill = ln.makeelement(qn("a:solidFill"), {})
            fill.append(fill.makeelement(qn("a:srgbClr"), {"val": color}))
            ln.append(fill)
        else:
            ln.append(ln.makeelement(qn("a:noFill"), {}))
        return ln
    lines = [line("a:lnL", False, 0, INK), line("a:lnR", False, 0, INK), line("a:lnT", top, 1.5, INK),
             line("a:lnB", bottom, 1.5 if heavy else 0.75, INK if heavy else "C4CAD0")]
    for k, ln in enumerate(lines):     # schema order: borders come before the cell fill
        tcPr.insert(k, ln)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text.strip()
