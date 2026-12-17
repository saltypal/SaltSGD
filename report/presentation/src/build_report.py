"""Build the written report from the department template.

    python build_report.py TEMPLATE.docx [pages.json]

Fills the cover, abstract, contents, list of figures and tables, the five chapters and the references.
Page numbers in the contents come from pages.json (written by find_pages() after a PDF render); without it
they are left as '00'. Times New Roman everywhere.
"""
import copy
import json
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import report_content as RC
from style import DECK_DIR, FIG_DIR, PROJECT

OUT = DECK_DIR.parent / "HPC - AID - Team 10.docx"
TNR = "Times New Roman"
W = qn
PARENT = [None]


# ----------------------------------------------------------------------------------------- low level

PPR_ORDER = ("pStyle keepNext keepLines pageBreakBefore framePr widowControl numPr suppressLineNumbers pBdr shd tabs "
             "suppressAutoHyphens kinsoku wordWrap overflowPunct topLinePunct autoSpaceDE autoSpaceDN bidi "
             "adjustRightInd snapToGrid spacing ind contextualSpacing mirrorIndents suppressOverlap jc textDirection "
             "textAlignment textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange").split()
TBLPR_ORDER = ("tblStyle tblpPr tblOverlap bidiVisual tblStyleRowBandSize tblStyleColBandSize tblW jc tblCellSpacing "
               "tblInd tblBorders shd tblLayout tblCellMar tblLook").split()


def put(parent, el, order=PPR_ORDER):
    """Insert el into parent at its schema position."""
    name = el.tag.split("}")[1]
    rank = order.index(name)
    for child in parent:
        cn = child.tag.split("}")[1]
        if cn in order and order.index(cn) > rank:
            child.addprevious(el)
            return el
    parent.append(el)
    return el

def font(run, size=12, bold=False, italic=False):
    run.font.name = TNR
    rpr = run._r.get_or_add_rPr()
    rf = rpr.find(W("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(W(a), TNR)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    return run


def new_p(anchor, text="", size=12, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
          line=1.5, before=0, after=6, keep_next=False):
    """New paragraph inserted before `anchor` (an lxml element)."""
    p_el = OxmlElement("w:p")
    anchor.addprevious(p_el)
    from docx.text.paragraph import Paragraph
    p = Paragraph(p_el, PARENT[0])
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing = line
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.keep_with_next = keep_next
    if text:
        font(p.add_run(text), size, bold, italic)
    return p


def outline(p, level):
    ppr = p._p.get_or_add_pPr()
    o = OxmlElement("w:outlineLvl")
    o.set(W("w:val"), str(level))
    put(ppr, o)


def right_tab_leader(p, pos_in=5.75):
    ppr = p._p.get_or_add_pPr()
    tabs = OxmlElement("w:tabs")
    t = OxmlElement("w:tab")
    t.set(W("w:val"), "right")
    t.set(W("w:leader"), "dot")
    t.set(W("w:pos"), str(int(pos_in * 1440)))
    tabs.append(t)
    put(ppr, tabs)


def page_break_before(p):
    p.paragraph_format.page_break_before = True


def field(p, instr, size=12):
    """Simple field (PAGE)."""
    r = p.add_run()
    font(r, size)
    for kind, txt in (("begin", None), (None, instr), ("separate", None), (None, "1"), ("end", None)):
        if kind:
            fc = OxmlElement("w:fldChar")
            fc.set(W("w:fldCharType"), kind)
            r._r.append(fc)
        elif txt == instr:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = f" {instr} "
            r._r.append(it)
        else:
            t = OxmlElement("w:t")
            t.text = txt
            r._r.append(t)


# ----------------------------------------------------------------------------------------- cover
def _set_line(par, text):
    ts = par.findall(".//" + W("w:t"))
    if not ts:
        return
    ts[0].text = text
    for t in ts[1:]:
        t.text = ""


def fill_cover(body):
    for par in body.iter(W("w:p")):
        if par.find(W("w:pPr") + "/" + W("w:sectPr")) is not None:
            continue
        txt = "".join(t.text or "" for t in par.findall(".//" + W("w:t")))
        direct = [t for t in par.findall(W("w:r") + "/" + W("w:t"))]
        if txt.strip() == "Project Title" and direct:
            _set_line(par, RC.TITLE)
            for r in par.findall(W("w:r")):
                rpr = r.find(W("w:rPr"))
                if rpr is not None:
                    for sz in ("w:sz", "w:szCs"):
                        e = rpr.find(W(sz))
                        if e is not None:
                            e.set(W("w:val"), "30")
        for k in (1, 2, 3):
            if f"Name{k}" in txt and direct:
                sid, name = RC.TEAM[k - 1]
                # ID before the tab, name after it
                seen_tab, first_id, first_name = False, True, True
                for el in par.iter(W("w:t"), W("w:tab")):
                    if el.tag == W("w:tab"):
                        seen_tab = True
                        continue
                    if not seen_tab:
                        if first_id and "BL" in (el.text or ""):
                            el.text, first_id = sid, False
                        elif not first_id:
                            el.text = ""
                    else:
                        el.text, first_name = (name, False) if first_name else ("", False)


def fill_abstract(body, kids):
    """kids[18] is the placeholder paragraph; 19..36 are blank spacers."""
    anchor = kids[18]
    for txt in RC.ABSTRACT:
        new_p(anchor, txt, line=1.5, after=10)
    for el in kids[18:37]:
        body.remove(el)
    p = new_p(kids[37], "Keywords: parallel SGD; MPI; 2D process grid; local SGD; adaptive averaging; cloud computing",
              italic=True, before=6)


# ----------------------------------------------------------------------------------------- front lists
def toc_line(anchor, text, page, indent=0.0, bold=False, size=12):
    p = new_p(anchor, "", align=WD_ALIGN_PARAGRAPH.LEFT, line=1.15, after=4)
    p.paragraph_format.left_indent = Inches(indent)
    right_tab_leader(p)
    font(p.add_run(text), size, bold)
    font(p.add_run("\t" + str(page)), size, bold)
    return p


def build_front(anchor, pages):
    pg = lambda key: pages.get(key, "00")
    h = new_p(anchor, "TABLE OF CONTENTS", 16, True, align=WD_ALIGN_PARAGRAPH.CENTER, after=14)
    q = new_p(anchor, "", align=WD_ALIGN_PARAGRAPH.LEFT, after=6)
    right_tab_leader(q)
    q._p.pPr.find(W("w:tabs"))[0].set(W("w:leader"), "none")
    font(q.add_run("\tPage No."), 12, True)
    toc_line(anchor, "ABSTRACT", pg("ABSTRACT"), bold=True)
    toc_line(anchor, "LIST OF FIGURES", pg("LIST OF FIGURES"), bold=True)
    toc_line(anchor, "LIST OF TABLES", pg("LIST OF TABLES"), bold=True)
    for b in RC.C:
        if b[0] == "chapter":
            toc_line(anchor, f"CHAPTER {b[1]} – {b[2]}", pg(f"CH{b[1]}"), bold=True)
        elif b[0] == "h2":
            toc_line(anchor, b[1].upper(), pg(b[1]), indent=0.35)
    toc_line(anchor, "REFERENCES", pg("REFERENCES"), bold=True)

    for title, kind in (("LIST OF FIGURES", "fig"), ("LIST OF TABLES", "table")):
        h = new_p(anchor, title, 16, True, align=WD_ALIGN_PARAGRAPH.CENTER, after=14)
        page_break_before(h)
        for b in RC.C:
            if b[0] == kind:
                cap = b[3] if kind == "fig" else b[3]
                num, rest = cap.split(":", 1)
                p = toc_line(anchor, f"{num.split()[1]}  {rest.strip()}", pg(num))
                p.paragraph_format.left_indent = Inches(0.6)
                p.paragraph_format.first_line_indent = Inches(-0.6)


# ----------------------------------------------------------------------------------------- body blocks
def caption(anchor, cap, after=12, before=4):
    num, rest = cap.split(":", 1)
    p = new_p(anchor, "", align=WD_ALIGN_PARAGRAPH.CENTER, line=1.0, before=before, after=after)
    font(p.add_run(num + ":"), 11, True)
    font(p.add_run(rest), 11)
    return p


def bullets(anchor, items):
    for it in items:
        p = new_p(anchor, "", line=1.5, after=3)
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        ppr = p._p.get_or_add_pPr()
        tabs = OxmlElement("w:tabs")
        t = OxmlElement("w:tab")
        t.set(W("w:val"), "left")
        t.set(W("w:pos"), str(int(0.35 * 1440)))
        tabs.append(t)
        put(ppr, tabs)
        font(p.add_run("•\t"), 12)
        font(p.add_run(it), 12)


def _borders(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(W("w:val"), "single")
        e.set(W("w:sz"), "4")
        e.set(W("w:color"), "000000")
        b.append(e)
    put(tblPr, b, TBLPR_ORDER)


def table(doc, anchor, rows, widths, cap):
    caption(anchor, cap, after=4, before=8).paragraph_format.keep_with_next = True
    tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
    anchor.addprevious(tbl._tbl)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _borders(tbl)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.width = Inches(widths[j])
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.line_spacing = 1.0
            font(p.add_run(val), 11, bold=(i == 0))
            if i == 0:
                shd = OxmlElement("w:shd")
                shd.set(W("w:val"), "clear")
                shd.set(W("w:color"), "auto")
                shd.set(W("w:fill"), "E7E6E6")
                c._tc.get_or_add_tcPr().append(shd)
            if i < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
    new_p(anchor, "", line=1.0, after=4)


def figure(anchor, name, w, cap, folder):
    path = (PROJECT / "figures" if folder == "figures" else FIG_DIR) / f"{name}.png"
    p = new_p(anchor, "", align=WD_ALIGN_PARAGRAPH.CENTER, line=1.0, before=6, after=0, keep_next=True)
    p.add_run().add_picture(str(path), width=Inches(min(w, 5.75)))
    caption(anchor, cap)


def chapter_head(anchor, n, title):
    new_p(anchor, f"CHAPTER - {n}", 16, True, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.5, after=0, keep_next=True)
    p = new_p(anchor, title, 16, True, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.5, after=18, keep_next=True)
    outline(p, 0)


def section_break(anchor, proto):
    """Paragraph that ends the current section with a copy of the body section properties."""
    p = new_p(anchor, "", line=1.0, after=0)
    sp = copy.deepcopy(proto)
    for e in sp.findall(W("w:pgNumType")):
        sp.remove(e)
    put(p._p.get_or_add_pPr(), sp)
    return sp


def body(doc, anchor, final_sect):
    first = True
    for b in RC.C:
        k = b[0]
        if k == "chapter":
            if not first:
                section_break(anchor, final_sect)
            first_chapter_sect = None
            chapter_head(anchor, b[1], b[2])
            first = False
        elif k == "h2":
            p = new_p(anchor, b[1], 16, True, align=WD_ALIGN_PARAGRAPH.LEFT, before=12, after=6, keep_next=True)
            outline(p, 1)
        elif k == "p":
            new_p(anchor, b[1])
        elif k == "bullets":
            bullets(anchor, b[1])
        elif k == "eq":
            new_p(anchor, b[1], 12, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=8)
        elif k == "fig":
            figure(anchor, b[1], b[2], b[3], b[4])
        elif k == "table":
            table(doc, anchor, b[1], b[2], b[3])
    section_break(anchor, final_sect)
    p = new_p(anchor, "REFERENCES", 16, True, align=WD_ALIGN_PARAGRAPH.CENTER, after=18)
    outline(p, 0)
    for i, ref in enumerate(RC.REFERENCES, 1):
        q = new_p(anchor, "", line=1.15, after=8, align=WD_ALIGN_PARAGRAPH.LEFT)
        q.paragraph_format.left_indent = Inches(0.45)
        q.paragraph_format.first_line_indent = Inches(-0.45)
        font(q.add_run(f"[{i}]\t{ref}"), 12)


# ----------------------------------------------------------------------------------------- headers, footers
HEADERS = [f"Chapter {b[1]}: {b[2].title()}" for b in RC.C if b[0] == "chapter"] + ["References"]


def headers_footers(doc):
    secs = doc.sections
    for si, sec in enumerate(secs[:2]):       # front matter: roman page numbers from a PAGE field
        sp = sec._sectPr
        pn = sp.find(W("w:pgNumType"))
        if pn is None:
            pn = OxmlElement("w:pgNumType")
            sp.find(W("w:cols")).addprevious(pn)
        pn.set(W("w:fmt"), "lowerRoman")
        for fi, ft in enumerate((sec.footer, sec.first_page_footer)):
            ft.is_linked_to_previous = False
            q = ft.paragraphs[0]
            for e in list(q._p):
                if e.tag != W("w:pPr"):
                    q._p.remove(e)
            for extra in ft.paragraphs[1:]:
                extra._p.getparent().remove(extra._p)
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if not (si == 0 and fi == 1):
                field(q, "PAGE", 12)
    body_secs = secs[2:]
    # page numbers restart at 1 at chapter 1 only
    s0 = body_secs[0]._sectPr
    pn = OxmlElement("w:pgNumType")
    pn.set(W("w:start"), "1")
    s0.find(W("w:cols")).addprevious(pn)
    for sec, text in zip(body_secs, HEADERS):
        sec.different_first_page_header_footer = False
        h = sec.header
        h.is_linked_to_previous = False
        p = h.paragraphs[0]
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        font(p.add_run(text), 11, italic=True)
        _bottom_rule(p)
    # one footer part shared by all body sections: department left, page number right
    f = body_secs[0].footer
    p = f.paragraphs[0]
    for extra in f.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    for r in list(p._p):
        if r.tag != W("w:pPr"):
            p._p.remove(r)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    right_tab_leader(p)
    p._p.pPr.find(W("w:tabs"))[0].set(W("w:leader"), "none")
    font(p.add_run("Dept. of CSE, ASC, Bengaluru"), 11)


def _bottom_rule(p):
    ppr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", "6"), ("w:space", "1"), ("w:color", "000000")):
        b.set(W(k), v)
    bdr.append(b)
    put(ppr, bdr)


# ----------------------------------------------------------------------------------------- main
def build(template, pages):
    doc = Document(template)
    PARENT[0] = doc._body
    st = doc.styles["Normal"]
    st.font.name = TNR
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(W("w:eastAsia"), TNR)
    b = doc.element.body
    kids = list(b)
    final_sect = kids[139]
    fill_cover(b)
    # body: drop template guidance 57..138, add chapters before the final sectPr
    for el in kids[57:139]:
        b.remove(el)
    body(doc, final_sect, final_sect)
    # front lists: replace 38..55, keep the section paragraph 56
    for el in kids[38:56]:
        b.remove(el)
    build_front(kids[56], pages)
    fill_abstract(b, kids)
    pn = final_sect.find(W("w:pgNumType"))
    if pn is not None:
        final_sect.remove(pn)
    headers_footers(doc)
    doc.core_properties.title = RC.TITLE
    doc.core_properties.author = "HPC - AID - Team 10"
    doc.save(OUT)
    print(OUT)


def find_pages(pdf_text_pages):
    """pdf_text_pages: list of page strings from pdftotext. Returns key -> printed page number."""
    out = {}
    norm = lambda s: re.sub(r"\s+", " ", s)
    pages = [norm(t) for t in pdf_text_pages]
    body0 = next(i for i, t in enumerate(pages) if "CHAPTER - 1" in t)
    lof = next(i for i, t in enumerate(pages) if t.strip().startswith("LIST OF FIGURES"))
    lot = next(i for i, t in enumerate(pages) if t.strip().startswith("LIST OF TABLES"))
    roman = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"]
    out["ABSTRACT"], out["LIST OF FIGURES"], out["LIST OF TABLES"] = roman[1], roman[lof], roman[lot]  # cover is i

    def where(s, start=body0):
        for i in range(start, len(pages)):
            if norm(s) in pages[i]:
                return i - body0 + 1
        return "00"
    for blk in RC.C:
        if blk[0] == "chapter":
            out[f"CH{blk[1]}"] = where(f"CHAPTER - {blk[1]}")
        elif blk[0] == "h2":
            out[blk[1]] = where(blk[1])
        elif blk[0] in ("fig", "table"):
            num = blk[3].split(":")[0]
            out[num] = where(num + ":")
    out["REFERENCES"] = where("REFERENCES")
    return out


if __name__ == "__main__":
    pages = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
    build(sys.argv[1], pages)
