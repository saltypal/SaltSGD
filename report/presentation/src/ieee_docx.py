"""Low-level writing into the IEEE Access Word template (two columns), used by build_paper.py.

Everything here knows about Word and the template's styles, nothing about the paper's content:
    Writer        appends paragraphs, equations, figures, tables and algorithm boxes before the final section
    front()       fills the template's title block (title, authors, affiliation, abstract, index terms)
    fill_headers  running head and footer with the page number
"""
import copy
import re

from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part

SVG_EXT = "{96DAC541-7B7A-43D3-8B79-37D633B846F1}"
SVG_NS = "http://schemas.microsoft.com/office/drawing/2016/SVG/main"


def attach_svg(doc, run, svg_path):
    """Embed the SVG next to the PNG already in `run`: Word draws the SVG
    (real, selectable text) and older readers fall back to the PNG."""
    if not svg_path.exists():
        return
    part = Part(PackURI(f"/word/media/{svg_path.stem}.svg"), "image/svg+xml",
                svg_path.read_bytes(), doc.part.package)
    rid = doc.part.relate_to(part, RT.IMAGE)
    blip = run._r.xpath(".//a:blip")[0]
    ext_lst = OxmlElement("a:extLst")
    ext = OxmlElement("a:ext")
    ext.set("uri", SVG_EXT)
    svg = blip.makeelement(f"{{{SVG_NS}}}svgBlip", nsmap={"asvg": SVG_NS})
    svg.set(qn("r:embed"), rid)
    ext.append(svg)
    ext_lst.append(ext)
    blip.append(ext_lst)

COL_W, PAGE_W = 3.45, 7.0          # inches: one column, both columns

WPS = "http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
FLOAT_XML = (
    '<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    ' xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"'
    ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
    f' xmlns:wps="{WPS}"><w:drawing>'
    '<wp:anchor distT="0" distB="{gap}" distL="0" distR="0" simplePos="0" relativeHeight="{z}"'
    ' behindDoc="0" locked="0" layoutInCell="1" allowOverlap="0">'
    '<wp:simplePos x="0" y="0"/>'
    '<wp:positionH relativeFrom="margin"><wp:align>center</wp:align></wp:positionH>'
    '<wp:positionV relativeFrom="margin"><wp:align>{valign}</wp:align></wp:positionV>'
    '<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
    '<wp:wrapTopAndBottom/><wp:docPr id="{z}" name="Float {z}"/><wp:cNvGraphicFramePr/>'
    f'<a:graphic><a:graphicData uri="{WPS}"><wps:wsp><wps:cNvSpPr txBox="1"/>'
    '<wps:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
    '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></wps:spPr>'
    '<wps:txbx><w:txbxContent><w:p/></w:txbxContent></wps:txbx>'
    '<wps:bodyPr rot="0" vert="horz" wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t">'
    '<a:spAutoFit/></wps:bodyPr></wps:wsp></a:graphicData></a:graphic></wp:anchor></w:drawing></w:r>')


def run_font(run, size=None, bold=None, italic=None, name=None):
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if name:
        run.font.name = name
        run._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), name)
    return run


def borders(tbl, sides, size=4):
    """Single black rules on the given sides of a table ('top', 'bottom', 'insideH', ...)."""
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        on = side in sides
        e.set(qn("w:val"), "single" if on else "nil")
        if on:
            e.set(qn("w:sz"), str(sides[side] if isinstance(sides, dict) else size))
            e.set(qn("w:color"), "000000")
        b.append(e)
    tbl._tbl.tblPr.append(b)


def shade(cell, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


MARKUP = re.compile(r"(\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})")


def add_rich(p, text, size=None):
    """Add text to paragraph p with light markup: *italic*, _{subscript}, ^{superscript}."""
    for part in MARKUP.split(text):
        if not part:
            continue
        if part.startswith("*") and part.endswith("*") and len(part) > 2:
            run_font(p.add_run(part[1:-1]), size=size, italic=True)
        elif part.startswith(("_{", "^{")):
            r = run_font(p.add_run(part[2:-1]), size=size)
            if part[0] == "_":
                r.font.subscript = True
            else:
                r.font.superscript = True
        else:
            run_font(p.add_run(part), size=size)


def no_numbering(p):
    """Switch off the list numbering a heading style would add, so the label can be written by hand."""
    num = OxmlElement("w:numPr")
    ilvl, nid = OxmlElement("w:ilvl"), OxmlElement("w:numId")
    ilvl.set(qn("w:val"), "0")
    nid.set(qn("w:val"), "0")
    num.append(ilvl)
    num.append(nid)
    p._p.get_or_add_pPr().append(num)
    p.paragraph_format.left_indent = Inches(0)
    p.paragraph_format.first_line_indent = Inches(0)


def fix_widths(tbl, widths_in):
    """Write the column widths into the table grid, the table width and every cell, with a fixed layout,
    so LibreOffice and Word both keep the table inside its column."""
    grid = tbl._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths_in):
        gc.set(qn("w:w"), str(int(w * 1440)))
    pr = tbl._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout", "w:tblInd"):
        for e in pr.findall(qn(tag)):
            pr.remove(e)
    tw = OxmlElement("w:tblW")
    tw.set(qn("w:w"), str(int(sum(widths_in) * 1440)))
    tw.set(qn("w:type"), "dxa")
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    ind = OxmlElement("w:tblInd")
    ind.set(qn("w:w"), "0")
    ind.set(qn("w:type"), "dxa")
    pr.append(tw)
    pr.append(lay)
    pr.append(ind)
    for row in tbl.rows:
        for cell, w in zip(row.cells, widths_in):
            cell.width = Inches(w)


class Writer:
    """Appends blocks before `anchor` (the body's final sectPr)."""

    def __init__(self, doc, anchor):
        self.doc, self.anchor = doc, anchor
        self.floats = 0
        self.shifts = {}                # float number -> paragraphs to move its anchor back (layout tuning)
        self.default_shift = 0
        self.fig_no = 0                 # written by hand: list numbering restarts inside each text box
        self.last_float = None          # (run element, text box, height in inches) of the newest float
        self.text_since = 0             # characters of body text written since that float

    MERGE_TEXT = 9000                   # less text than this between two wide blocks puts them on one page
    MAX_FLOAT_H = 6.5                   # inches: the tallest stack that still fits under the page head

    def wide_float(self, height_in, write):
        """A full-width block floated to the top of the page, so both text columns flow on around it.
        A section break would stop the columns at the block and leave blank space above it."""
        from lxml import etree
        last = self.last_float
        if last and self.text_since < self.MERGE_TEXT and last[2] + height_in <= self.MAX_FLOAT_H:
            run, box, h = last                              # stack under the previous float
            self.last_float = (run, box, h + 0.15 + height_in)
            self._grow(run, self.last_float[2])
            self._write_into(box, write)
            return
        if last and self.text_since < self.MERGE_TEXT:      # would share a page but cannot stack:
            self.section_end(2)                             # sit in the text flow instead, so the two
            write()                                         # floats never cover each other
            self.section_end(1)
            self.text_since = 0
            return
        self.floats += 1
        holder = self.para("", "PARA")
        pf = holder.paragraph_format
        pf.space_after = pf.space_before = Pt(0)
        pf.line_spacing = Pt(1)
        emu = lambda inch: int(inch * 914400)
        xml = FLOAT_XML.format(cx=emu(PAGE_W), cy=emu(height_in), z=1000 + self.floats, gap=emu(0.15),
                                valign="top")   # alternate, so two floats on one page never collide
        run = etree.fromstring(xml)
        holder._p.append(run)
        for _ in range(self.shifts.get(self.floats, self.default_shift)):
            prev = holder._p.getprevious()                  # anchor earlier, so a float cited near a
            while prev is not None and (prev.tag != qn("w:p") or prev.find(".//" + qn("w:t")) is None):
                prev = prev.getprevious()                   # page foot still lands on the fuller page
            if prev is None:
                break
            prev.addprevious(holder._p)
        box = run.find(".//" + qn("w:txbxContent"))
        self.last_float = (run, box, height_in)
        self._write_into(box, write)

    def _write_into(self, box, write):
        sentinel = OxmlElement("w:p")
        box.append(sentinel)
        outer, self.anchor = self.anchor, sentinel          # write the block into the text box
        try:
            write()
        finally:
            box.remove(sentinel)
            self.anchor = outer
            self.text_since = 0
        for p in box.findall(qn("w:p")):                    # the empty paragraph the box was born with
            if len(p) == 0:
                box.remove(p)

    @staticmethod
    def _grow(run, height_in):
        cy = str(int(height_in * 914400))
        for tag in ("wp:extent", "a:ext"):
            run.find(".//" + qn(tag)).set("cy", cy)

    def para(self, text="", style="PARA", align=None, rich=False):
        el = OxmlElement("w:p")
        self.anchor.addprevious(el)
        p = Paragraph(el, self.doc._body)
        p.style = self.doc.styles[style]
        if style.startswith(("H1", "H2")):
            p.paragraph_format.keep_with_next = True
        if align is not None:
            p.alignment = align
        if text:
            add_rich(p, text) if rich else p.add_run(text)
            self.text_since += len(text)
        return p

    def section_end(self, cols):
        """Paragraph that ends the current section; `cols` is the column count of the section just ended."""
        p = self.para("", "PARA")
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = Pt(1)
        sp = copy.deepcopy(self.anchor.getparent().find(qn("w:sectPr")))
        for e in sp.findall(qn("w:pgNumType")):
            sp.remove(e)
        typ = sp.find(qn("w:type"))
        if typ is None:
            typ = OxmlElement("w:type")
            sp.insert(0, typ)
        typ.set(qn("w:val"), "continuous")
        c = sp.find(qn("w:cols"))
        if cols == 1:
            c.attrib.pop(qn("w:num"), None)
        p._p.get_or_add_pPr().append(sp)

    # ---------------------------------------------------------------------------------------- blocks
    def equation(self, text, number):
        ep = self.para("", "Equation")
        ep.paragraph_format.left_indent = Inches(0)
        ts = ep.paragraph_format.tab_stops
        ts.add_tab_stop(Emu(4584 * 635), WD_TAB_ALIGNMENT.CLEAR)
        ts.add_tab_stop(Inches(COL_W / 2), WD_TAB_ALIGNMENT.CENTER)
        ts.add_tab_stop(Inches(COL_W), WD_TAB_ALIGNMENT.RIGHT)
        ep.add_run("\t")
        add_rich(ep, text)
        ep.add_run(f"\t({number})")
        return ep

    def figure(self, path, caption, wide):
        if wide:
            from PIL import Image
            w, h = Image.open(path).size
            lines = len(re.sub(r"[*_^{}]", "", caption)) // 150 + 1
            height = PAGE_W * h / w + 0.08 + 0.14 * lines
            return self.wide_float(height, lambda: self._figure_body(path, caption, PAGE_W))
        self._figure_body(path, caption, COL_W)

    def _figure_body(self, path, caption, width):
        p = self.para("", "Figure Caption")
        run = p.add_run()
        run.add_picture(str(path), width=Inches(width))
        attach_svg(self.doc, run, path.with_suffix(".svg"))
        p.paragraph_format.keep_with_next = True
        cp = self.para("", "Fig Caption")
        cp.paragraph_format.keep_together = True
        no_numbering(cp)
        self.fig_no += 1
        label = cp.add_run(f"FIGURE {self.fig_no}.  ")
        label.font.color.rgb = RGBColor(0x00, 0x62, 0x9B)
        add_rich(cp, caption)

    def table(self, number_text, caption, rows, widths, wide, font=7.5):
        if wide:
            per_line = [max(len(c) / (60 * w / sum(widths)) for c, w in zip(r, widths)) for r in rows]
            height = 0.45 + sum(0.16 * max(1, round(n + 0.49)) for n in per_line)
            return self.wide_float(height, lambda: self._table_body(number_text, caption, rows, widths, True, font))
        self._table_body(number_text, caption, rows, widths, False, font)

    def _table_body(self, number_text, caption, rows, widths, wide, font):
        t1 = self.para(number_text, "Table Title")
        t1.paragraph_format.keep_with_next = True
        t2 = self.para(caption, "Table Title")
        t2.paragraph_format.keep_with_next = True
        total = PAGE_W if wide else COL_W
        scale = total / sum(widths)
        tbl = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        self.anchor.addprevious(tbl._tbl)
        tbl.autofit = False
        if wide:
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        borders(tbl, {"top": 8, "bottom": 8, "insideH": 2})
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                c = tbl.cell(i, j)
                c.width = Inches(widths[j] * scale)
                p = c.paragraphs[0]
                p.style = self.doc.styles["Normal"]
                pf = p.paragraph_format
                pf.space_after, pf.space_before, pf.line_spacing = Pt(1), Pt(1), 1.0
                add_rich(p, val, size=font)
                pf.keep_together = True
                pf.keep_with_next = i < len(rows) - 1      # keep the whole table in one column
                if i == 0:
                    for r in p.runs:
                        r.font.bold = True
                    shade(c, "E7E6E6")
        fix_widths(tbl, [w * scale for w in widths])
        for row in tbl.rows:                               # a row never breaks across columns
            trpr = row._tr.get_or_add_trPr()
            trpr.append(OxmlElement("w:cantSplit"))
        sp = self.para("", "PARA")
        sp.paragraph_format.space_after = Pt(2)

    def algorithm(self, title, lines):
        """A boxed algorithm in one column: bold title row, then numbered lines in a small font."""
        tbl = self.doc.add_table(rows=2, cols=1)
        self.anchor.addprevious(tbl._tbl)
        tbl.autofit = False
        borders(tbl, {"top": 10, "bottom": 10, "insideH": 4})
        head = tbl.cell(0, 0)
        head.width = Inches(COL_W)
        p = head.paragraphs[0]
        p.style = self.doc.styles["Normal"]
        add_rich(p, title, size=8)
        for r in p.runs[:1]:
            r.font.bold = True
        fix_widths(tbl, [COL_W])
        body = tbl.cell(1, 0)
        first = True
        n = 0
        for line in lines:
            p = body.paragraphs[0] if first else body.add_paragraph()
            first = False
            p.style = self.doc.styles["Normal"]
            pf = p.paragraph_format
            pf.space_after, pf.space_before, pf.line_spacing = Pt(0), Pt(0), 1.0
            depth = len(line) - len(line.lstrip(" "))
            text = line.strip()
            numbered = not text.startswith(("Input", "Output", "Parameters"))
            if numbered:
                n += 1
            pf.left_indent = Inches(0.22 + 0.16 * (depth // 2))
            pf.first_line_indent = Inches(-0.22) if numbered else Inches(-0.22)
            run_font(p.add_run(f"{n:>2}: " if numbered else "     "), size=7.5)
            add_rich(p, text, size=7.5)
        sp = self.para("", "PARA")
        sp.paragraph_format.space_after = Pt(4)

    def bullets(self, items):
        for it in items:
            p = self.para("", "PARA_Indent")
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.first_line_indent = Inches(-0.17)
            add_rich(p, "•  " + it)


# -------------------------------------------------------------------------------------------- title block
def set_runs(p, texts):
    """Put texts into the first runs of p and empty the rest."""
    for i, r in enumerate(p.runs):
        r.text = texts[i] if i < len(texts) else ""


def front(doc, title, authors, affiliation, corresponding, funding, abstract, keywords, date_line):
    """Fill the template's title block. `authors` is a list of names, all with affiliation 1."""
    P = doc.paragraphs
    set_runs(P[0], [date_line])
    P[1]._p.getparent().remove(P[1]._p)
    set_runs(P[2], [title])
    au = P[3]
    for r in au.runs[1:]:
        r._r.getparent().remove(r._r)
    au.runs[0].text = authors[0]
    for i, name in enumerate(authors):
        if i:
            au.add_run((", " if i < len(authors) - 1 else ", and ") + name)
        au.add_run("1").font.superscript = True
    set_runs(P[4], ["1", affiliation])
    for q in (P[5], P[6]):
        q._p.getparent().remove(q._p)
    set_runs(P[7], [corresponding])
    set_runs(P[8], [funding])
    set_runs(P[9], ["ABSTRACT", " ", abstract])
    it = P[10]
    set_runs(it, ["INDEX TERMS", " ", keywords + "."])
    for h in it._p.findall(qn("w:hyperlink")):
        it._p.remove(h)


def clear_body_after(doc, heading_text):
    """Remove every body element from the paragraph `heading_text` up to (not including) the final sectPr.
    Returns the final sectPr, before which new content is written."""
    body = doc.element.body
    P = doc.paragraphs
    start = next(i for i, p in enumerate(P) if p.text.strip() == heading_text)
    kids = list(body)
    final = body.find(qn("w:sectPr"))
    for el in kids[kids.index(P[start]._p):]:
        if el is not final:
            body.remove(el)
    return final


# -------------------------------------------------------------------------------------------- page furniture
def page_field(run):
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), " PAGE ")
    fld.append(copy.deepcopy(run._r))
    run._r.addprevious(fld)
    run._r.getparent().remove(run._r)


def link_default_header(doc, rel_id="rId12"):
    final = doc.element.body.find(qn("w:sectPr"))
    hdr = OxmlElement("w:headerReference")
    hdr.set(qn("w:type"), "default")
    hdr.set("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", rel_id)
    final.insert(0, hdr)


def fill_headers(doc, footer_left, author_head, short_title):
    seen = set()
    for sec in doc.sections:
        ft = sec.footer
        if id(ft.part) not in seen:
            seen.add(id(ft.part))
            for p in ft.paragraphs:
                if not p.runs:
                    continue
                for el in list(p._p):
                    if el.tag != qn("w:pPr"):
                        p._p.remove(el)
                ppr = p._p.get_or_add_pPr()
                for t in ppr.findall(qn("w:tabs")):
                    ppr.remove(t)
                p.paragraph_format.tab_stops.add_tab_stop(Inches(PAGE_W), WD_TAB_ALIGNMENT.RIGHT)
                a = p.add_run(footer_left)
                p.add_run("\t")
                b = p.add_run("1")
                for r in (a, b):
                    r.font.size = Pt(8)
                page_field(b)
        for p in sec.header.paragraphs:
            for r in p.runs:
                if r.text.startswith("Author Name"):
                    r.text = author_head
                elif r.text.startswith("Preparation of Papers"):
                    r.text = short_title
