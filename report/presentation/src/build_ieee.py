"""Build the report in the IEEE Access template (two columns).

    python build_ieee.py "IEEE Access-Template-2024.docx"      ->  ../../HPC - AID - Team 10 (IEEE).docx

Keeps the template's title block, header, footer and paragraph styles; replaces everything after the index terms with
report_content.py. Figures and tables are numbered Fig. 1.., TABLE I.. in order; wide ones span both columns.
"""
import copy
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Pt
from docx.text.paragraph import Paragraph

import report_content as RC
from style import DECK_DIR, FIG_DIR, PROJECT

OUT = DECK_DIR.parent / "HPC - AID - Team 10 (IEEE).docx"
COL_W, PAGE_W = 3.4, 6.9           # inches: one column, both columns
SPAN_ASPECT = 1.9                   # figures wider than this (w/h) span both columns
AUTHORS = ["Satya Srinivas Paladugu", "Roydon Vilber Rodrigues", "Prithvi S"]
GUIDE = "Dr. K Dinesh Kumar"
AFFIL = ("Department of Artificial Intelligence and Data Science, Amrita School of Computing, "
         "Amrita Vishwa Vidyapeetham, Bengaluru 560035, India")
KEYWORDS = ("adaptive averaging, cloud computing, distributed training, local SGD, message passing interface (MPI), "
            "process grid, stochastic gradient descent")
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


# ------------------------------------------------------------------------------------------ extra figures
def insert_extras():
    """Rank-to-grid and collectives figures (made for the slides) go into the methodology."""
    def after(pred, blocks):
        i = next(i for i, b in enumerate(RC.C) if pred(b))
        RC.C[i + 1:i + 1] = blocks
    after(lambda b: b[0] == "fig" and b[1] == "m_grid2d", [
        ("p", "Figure 3.10 shows how the eight ranks of four machines with two processes each land on a 4 × 2 grid. The "
              "grid row of a rank is the rank divided by C, rounded down, and its column is the rank modulo C. Because "
              "C equals the number of processes per machine, every row is one machine, and MPICH places consecutive "
              "ranks on the same machine."),
        ("fig", "m_rank_grid", 3.4, "Figure 3.10: Rank-to-grid mapping for 4 machines × 2 processes (grid 4 × 2)", None)])
    after(lambda b: b[0] == "table" and b[3].startswith("Table 3.1"), [
        ("p", "Figure 3.11 shows the two Allreduce calls with small numbers: the feature team adds partial tables "
              "cell by cell, and the sample team adds its copies of a weight block and divides by R. It also "
              "contrasts Allreduce with Allgather, Reduce and Bcast for three ranks holding 1, 3 and 5."),
        ("fig", "m_collectives", 6.9, "Figure 3.11: The two Allreduce calls and how Allreduce differs from "
                                      "Allgather, Reduce and Bcast", None)])


insert_extras()


# ------------------------------------------------------------------------------------------ numbering of the text
def plan():
    """Return (fig_no, tab_no, sec_ref) maps from the old 'x.y' labels to new numbers."""
    figs, tabs, secs, ci, hi = {}, {}, {}, 0, 0
    for b in RC.C:
        if b[0] == "chapter":
            ci, hi = b[1], 0
        elif b[0] == "h2":
            hi += 1
            secs[b[1].split(" ", 1)[0]] = f"{ROMAN[ci - 1]}-{chr(64 + hi)}"
        elif b[0] == "fig":
            figs[b[3].split(":")[0].split()[1]] = len(figs) + 1
        elif b[0] == "table":
            tabs[b[3].split(":")[0].split()[1]] = len(tabs) + 1
    return figs, tabs, secs


FIGS, TABS, SECS = plan()


def fix_refs(t):
    t = re.sub(r"Figure (\d+\.\d+)", lambda m: f"Fig. {FIGS[m.group(1)]}", t)
    t = re.sub(r"Table (\d+\.\d+)", lambda m: f"Table {ROMAN[TABS[m.group(1)] - 1]}", t)
    t = t.replace("This chapter", "This section")
    t = re.sub(r"Section (\d+\.\d+)", lambda m: f"Section {SECS[m.group(1)]}", t)
    return t


# ------------------------------------------------------------------------------------------ low level
def run_font(run, size=None, bold=None, italic=None):
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    return run


class Writer:
    def __init__(self, doc, anchor):
        self.doc, self.anchor, self.n_eq = doc, anchor, 0

    def para(self, text="", style="PARA", align=None):
        el = OxmlElement("w:p")
        self.anchor.addprevious(el)
        p = Paragraph(el, self.doc._body)
        p.style = self.doc.styles[style]
        if style.startswith(("H1", "H2")):
            p.paragraph_format.keep_with_next = True
        if align is not None:
            p.alignment = align
        if text:
            p.add_run(text)
        return p

    def section_end(self, cols):
        """Paragraph that ends the current section; `cols` is the column count of the section just ended."""
        p = self.para("", "PARA")
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(1)
        sp = copy.deepcopy(self.anchor.getparent().find(qn("w:sectPr")))
        for tag in ("w:pgNumType",):
            for e in sp.findall(qn(tag)):
                sp.remove(e)
        c = sp.find(qn("w:cols"))
        if cols == 1:
            c.attrib.pop(qn("w:num"), None)
        p._p.get_or_add_pPr().append(sp)


# ------------------------------------------------------------------------------------------ blocks
def add_figure(w, name, cap, folder, state):
    path = (PROJECT / "figures" if folder == "figures" else FIG_DIR) / f"{name}.png"
    from PIL import Image
    iw, ih = Image.open(path).size
    wide = iw / ih >= SPAN_ASPECT
    if wide:
        w.section_end(2)
    p = w.para("", "Figure Caption")
    p.add_run().add_picture(str(path), width=Inches(PAGE_W if wide else COL_W))
    p.paragraph_format.keep_with_next = True
    n = FIGS[cap.split(":")[0].split()[1]]
    text = fix_refs(cap.split(":", 1)[1].strip())
    cp = w.para("", "Fig Caption")
    cp.add_run(text)
    if wide:
        w.section_end(1)


def add_table(w, rows, widths, cap):
    n = TABS[cap.split(":")[0].split()[1]]
    wide = len(rows[0]) >= 4 or max(len(c) for r in rows for c in r) > 45
    if wide:
        w.section_end(2)
    t1 = w.para(f"TABLE {ROMAN[n - 1]}", "Table Title")
    t1.paragraph_format.keep_with_next = True
    t2 = w.para(fix_refs(cap.split(":", 1)[1].strip()), "Table Title")
    t2.paragraph_format.keep_with_next = True
    total = PAGE_W if wide else COL_W
    scale = total / sum(widths)
    tbl = w.doc.add_table(rows=len(rows), cols=len(rows[0]))
    w.anchor.addprevious(tbl._tbl)
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:color"), "000000")
        b.append(e)
    tblPr.append(b)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.width = Inches(widths[j] * scale)
            p = c.paragraphs[0]
            p.style = w.doc.styles["Normal"]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.line_spacing = 1.0
            run_font(p.add_run(fix_refs(val)), size=8, bold=(i == 0))
            if i == 0:
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:fill"), "E7E6E6")
                c._tc.get_or_add_tcPr().append(shd)
    sp = w.para("", "PARA")
    sp.paragraph_format.space_after = Pt(2)
    if wide:
        w.section_end(1)


def add_bullets(w, items):
    for it in items:
        p = w.para("", "PARA_Indent")
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.17)
        p.add_run("•  " + fix_refs(it))


def add_body(w):
    first_para, after_h1, new_ch = True, False, False
    for b in RC.C:
        k = b[0]
        if k == "chapter":
            w.para(b[2], "H1_List (No Space)" if b[1] == 1 else "H1_List (Space)")
            first_para, after_h1, new_ch = True, True, True
        elif k == "h2":
            w.para(b[1].split(" ", 1)[1], "H2_First" if new_ch else "H2_Cont")
            new_ch, first_para = False, True
        elif k == "p":
            w.para(fix_refs(b[1]), "PARA" if first_para else "PARA_Indent")
            first_para = False
        elif k == "bullets":
            add_bullets(w, b[1])
            first_para = False
        elif k == "eq":
            w.n_eq += 1
            ep = w.para(f"\t{b[1]}\t({w.n_eq})", "Equation")
            ep.paragraph_format.left_indent = Inches(0)
            ts = ep.paragraph_format.tab_stops
            ts.add_tab_stop(Emu(4584 * 635), WD_TAB_ALIGNMENT.CLEAR)
            ts.add_tab_stop(Inches(1.6), WD_TAB_ALIGNMENT.CENTER)
            ts.add_tab_stop(Inches(3.4), WD_TAB_ALIGNMENT.RIGHT)
        elif k == "fig":
            add_figure(w, b[1], b[3], b[4], None)
        elif k == "table":
            add_table(w, b[1], b[2], b[3])
        if k != "chapter" and k != "h2":
            after_h1 = False
    # acknowledgment and references
    w.para("ACKNOWLEDGMENT", "H1")
    w.para(f"The authors thank {GUIDE} for guiding this project, and Amrita School of Computing, Bengaluru, for the "
           "course on high-performance and cloud computing in which it was carried out.", "PARA")
    w.para("REFERENCES", "H1")
    for ref in RC.REFERENCES:
        w.para(ref, "References")


# ------------------------------------------------------------------------------------------ title block
def set_runs(p, texts):
    """Put texts into the first runs of p and empty the rest."""
    for i, r in enumerate(p.runs):
        r.text = texts[i] if i < len(texts) else ""


def front(doc):
    P = doc.paragraphs
    set_runs(P[0], ["Submitted December 2026."])
    P[1]._p.getparent().remove(P[1]._p)
    set_runs(P[2], [RC.TITLE])
    # authors: names with superscript affiliation numbers
    au = P[3]
    for r in au.runs[1:]:
        r._r.getparent().remove(r._r)
    sup = copy.deepcopy(au.runs[0]._r)
    names = [(n, "1") for n in AUTHORS] + [(GUIDE, "1")]
    au.runs[0].text = names[0][0]
    for i, (n, a) in enumerate(names):
        if i:
            r = au.add_run((", " if i < len(names) - 1 else ", and ") + n)
        else:
            r = None
        s = au.add_run(a)
        s.font.superscript = True
    set_runs(P[4], ["1", AFFIL])
    for q in (P[5], P[6]):
        q._p.getparent().remove(q._p)
    set_runs(P[7], ["Corresponding author: Satya Srinivas Paladugu."])
    set_runs(P[8], ["This work is the High Performance Computing course project of the Department of Artificial "
                    f"Intelligence and Data Science, carried out under the guidance of {GUIDE}."])
    ab = P[9]
    set_runs(ab, ["ABSTRACT", " ", RC.ABSTRACT[1]])
    it = P[10]
    set_runs(it, ["INDEX TERMS", " ", KEYWORDS + "."])
    for h in it._p.findall(qn("w:hyperlink")):
        it._p.remove(h)


def page_field(run):
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), " PAGE ")
    r = copy.deepcopy(run._r)
    fld.append(r)
    run._r.addprevious(fld)
    run._r.getparent().remove(run._r)


def tidy_footers(doc):
    final = doc.element.body.find(qn("w:sectPr"))
    hdr = OxmlElement("w:headerReference")
    hdr.set(qn("w:type"), "default")
    hdr.set("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "rId12")
    final.insert(0, hdr)


def fill_headers(doc):
    seen = set()
    for sec in doc.sections:
        ft = sec.footer
        if id(ft.part) not in seen:
            seen.add(id(ft.part))
            for p in ft.paragraphs:
                runs = p.runs
                if not runs:
                    continue
                proto = copy.deepcopy(runs[0]._r)
                for el in list(p._p):
                    if el.tag != qn("w:pPr"):
                        p._p.remove(el)
                ppr = p._p.get_or_add_pPr()
                for t in ppr.findall(qn("w:tabs")):
                    ppr.remove(t)
                p.paragraph_format.tab_stops.add_tab_stop(Inches(6.95), WD_TAB_ALIGNMENT.RIGHT)
                a = p.add_run("HPC PROJECT, 2026")
                p.add_run("\t")
                b = p.add_run("1")
                for r in (a, b):
                    r.font.size = Pt(8)
                page_field(b)
        for p in sec.header.paragraphs:
            for r in p.runs:
                if r.text.startswith("Author Name"):
                    r.text = "Paladugu et al."
                elif r.text.startswith("Preparation of Papers"):
                    r.text = "2D Parallel SGD with Adaptive Averaging on a CPU Cluster"


def main(template):
    doc = Document(template)
    body = doc.element.body
    front(doc)
    P = doc.paragraphs
    # first paragraph of the body = the 'INTRODUCTION' heading; the title block ends at the section break before it
    start = next(i for i, p in enumerate(P) if p.text.strip() == "INTRODUCTION")
    kids = list(body)
    first_el = P[start]._p
    final = body.find(qn("w:sectPr"))
    for el in kids[kids.index(first_el):]:
        if el is not final:
            body.remove(el)
    # the closing section: take header/footer of the template's second section so pages after the first have them
    w = Writer(doc, final)
    add_body(w)
    tidy_footers(doc)
    fill_headers(doc)
    doc.core_properties.title = RC.TITLE
    doc.core_properties.author = "; ".join(AUTHORS + [GUIDE])
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main(sys.argv[1])
