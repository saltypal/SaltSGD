"""Build the journal paper (IEEE Access template) from paper_content.py.

    python build_paper.py "../../IEEE Access-Template-2024.docx"   ->  ../../HPC - AID - Team 10 (IEEE).docx

Labels in the text are resolved here, so the content never carries a hard-coded number:
    {fig:key} -> Fig. 3        {tab:key} -> Table II        {sec:key} -> Section IV-B
    {eq:key}  -> (2)           {alg:key} -> Algorithm 1     [@a, @b]  -> [4], [7]
References are numbered in order of first citation (IEEE style); an uncited reference is an error.
"""
import json
from pathlib import Path
import re
import sys

from docx import Document
from docx.shared import Pt

import ieee_docx as D
import paper_content as PC
from style import DECK_DIR, FIG_DIR, PROJECT

OUT = DECK_DIR.parent / "HPC - AID - Team 10 (IEEE).docx"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]
CITE = re.compile(r"\[(@[\w-]+(?:\s*,\s*@[\w-]+)*)\]")
LABEL = re.compile(r"\{(fig|tab|sec|eq|alg):([\w-]+)\}")


# ------------------------------------------------------------------------------------------------ numbering
def texts_of(block):
    """Every string of a block that may hold citations or labels, in reading order."""
    kind = block[0]
    if kind in ("p",):
        return [block[1]]
    if kind == "bullets":
        return list(block[1])
    if kind == "fig":
        return [block[4]]
    if kind == "table":
        return [block[2]] + [c for row in block[3] for c in row]
    if kind == "algo":
        return [block[2]] + list(block[3])
    if kind == "eq":
        return [block[2]]
    return []


def number_everything(blocks):
    """Maps label -> printed number for figures, tables, sections, equations, algorithms and citations."""
    nums = {"fig": {}, "tab": {}, "sec": {}, "eq": {}, "alg": {}}
    cites = {}
    h1 = h2 = 0
    for b in blocks:
        kind = b[0]
        if kind == "h1":
            h1, h2 = h1 + 1, 0
            nums["sec"][b[1]] = ROMAN[h1 - 1]
        elif kind == "h2":
            h2 += 1
            nums["sec"][b[1]] = f"{ROMAN[h1 - 1]}-{chr(64 + h2)}"
        elif kind in ("fig", "table", "eq", "algo"):
            key = {"fig": "fig", "table": "tab", "eq": "eq", "algo": "alg"}[kind]
            nums[key][b[1]] = len(nums[key]) + 1
        for t in texts_of(b):
            for group in CITE.findall(t):
                for k in re.findall(r"@([\w-]+)", group):
                    if k not in PC.REFS:
                        raise KeyError(f"unknown reference @{k}")
                    cites.setdefault(k, len(cites) + 1)
    missing = set(PC.REFS) - set(cites)
    if missing:
        raise ValueError(f"references never cited: {sorted(missing)}")
    return nums, cites


def resolver(nums, cites):
    def label(m):
        kind, key = m.group(1), m.group(2)
        n = nums[kind][key]
        if kind == "tab":
            return f"Table {ROMAN[n - 1]}"
        return {"fig": "Fig. {}", "sec": "Section {}", "eq": "({})", "alg": "Algorithm {}"}[kind].format(n)

    def cite(m):
        ns = sorted(cites[k] for k in re.findall(r"@([\w-]+)", m.group(1)))
        return ", ".join(f"[{n}]" for n in ns)

    return lambda t: CITE.sub(cite, LABEL.sub(label, t))


# ------------------------------------------------------------------------------------------------ writing
def figure_path(name):
    for folder in (PROJECT / "figures" / "paper", PROJECT / "figures", FIG_DIR):
        if (folder / f"{name}.png").exists():
            return folder / f"{name}.png"
    raise FileNotFoundError(name)


def write_body(w, blocks, nums, fix):
    first_para = True
    first_h2 = False
    for b in blocks:
        kind = b[0]
        if kind == "h1":
            w.para(b[2], "H1_List (No Space)" if nums["sec"][b[1]] == "I" else "H1_List (Space)")
            first_para, first_h2 = True, True
        elif kind == "h2":
            letter = nums["sec"][b[1]].split("-")[1]
            hp = w.para(f"{letter}. {b[2]}", "H2_First" if first_h2 else "H2_Cont")
            D.no_numbering(hp)
            first_h2, first_para = False, True
        elif kind == "p":
            w.para(fix(b[1]), "PARA" if first_para else "PARA_Indent", rich=True)
            first_para = False
        elif kind == "bullets":
            w.bullets([fix(t) for t in b[1]])
            first_para = False
        elif kind == "eq":
            w.equation(fix(b[2]), nums["eq"][b[1]])
        elif kind == "fig":
            _, key, name, width, cap = b
            w.figure(figure_path(name), fix(cap), width == "page")
        elif kind == "table":
            _, key, cap, rows, widths, width = b
            n = nums["tab"][key]
            w.table(f"TABLE {ROMAN[n - 1]}", fix(cap), [[fix(c) for c in r] for r in rows], widths, width == "page")
        elif kind == "algo":
            _, key, title, lines = b
            w.algorithm(f"Algorithm {nums['alg'][key]}: " + fix(title), [fix(t) for t in lines])


def write_back_matter(w, cites):
    w.para("ACKNOWLEDGMENT", "H1")
    w.para(PC.ACKNOWLEDGMENT, "PARA")
    w.para("REFERENCES", "H1")
    for key, _ in sorted(cites.items(), key=lambda kv: kv[1]):
        w.para(PC.REFS[key], "References", rich=True)
    for name, text in PC.BIOS:                      # author biographies, IEEE Access style
        bp = w.para("", "AU_Bios")
        bp.paragraph_format.space_before = Pt(10)          # no photos yet: close the gap kept for them
        bp.add_run(name).font.bold = True
        bp.add_run(" " + text)


def main(template):
    nums, cites = number_everything(PC.C)
    fix = resolver(nums, cites)
    doc = Document(template)
    D.front(doc, PC.TITLE, PC.AUTHORS + [PC.GUIDE], PC.AFFILIATION, PC.CORRESPONDING, PC.FUNDING,
            PC.ABSTRACT, PC.KEYWORDS, PC.DATE_LINE)
    final = D.clear_body_after(doc, "INTRODUCTION")
    w = D.Writer(doc, final)
    shifts = Path(__file__).with_name("float_shifts.json")               # layout tuning: how far each float's anchor moves back
    if shifts.exists():
        w.shifts = {int(k): v for k, v in json.loads(shifts.read_text()).items()}
    write_body(w, PC.C, nums, fix)
    write_back_matter(w, cites)
    D.link_default_header(doc)
    D.fill_headers(doc, PC.FOOTER, PC.RUNNING_AUTHORS, PC.SHORT_TITLE)
    doc.core_properties.title = PC.TITLE
    doc.core_properties.author = "; ".join(PC.AUTHORS + [PC.GUIDE])
    doc.save(OUT)
    print(OUT)
    print(f"{len(nums['fig'])} figures, {len(nums['tab'])} tables, {len(nums['eq'])} equations, "
          f"{len(cites)} references")


if __name__ == "__main__":
    main(sys.argv[1])
