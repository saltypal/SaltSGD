#!/usr/bin/env python3
"""Method diagrams of the SaltSGD paper, drawn in the house paper-figure style.

Each figure is written as <name>.drawio (editable), <name>.svg (vector, real text)
and <name>.png (300 dpi fallback) into this folder; the PNG and SVG are also copied
into ../presentation/fig so the paper build picks them up.

Run:  python3 make_figures.py
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

from fig_primitives import (Box, Ellipse, Fig, Line, Text, arrow, hline,
                            write_drawio, write_png, write_svg)

HERE = Path(__file__).resolve().parent
PAPER_FIG = HERE.parent / "presentation" / "fig"

GREY = "#E6E6E6"          # light grey fill: marks the split (feature-team) part
T, B, S = 14.5, 13.5, 12  # title, body and small text sizes


# ----------------------------------------------------------------------------
# Shared building blocks
# ----------------------------------------------------------------------------
def titled(f, x, y, w, h, title, body="", sub=None, fill="#FFFFFF", size=B, tsize=T, dashed=False):
    """Rounded box: bold title, optional (subtitle), thin rule, then the body."""
    f.add(Box(x, y, w, h, fill=fill, dashed=dashed), Text(x, y + 6, w, 20, title, size=tsize, bold=True))
    top = y + 28
    if sub:
        f.add(Text(x, top, w, 18, f"({sub})", size=size))
        top += 20
    f.add(hline(x + 10, x + w - 10, top + 2))
    if body:
        f.add(Text(x + 6, top + 6, w - 12, y + h - top - 10, body, size=size))


def plain(f, x, y, w, h, text, fill="#FFFFFF", size=B, bold=False):
    f.add(Box(x, y, w, h, fill=fill), Text(x, y, w, h, text, size=size, bold=bold))


def legend_row(f, x, y, items, gap=24, size=S):
    from fig_primitives import span_width
    for dashed, label in items:
        f.add(Line([(x, y), (x + 40, y)], arrow_end=True, dashed=dashed))
        t = Text(x + 48, y - 10, 10, 20, label, size=size, align="left")
        t.w = span_width(label, t) + 2
        f.add(t)
        x += 48 + t.w + gap


# ----------------------------------------------------------------------------
# Data parallelism vs. feature split on two machines
# ----------------------------------------------------------------------------
def two_machines() -> Fig:
    f = Fig("m_two_machines", 800, 300)
    rows = [(20, "Data parallelism", "split the samples", "horizontal",
             ["full model (16.8 M weights)\nfirst half of the samples",
              "full model (16.8 M weights)\nsecond half of the samples"],
             "67 MB per step", "whole gradient"),
            (165, "Feature split", "split the features", "vertical",
             ["first-layer weights for\nfeatures 0–32,767",
              "first-layer weights for\nfeatures 32,768–65,535"],
             "128 KB per step", "partial layer-1 output")]
    for y, name, sub, cut, bodies, big, small in rows:
        h = 115
        f.add(Text(10, y + 30, 145, 22, name, size=T, bold=True, align="left"),
              Text(10, y + 54, 145, 20, f"({sub})", size=B, align="left"))
        # data matrix, cut into the two parts
        mx, my, mw, mh = 170, y + 12, 90, 90
        if cut == "horizontal":
            f.add(Box(mx, my, mw, mh / 2, rounded=False, fill=GREY), Text(mx, my, mw, mh / 2, "A", size=B),
                  Box(mx, my + mh / 2, mw, mh / 2, rounded=False), Text(mx, my + mh / 2, mw, mh / 2, "B", size=B))
        else:
            f.add(Box(mx, my, mw / 2, mh, rounded=False, fill=GREY), Text(mx, my, mw / 2, mh, "A", size=B),
                  Box(mx + mw / 2, my, mw / 2, mh, rounded=False), Text(mx + mw / 2, my, mw / 2, mh, "B", size=B))
        titled(f, 285, y, 175, h, "Machine A", bodies[0], fill=GREY, size=S)
        titled(f, 610, y, 175, h, "Machine B", bodies[1], size=S)
        ay = y + h / 2 + 8
        f.add(arrow((462, ay), (608, ay), start=True),
              Text(462, ay - 28, 146, 20, big, size=B, bold=True),
              Text(462, ay + 8, 146, 20, small, size=S))
    f.add(hline(10, 790, 150, sw=0.8))
    return f


# ----------------------------------------------------------------------------
# Data blocks and the R x C process grid
# ----------------------------------------------------------------------------
def grid2d() -> Fig:
    f = Fig("m_grid2d", 800, 355)
    x0, y0, cw, rh = 62, 40, 88, 60
    f.add(Text(x0, 12, 2 * cw, 20, "features →", size=B))
    for r in range(4):
        for c in range(2):
            f.add(Box(x0 + c * cw, y0 + r * rh, cw, rh, rounded=False, fill=GREY if c == 0 else "#FFFFFF"),
                  Text(x0 + c * cw, y0 + r * rh, cw, rh, f"block {r},{c}", size=B))
    f.add(Text(2, y0, 54, 4 * rh, "samples\n↓", size=S))
    f.add(Text(x0 - 20, 290, 2 * cw + 40, 20, "Data cut into R × C blocks", size=B))
    f.add(arrow((x0 + 2 * cw + 12, 160), (282, 160)))

    mx, mw, mh, step = 290, 310, 50, 62
    px = [378, 508]
    for r in range(4):
        y = y0 + r * step
        f.add(Box(mx, y, mw, mh), Text(mx + 12, y, 90, mh, f"Machine {r}", size=B, bold=True, align="left"))
        for c, x in enumerate(px):
            plain(f, x, y + 8, 80, 34, f"process {r},{c}", fill=GREY if c == 0 else "#FFFFFF", size=S)
        f.add(arrow((px[0] + 81, y + 25), (px[1] - 1, y + 25), start=True))
        if r < 3:
            for x in px:
                f.add(Line([(x + 40, y + 42), (x + 40, y + step + 8)], arrow_end=False, dashed=True))
    f.add(Text(mx, 290, mw, 20, "R = 4 machines, C = 2 processes each", size=B))

    titled(f, 618, y0, 175, 110, "Feature team", "same samples,\ndifferent features;\nAllreduce every step",
           sub="grid row", size=S)
    titled(f, 618, y0 + 130, 175, 110, "Sample team", "same features,\ndifferent samples;\naverage every τ steps",
           sub="grid column", size=S)
    legend_row(f, 160, 333, [(False, "feature team, inside one machine"),
                             (True, "sample team, across machines")])
    return f


# ----------------------------------------------------------------------------
# Rank-to-grid mapping, 4 machines x 2 processes (single column)
# ----------------------------------------------------------------------------
def rank_grid() -> Fig:
    f = Fig("m_rank_grid", 360, 360)
    px, pw = [95, 235], 105
    for c, x in enumerate(px):
        ranks = ", ".join(str(2 * r + c) for r in range(4))
        f.add(Text(x - 20, 6, pw + 40, 40, f"Sample team c = {c}\nranks {ranks}", size=S, bold=True))
    y0, step, h = 58, 62, 52
    for r in range(4):
        y = y0 + r * step
        f.add(Text(2, y, 72, h, f"Node {r}\nrow r = {r}", size=S, align="right"),
              Box(80, y, 276, h, fill="#F4F4F4"))
        for c, x in enumerate(px):
            plain(f, x, y + 7, pw, h - 14, f"Rank {2 * r + c}\nr = {r}, c = {c}", size=S)
        f.add(arrow((px[0] + pw + 1, y + h / 2), (px[1] - 1, y + h / 2), start=True))
        if r < 3:
            for x in px:
                f.add(Line([(x + pw / 2, y + h - 7), (x + pw / 2, y + step + 7)], arrow_end=False, dashed=True))
    f.add(Line([(10, 316), (50, 316)], arrow_end=True),
          Text(58, 306, 298, 20, "feature team: Allreduce every step", size=S, align="left"),
          Line([(10, 342), (50, 342)], arrow_end=True, dashed=True),
          Text(58, 332, 298, 20, "sample team: average every τ steps", size=S, align="left"))
    return f


# ----------------------------------------------------------------------------
# HybridSGD (logistic regression) vs. our grid for an MLP
# ----------------------------------------------------------------------------
def paper_vs_ours() -> Fig:
    f = Fig("m_paper_vs_ours", 800, 250)
    f.add(Text(10, 10, 330, 22, "HybridSGD: logistic regression", size=T, bold=True, align="left"),
          Text(370, 10, 420, 22, "SaltSGD: neural network (MLP)", size=T, bold=True, align="left"),
          Line([(352, 10), (352, 240)], arrow_end=False, sw=0.8))

    def split_sum(x, labels, cx):
        plain(f, x, 60, 95, 40, labels[0], fill=GREY)
        plain(f, x, 130, 95, 40, labels[1])
        f.add(Ellipse(cx - 20, 95, 40, 40, fill="#FFFFFF", stroke="#000000"),
              Text(cx - 20, 95, 40, 40, "+", size=16),
              arrow((x + 95, 80), (cx - 16, 106)), arrow((x + 95, 150), (cx - 16, 124)))

    split_sum(20, ["{i:x}{_:0} · {i:w}{_:0}", "{i:x}{_:1} · {i:w}{_:1}"], 170)
    f.add(arrow((190, 115), (225, 115)))
    plain(f, 225, 95, 90, 40, "σ({i:z})")
    f.add(Text(10, 190, 335, 40, "one number per sample is summed;\ns-step can bundle s steps", size=S))

    split_sum(375, ["{i:x}{_:0} {i:W}{_:1,0}", "{i:x}{_:1} {i:W}{_:1,1}"], 515)
    chain = [("ReLU", 52), ("{i:W}{_:2}, ReLU", 78), ("{i:w}{_:3}", 40), ("{i:p}", 32)]
    x = 535
    for label, w in chain:
        f.add(arrow((x, 115), (x + 14, 115)))
        x += 14
        plain(f, x, 95, w, 40, label)
        x += w
    f.add(Text(365, 190, 200, 40, "split: first layer {i:W}{_:1}\n65,536 × 256 = 16.8 M weights", size=S),
          Text(575, 190, 220, 40, "copied on every process:\nupper layers, 66 k weights", size=S))
    return f


# ----------------------------------------------------------------------------
# What averaging does, and the adaptive rule
# ----------------------------------------------------------------------------
def bezier(p0, p1, p2, n=12):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1])
            for t in (k / n for k in range(n + 1))]


def averaging_method() -> Fig:
    f = Fig("m_averaging_method", 800, 320)
    f.add(Text(10, 10, 340, 22, "What averaging does", size=T, bold=True, align="left"),
          Text(395, 10, 400, 22, "When to average (adaptive rule)", size=T, bold=True, align="left"),
          Line([(380, 10), (380, 310)], arrow_end=False, sw=0.8))
    start = (80, 160)
    ends = [((90, 70), (230, 60), "Machine 0"), ((200, 215), (290, 178), "Machine 1"),
            ((110, 250), (220, 255), "Machine 2")]
    pts = []
    for ctrl, end, name in ends:
        f.add(Line(bezier(start, ctrl, end), arrow_end=False, sw=1.5),
              Ellipse(end[0] - 4, end[1] - 4, 8, 8, fill="#FFFFFF", stroke="#000000"),
              Text(end[0] + 10, end[1] - 10, 90, 20, name, size=S, align="left"))
        pts.append(end)
    avg = (sum(p[0] for p in pts) / 3, sum(p[1] for p in pts) / 3)
    for p in pts:
        f.add(Line([p, avg], arrow_end=False, dashed=True, sw=1.2))
    f.add(Ellipse(avg[0] - 6, avg[1] - 6, 12, 12, fill="#000000", stroke="#000000"),
          Text(avg[0] - 88, avg[1] - 28, 72, 20, "average", size=S, bold=True, align="right"),
          Ellipse(start[0] - 6, start[1] - 6, 12, 12, fill="#000000", stroke="#000000"),
          Text(10, start[1] - 20, 62, 40, "last\naverage", size=S, align="right"),
          Text(10, 268, 360, 40, "Each copy trains on its own samples;\nthe sample team then averages the weights.",
               size=S))

    bw, bh, y1, y2 = 118, 78, 50, 170
    xs = [400, 536, 672]
    titled(f, xs[0], y1, bw, bh, "Train", "4 steps,\nno messages", size=S)
    titled(f, xs[1], y1, bw, bh, "Drift check", "{i:d} on 65,536\nsampled weights", size=S)
    titled(f, xs[2], y1, bw, bh, "Share", "Allreduce MAX\nof {i:d}, 8 bytes", size=S)
    titled(f, xs[2], y2, bw, bh, "Decide", "{i:d} > θ or\n256 steps?", size=S)
    titled(f, 420, y2, 170, bh, "Average", "Allreduce over the\nsample team", size=S, fill=GREY)
    f.add(arrow((xs[0] + bw, y1 + 39), (xs[1], y1 + 39)),
          arrow((xs[1] + bw, y1 + 39), (xs[2], y1 + 39)),
          arrow((xs[2] + bw / 2, y1 + bh), (xs[2] + bw / 2, y2)),
          arrow((xs[2], y2 + 39), (590, y2 + 39)),
          Text(590, y2 + 14, 82, 20, "yes", size=S, bold=True),
          arrow((470, y2), (470, y1 + bh), dashed=True),
          arrow((xs[2] + bw / 2, y2 + bh), (xs[2] + bw / 2, 270), (390, 270), (390, y1 + 39), (xs[0], y1 + 39),
                dashed=True),
          Text(600, 272, 60, 20, "no", size=S, bold=True))
    legend_row(f, 420, 300, [(False, "main flow"), (True, "back to training")])
    return f


# ----------------------------------------------------------------------------
# System architecture
# ----------------------------------------------------------------------------
def architecture() -> Fig:
    f = Fig("m_architecture", 800, 375)
    side = [(20, "Laptop", "prepares data (hashing),\nruns the launch scripts,\nreplays runs"),
            (140, "GitHub", "public code repository"),
            (260, "Amazon S3", "prepared datasets,\nsha256 checked")]
    for y, title, body in side:
        titled(f, 10, y, 195, 100, title, body, size=S)
    f.add(Box(262, 10, 528, 355, dashed=True),
          Text(276, 18, 500, 20, "AWS Sydney (one VPC, one subnet, one security group)", size=T, bold=True,
               align="left"))
    hx, hy, hw, hh = 282, 52, 200, 190
    f.add(Box(hx, hy, hw, hh, fill=GREY), Text(hx, hy + 6, hw, 20, "Node 0 (head)", size=T, bold=True),
          hline(hx + 10, hx + hw - 10, hy + 32),
          Text(hx, hy + 40, hw, 66, "starts mpirun,\nruns the live dashboard,\ncollects results", size=S))
    for k in range(2):
        plain(f, hx + 18 + k * 86, hy + 128, 78, 36, f"rank {k}", size=S)
    # inbound arrows with labels beside them
    for y, label, target in [(70, "SSH", hy + 25), (190, "code", hy + 110), (310, "data", hy + 175)]:
        f.add(arrow((205, y), (hx, target)), Text(212, (y + target) / 2 - 24, 50, 18, label, size=S))
    f.add(arrow((hx, hy + 70), (205, 95)), Text(212, 112, 50, 18, "results", size=S))

    nw, nh = 60, 78
    cols = [512, 580, 648, 716]
    nodes = [(cols[i % 4], 52 + (i // 4) * 100, i + 1) for i in range(7)]
    for x, y, n in nodes:
        f.add(Box(x, y, nw, nh), Text(x, y + 6, nw, 18, f"Node {n}", size=S, bold=True),
              hline(x + 6, x + nw - 6, y + 28))
        for k in range(2):
            f.add(Box(x + 8 + k * 23, y + 40, 21, 26, rounded=False, fill=GREY))
    
    bus = 310
    f.add(Line([(hx + hw / 2, hy + hh), (hx + hw / 2, bus), (cols[3] + nw / 2, bus)], arrow_end=False, sw=2.2))
    for x, y, n in nodes:
        if n >= 5 or n == 4:
            f.add(Line([(x + nw / 2, y + nh), (x + nw / 2, bus)], arrow_end=False, sw=2.2))
    f.add(Text(380, bus + 10, 400, 20, "MPI over the private network", size=S, bold=True),
          Text(380, bus + 30, 400, 20, "8 × m7i-flex.large, 2 MPI ranks each", size=S))
    return f


FIGURES = (two_machines, grid2d, rank_grid, paper_vs_ours, averaging_method, architecture)


def main():
    warnings = []
    for make in FIGURES:
        fig = make()
        write_drawio(fig, HERE / f"{fig.name}.drawio")
        write_svg(fig, HERE / f"{fig.name}.svg")
        write_png(fig, HERE / f"{fig.name}.png", warnings.append)
        for ext in ("png", "svg"):
            shutil.copy(HERE / f"{fig.name}.{ext}", PAPER_FIG / f"{fig.name}.{ext}")
        print("wrote", fig.name)
    for w in warnings:
        print("WARNING", w)


if __name__ == "__main__":
    main()
