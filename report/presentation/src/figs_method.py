"""Illustrations for the method part: one machine, two machines, the 2D grid, paper vs ours, software stack,
system architecture. Pure drawings: sizes in inches, colours from style.py."""
from style import (GREY, GREY_LIGHT, GREY_MID, INK, ORANGE, ORANGE_LIGHT, ORANGE_MID, SLATE, SLATE_LIGHT,
                   arrow, box, c, canvas, chip, rect, save, text)


def matrix(ax, x, y, w, h, rows=1, cols=1, fills=None, ec=INK, labels=None, size=11):
    """A data matrix cut into rows x cols blocks; fills[r][c] colours, labels[r][c] texts (row 0 = top)."""
    bw, bh = w / cols, h / rows
    for r in range(rows):
        for k in range(cols):
            fc = fills[r][k] if fills else GREY_LIGHT
            rect(ax, x + k * bw, y + h - (r + 1) * bh, bw, bh, fc=fc, ec="FFFFFF", lw=2, z=2)
            if labels:
                text(ax, x + (k + .5) * bw, y + h - (r + .5) * bh, labels[r][k], size=size, z=3)
    rect(ax, x, y, w, h, fc=None, ec=ec, lw=1.4, z=3)


def net_glyph(ax, x, y, w, h, color=INK, first=None):
    """A tiny 3-layer network: dots and lines. `first` colours the first-layer lines."""
    import numpy as np
    cols = [np.linspace(y + .12 * h, y + .88 * h, n) for n in (5, 4, 4, 1)]
    xs = np.linspace(x, x + w, 4)
    for i in range(3):
        for ya in cols[i]:
            for yb in cols[i + 1]:
                ax.plot([xs[i], xs[i + 1]], [ya, yb], color=c(first if (i == 0 and first) else GREY_MID),
                        lw=0.8, zorder=2)
    for i, ys in enumerate(cols):
        ax.plot([xs[i]] * len(ys), ys, "o", ms=4.5, color=c(color), zorder=3)


# ------------------------------------------------------------------------------------- inside one machine
def one_machine():
    fig, ax = canvas(12.1, 5.0)
    # left: threads
    text(ax, 0.3, 4.75, "One process, several threads", size=15, weight="bold", ha="left")
    text(ax, 0.3, 4.4, "PyTorch hands each matrix product to OpenMP threads", size=12, ha="left", color=GREY)
    matrix(ax, 0.4, 0.9, 1.7, 3.0, rows=2, fills=[[ORANGE_LIGHT], [ORANGE_MID]],
           labels=[["rows\n0-63"], ["rows\n64-127"]])
    text(ax, 1.25, 0.6, "batch X (128 samples)", size=11.5)
    text(ax, 2.38, 2.4, "×", size=22)
    rect(ax, 2.65, 1.75, 0.9, 1.3, fc=GREY_LIGHT, ec=INK, lw=1.4)
    text(ax, 3.1, 2.4, "W", size=15, weight="bold")
    text(ax, 3.1, 1.45, "weights\n(shared)", size=11)
    text(ax, 3.85, 2.4, "=", size=22)
    matrix(ax, 4.1, 0.9, 0.55, 3.0, rows=2, fills=[[ORANGE_LIGHT], [ORANGE_MID]])
    text(ax, 4.38, 0.6, "output", size=11.5)
    for yc, lab, fc in [(3.25, "core 0\nthread 0", ORANGE_LIGHT), (1.55, "core 1\nthread 1", ORANGE_MID)]:
        box(ax, 5.0, yc - 0.45, 1.05, 0.9, fc=fc, ec=ORANGE, r=0.08)
        text(ax, 5.525, yc, lab, size=11)
        arrow(ax, (4.7, yc), (4.98, yc), color=ORANGE, lw=1.8)
    # divider
    ax.plot([6.45, 6.45], [0.5, 4.8], color=c(GREY_MID), lw=1)
    # right: data parallel with processes
    text(ax, 6.8, 4.75, "Data parallel: one process per core", size=15, weight="bold", ha="left")
    text(ax, 6.8, 4.4, "every process keeps a full model copy and takes half the batch", size=12, ha="left", color=GREY)
    matrix(ax, 6.85, 0.9, 0.9, 3.0, rows=2, fills=[[ORANGE_LIGHT], [SLATE_LIGHT]], labels=[["half\n0"], ["half\n1"]])
    text(ax, 7.3, 0.6, "batch", size=11.5)
    for yc, lab, fc in [(3.2, "process 0", ORANGE_LIGHT), (1.6, "process 1", SLATE_LIGHT)]:
        box(ax, 8.15, yc - 0.6, 2.0, 1.2, fc="FFFFFF", ec=INK, r=0.08)
        text(ax, 9.15, yc + 0.42, lab, size=11.5, weight="bold")
        net_glyph(ax, 8.45, yc - 0.5, 1.0, 0.75)
        text(ax, 9.85, yc - 0.12, "grad\ng", size=11)
        arrow(ax, (7.78, yc), (8.13, yc), color=GREY, lw=1.6)
        arrow(ax, (10.17, yc), (10.62, 2.4 + (0.25 if yc > 2.4 else -0.25)), color=ORANGE, lw=1.8)
    box(ax, 10.65, 1.85, 1.3, 1.1, fc=ORANGE_LIGHT, ec=ORANGE, r=0.08)
    text(ax, 11.3, 2.4, "average\ngradients", size=11.5, weight="bold")
    text(ax, 11.3, 1.5, "through shared\nmemory, every step", size=10.5, color=GREY)
    return save(fig, "m_one_machine")


# ------------------------------------------------------------------------------------- two machines
def two_machines():
    fig, ax = canvas(12.1, 5.2)
    rows = [
        (2.85, "Data parallel", "split the samples (rows)",
         [[ORANGE_LIGHT], [SLATE_LIGHT]], (2, 1),
         ["full model (16.8 M weights)", "first half of the samples"],
         ["full model (16.8 M weights)", "second half of the samples"],
         "67 MB", "whole gradient, every step"),
        (0.25, "Feature split", "split the features (columns)",
         [[ORANGE_LIGHT, SLATE_LIGHT]], (1, 2),
         ["first-layer weights for", "features 0 - 32,767"],
         ["first-layer weights for", "features 32,768 - 65,535"],
         "128 KB", "partial first-layer output, every step"),
    ]
    for y0, title, sub, fills, (nr, nc), a_lines, b_lines, size, what in rows:
        text(ax, 0.3, y0 + 2.05, title, size=15, weight="bold", ha="left")
        text(ax, 2.05 if title == "Data parallel" else 2.0, y0 + 2.05, sub, size=12, ha="left", color=GREY)
        matrix(ax, 0.4, y0 + 0.15, 1.5, 1.45, rows=nr, cols=nc, fills=fills,
               labels=[["A"], ["B"]] if nr == 2 else [["A", "B"]], size=13)
        for x0, name, lines, fc in [(2.6, "machine A", a_lines, ORANGE_LIGHT), (8.25, "machine B", b_lines, SLATE_LIGHT)]:
            box(ax, x0, y0 + 0.1, 3.2, 1.55, fc=fc, ec=INK, r=0.1)
            text(ax, x0 + 1.6, y0 + 1.33, name, size=12.5, weight="bold")
            text(ax, x0 + 1.6, y0 + 0.62, "\n".join(lines), size=11.5)
        arrow(ax, (5.85, y0 + 0.85), (8.2, y0 + 0.85), color=SLATE, style="<|-|>", lw=2.4, ms=14)
        text(ax, 7.03, y0 + 1.2, size, size=17, weight="bold", color=ORANGE if size == "128 KB" else INK)
        text(ax, 7.03, y0 + 0.45, what, size=10.5, color=GREY)
        text(ax, 11.75, y0 + 0.85, "network", size=10.5, color=SLATE, rotation=90)
    ax.plot([0.3, 11.9], [2.68, 2.68], color=c(GREY_LIGHT), lw=1.2)
    return save(fig, "m_two_machines")


# ------------------------------------------------------------------------------------- the 2D grid
def grid2d():
    R, C = 4, 2
    fig, ax = canvas(12.1, 5.3)
    col_fill = [ORANGE_LIGHT, ORANGE_MID]
    # data matrix
    text(ax, 1.65, 5.0, "features (columns)  →", size=12, color=GREY)
    text(ax, 0.15, 2.65, "samples (rows)  →", size=12, color=GREY, rotation=-90)
    matrix(ax, 0.45, 0.6, 2.4, 4.1, rows=R, cols=C, fills=[col_fill] * R,
           labels=[[f"block {r},{k}" for k in range(C)] for r in range(R)], size=11)
    text(ax, 1.65, 0.3, "the dataset, cut into R × C blocks", size=11.5)
    arrow(ax, (3.0, 2.65), (3.6, 2.65), color=GREY, lw=2)
    # machines with processes
    mh, gap, y_top = 0.78, 0.33, 4.7
    xs = [4.85, 6.5]
    for r in range(R):
        y = y_top - (r + 1) * mh - r * gap
        box(ax, 3.7, y, 4.35, mh, fc="FFFFFF", ec=INK, lw=1.3, r=0.1, z=1)
        text(ax, 3.82, y + mh / 2, f"machine\n{r}", size=10.5, ha="left", color=GREY)
        for k, x in enumerate(xs):
            chip(ax, x, y + 0.12, 1.35, mh - 0.24, f"process {r},{k}", fc=col_fill[k], ec=ORANGE, size=11)
        arrow(ax, (xs[0] + 1.37, y + mh / 2), (xs[1] - 0.02, y + mh / 2), color=ORANGE, style="<|-|>", lw=2.2, ms=11)
    # sample-team links across machines
    y_lo, y_hi = y_top - R * mh - (R - 1) * gap + 0.05, y_top - 0.05
    for x in xs:
        ax.plot([x + 0.675] * 2, [y_lo, y_hi], color=c(SLATE), lw=3, zorder=0, solid_capstyle="round")
    text(ax, 5.87, 0.3, "R = 4 machines,  C = 2 processes each", size=11.5)
    # legend
    lx = 8.4
    arrow(ax, (lx, 4.05), (lx + 0.55, 4.05), color=ORANGE, style="<|-|>", lw=2.4, ms=12)
    text(ax, lx + 0.75, 4.25, "Feature team (a row)", size=13, weight="bold", ha="left", color=ORANGE)
    text(ax, lx + 0.75, 3.65, "same samples, different features\nadds partial outputs every step\ninside one machine",
         size=11, ha="left", va="center")
    ax.plot([lx + 0.27] * 2, [1.55, 2.25], color=c(SLATE), lw=3)
    text(ax, lx + 0.75, 2.25, "Sample team (a column)", size=13, weight="bold", ha="left", color=SLATE)
    text(ax, lx + 0.75, 1.65, "same features, different samples\naverages weights every τ steps\nacross machines",
         size=11, ha="left", va="center")
    return save(fig, "m_grid2d")


# ------------------------------------------------------------------------------------- paper vs ours
def paper_vs_ours():
    fig, ax = canvas(12.1, 3.9)
    # left: logistic regression, split by features
    text(ax, 0.3, 3.6, "HybridSGD: logistic regression", size=15, weight="bold", ha="left")
    for k, (fc, lab) in enumerate([(ORANGE_LIGHT, "x₀ · w₀"), (ORANGE_MID, "x₁ · w₁")]):
        chip(ax, 0.4, 2.1 - k * 1.0, 1.3, 0.7, lab, fc=fc, ec=ORANGE, size=13)
        arrow(ax, (1.72, 2.45 - k * 1.0), (2.35, 1.95), color=ORANGE, lw=1.8)
    box(ax, 2.4, 1.6, 0.75, 0.7, fc="FFFFFF", ec=INK, r=0.35)
    text(ax, 2.775, 1.95, "+", size=20)
    arrow(ax, (3.17, 1.95), (3.6, 1.95), color=GREY, lw=1.6)
    chip(ax, 3.62, 1.6, 0.9, 0.7, "σ(z)", fc=GREY_LIGHT, size=13)
    text(ax, 2.3, 0.55, "one number per sample is summed;\ns-step bundles s steps in one message",
         size=11, color=GREY)
    ax.plot([4.75, 4.75], [0.3, 3.7], color=c(GREY_MID), lw=1)
    # right: MLP, only W1 split
    text(ax, 5.0, 3.6, "SaltSGD: neural network (MLP)", size=15, weight="bold", ha="left")
    for k, (fc, lab) in enumerate([(ORANGE_LIGHT, "x₀ W1₀"), (ORANGE_MID, "x₁ W1₁")]):
        chip(ax, 5.1, 2.1 - k * 1.0, 1.3, 0.7, lab, fc=fc, ec=ORANGE, size=13)
        arrow(ax, (6.42, 2.45 - k * 1.0), (7.0, 1.95), color=ORANGE, lw=1.8)
    box(ax, 7.05, 1.6, 0.75, 0.7, fc="FFFFFF", ec=INK, r=0.35)
    text(ax, 7.425, 1.95, "+", size=20)
    x = 7.82
    for lab, wdt in [("ReLU", 0.75), ("W2, ReLU", 1.1), ("w3", 0.6), ("p", 0.5)]:
        arrow(ax, (x, 1.95), (x + 0.27, 1.95), color=GREY, lw=1.6)
        chip(ax, x + 0.29, 1.6, wdt, 0.7, lab, fc=GREY_LIGHT, size=12)
        x += wdt + 0.29
    text(ax, 6.3, 0.55, "split: first layer W1\n65,536 × 256 = 16.8 M weights", size=11, color=ORANGE)
    text(ax, 9.9, 0.55, "copied on every process:\nupper layers, 66 k weights", size=11, color=GREY)
    return save(fig, "m_paper_vs_ours")


# ------------------------------------------------------------------------------------- software stack
def stack():
    fig, ax = canvas(12.1, 4.9)
    box(ax, 0.2, 0.35, 8.0, 4.25, fc="FFFFFF", ec=INK, lw=1.5, r=0.12)
    text(ax, 0.4, 4.35, "one machine (EC2 node)", size=12.5, weight="bold", ha="left")
    layers = [  # y, label, fill, edge
        (3.3, "salt.py  ·  one Python process = one MPI rank", GREY_LIGHT, None),
        (2.5, "PyTorch: model, autograd, sparse SGD", GREY_LIGHT, None),
        (1.7, "OpenMP threads run the maths kernels", ORANGE_LIGHT, ORANGE),
    ]
    for x0 in (0.45, 4.35):
        for y, lab, fc, ec in layers:
            chip(ax, x0, y, 3.6, 0.62, lab, fc=fc, ec=ec, size=11)
    chip(ax, 0.45, 0.6, 7.5, 0.75, "mpi4py + MPICH  ·  feature team: Allreduce through shared memory, every step",
         fc=ORANGE, size=12, color="FFFFFF", weight="bold")
    text(ax, 2.25, 4.05, "process 0", size=11.5, color=GREY)
    text(ax, 6.15, 4.05, "process 1", size=11.5, color=GREY)
    # network side
    arrow(ax, (8.25, 0.98), (9.1, 0.98), color=SLATE, style="<|-|>", lw=2.6, ms=14)
    box(ax, 9.15, 0.35, 2.75, 1.3, fc=SLATE_LIGHT, ec=SLATE, r=0.1)
    text(ax, 10.52, 1.25, "other machines", size=12, weight="bold")
    text(ax, 10.52, 0.75, "MPICH over TCP", size=11)
    text(ax, 9.15, 2.85, "Across machines (sample team):", size=11.5, ha="left", color=SLATE, weight="bold")
    text(ax, 9.15, 2.3, "weight averaging every τ steps,\n8-byte drift check every 4 steps", size=11, ha="left")
    text(ax, 9.15, 3.75, "Baseline only:", size=11.5, ha="left", color=GREY, weight="bold")
    text(ax, 9.15, 3.35, "PyTorch DDP over gloo (TCP)", size=11, ha="left", color=GREY)
    return save(fig, "m_stack")


# ------------------------------------------------------------------------------------- system architecture
def architecture():
    fig, ax = canvas(12.1, 5.5)
    outside = [  # y, title, line
        (3.75, "Laptop", "prepares data (hashing),\nruns the launch scripts,\nreplays runs: history server"),
        (2.15, "GitHub", "public code repository"),
        (0.55, "Amazon S3", "prepared datasets\n(2 buckets, sha256 sums)"),
    ]
    for y, t, line in outside:
        box(ax, 0.2, y, 2.55, 1.3 if t != "Laptop" else 1.5, fc=GREY_LIGHT, ec=GREY, r=0.1)
        text(ax, 1.475, y + (1.1 if t == "Laptop" else 0.95), t, size=13, weight="bold")
        text(ax, 1.475, y + (0.5 if t == "Laptop" else 0.42), line, size=10.5)
    # VPC
    box(ax, 3.5, 0.2, 8.4, 5.1, fc="FFFFFF", ec=INK, lw=1.4, r=0.15, ls="--")
    text(ax, 3.7, 5.0, "AWS Sydney  ·  our VPC, one subnet, one security group", size=12, ha="left", weight="bold")
    # node 0
    box(ax, 3.85, 2.55, 2.6, 2.1, fc=ORANGE_LIGHT, ec=ORANGE, lw=1.6, r=0.1)
    text(ax, 5.15, 4.35, "node 0 (head)", size=12.5, weight="bold")
    text(ax, 5.15, 3.6, "starts mpirun\nlive dashboard :8080\ncollects results", size=10.5)
    for k in range(2):
        chip(ax, 4.05 + k * 1.15, 2.7, 1.05, 0.45, f"rank {k}", fc="FFFFFF", ec=ORANGE, size=10)
    # workers
    pos = [(7.2 + 1.15 * (i % 4), 3.4 if i < 4 else 1.95) for i in range(7)]
    for i, (x, y) in enumerate(pos):
        box(ax, x, y, 1.0, 1.15, fc="FFFFFF", ec=INK, r=0.08)
        text(ax, x + 0.5, y + 0.88, f"node {i + 1}", size=10.5, weight="bold")
        for k in range(2):
            rect(ax, x + 0.12 + k * 0.4, y + 0.15, 0.36, 0.45, fc=ORANGE_LIGHT, ec=ORANGE, lw=0.8, z=2)
    text(ax, 9.45, 4.72, "8 × m7i-flex.large,  2 MPI ranks each  =  16 processes", size=10.5)
    # MPI over private network
    ax.plot([6.5, 11.6], [0.95, 0.95], color=c(SLATE), lw=3, zorder=1.5)
    text(ax, 9.0, 0.6, "MPI over private IP addresses (10.20.1.x)", size=11, color=SLATE, weight="bold")
    ax.plot([5.15, 5.15, 6.5], [2.55, 0.95, 0.95], color=c(SLATE), lw=3, zorder=1.5)
    for x, _ in pos[4:]:
        ax.plot([x + 0.5] * 2, [0.95, 1.95], color=c(SLATE), lw=2, zorder=1.5)
    ax.plot([11.6, 11.6], [0.95, 3.4], color=c(SLATE), lw=2, zorder=1.5)
    # flows from outside
    arrow(ax, (2.77, 4.75), (3.83, 4.45), color=INK, lw=1.6)
    text(ax, 3.3, 4.85, "SSH", size=10, color=INK)
    arrow(ax, (3.83, 3.95), (2.77, 4.05), color=ORANGE, lw=1.6)
    text(ax, 3.3, 3.8, "results", size=10, color=ORANGE)
    arrow(ax, (2.77, 2.8), (3.83, 3.15), color=INK, lw=1.6)
    text(ax, 3.3, 2.75, "code", size=10, color=INK)
    arrow(ax, (2.77, 1.2), (3.83, 2.7), color=INK, lw=1.6)
    text(ax, 3.12, 1.6, "data", size=10, color=INK, ha="left")
    return save(fig, "m_architecture")


def title_motif():
    """Decorative 4 x 2 process grid for the dark title slide (transparent background)."""
    fig, ax = canvas(4.6, 5.2)
    xs, ys = [0.6, 2.6], [4.1, 2.95, 1.8, 0.65]
    for x in xs:
        ax.plot([x + 0.7] * 2, [ys[-1] + 0.35, ys[0] + 0.35], color=c(SLATE_LIGHT), lw=3, alpha=0.55, zorder=0)
    for y in ys:
        ax.plot([xs[0] + 0.7, xs[1] + 0.7], [y + 0.35] * 2, color=c(ORANGE), lw=3, zorder=0)
        for k, x in enumerate(xs):
            box(ax, x, y, 1.4, 0.7, fc=ORANGE if k else ORANGE_MID, r=0.1, z=2)
    save_path = save(fig, "title_motif", transparent=True)
    return save_path


def novelty():
    """Three things that are new, one small picture each."""
    fig, ax = canvas(12.1, 3.6)
    heads = ["1  The grid for a neural network", "2  A placement rule", "3  Adaptive averaging"]
    for i, h in enumerate(heads):
        text(ax, 0.2 + i * 4.05, 3.35, h, size=14, weight="bold", ha="left", color=ORANGE)
    # 1: split first layer, sum, rest copied
    for k, fc in enumerate([ORANGE_LIGHT, ORANGE_MID]):
        chip(ax, 0.25, 2.0 - k * 0.85, 1.05, 0.6, f"x{'₀₁'[k]} W1{'₀₁'[k]}", fc=fc, ec=ORANGE, size=12)
        arrow(ax, (1.32, 2.3 - k * 0.85), (1.78, 1.9), color=ORANGE, lw=1.6)
    box(ax, 1.8, 1.6, 0.6, 0.6, fc="FFFFFF", ec=INK, r=0.3)
    text(ax, 2.1, 1.9, "+", size=18)
    arrow(ax, (2.42, 1.9), (2.72, 1.9), color=GREY, lw=1.5)
    chip(ax, 2.74, 1.55, 0.95, 0.7, "rest of\nthe net", fc=GREY_LIGHT, size=10.5)
    text(ax, 1.95, 0.45, "only the wide first layer is split;\nno message in the backward pass", size=11)
    # 2: placement
    x0 = 4.3
    box(ax, x0, 1.55, 3.4, 1.35, fc="FFFFFF", ec=INK, r=0.1)
    text(ax, x0 + 0.15, 2.7, "one machine", size=10.5, ha="left", color=GREY)
    for k in range(2):
        chip(ax, x0 + 0.3 + k * 1.65, 1.75, 1.15, 0.6, f"rank {k}", fc=ORANGE_LIGHT, ec=ORANGE, size=11)
    arrow(ax, (x0 + 1.47, 2.05), (x0 + 1.93, 2.05), color=ORANGE, style="<|-|>", lw=2, ms=11)
    ax.plot([x0 + 0.875, x0 + 0.875], [1.2, 1.75], color=c(SLATE), lw=3)
    ax.plot([x0 + 2.525, x0 + 2.525], [1.2, 1.75], color=c(SLATE), lw=3)
    text(ax, x0 + 1.7, 0.45, "every-step messages stay inside a machine;\nrare averaging crosses machines", size=11)
    # 3: drift sketch: d rises, average resets it
    import numpy as np
    x0 = 8.35
    xs, ys = [], []
    t0, slopes = 0.0, [0.9, 0.55, 0.35, 0.25]
    for sl in slopes:
        seg = np.linspace(0, 0.85, 20)
        xs += list(x0 + t0 + seg)
        ys += list(1.3 + sl * seg * 1.9)
        t0 += 0.88
    ax.plot(xs, ys, color=c(ORANGE), lw=2.2)
    ax.plot([x0, x0 + 3.55], [2.45, 2.45], color=c(INK), ls="--", lw=1.2)
    text(ax, x0 + 3.55, 2.53, "threshold", size=10.5, ha="right", va="bottom")
    for k in range(1, 5):
        ax.plot([x0 + k * 0.88 - 0.03] * 2, [1.2, 1.35], color=c(SLATE), lw=2.2)
    ax.plot([x0, x0 + 3.55], [1.2, 1.2], color=c(GREY_MID), lw=1)
    text(ax, x0 + 1.75, 2.95, "drift d since the last average (sketch)", size=10.5, color=GREY)
    text(ax, x0 + 1.75, 0.45, "8-byte check every 4 steps; average when\nd > threshold or after 256 steps", size=11)
    return save(fig, "m_novelty")


def averaging_method():
    """Left: what averaging does to R model copies. Right: our drift rule as a loop."""
    import numpy as np
    fig, ax = canvas(12.1, 4.2)
    text(ax, 0.2, 3.95, "What averaging does", size=14, weight="bold", ha="left", color=SLATE)
    start = np.array([1.45, 1.9])
    paths = [((2.1, 3.4), (3.6, 3.45)), ((3.0, 3.1), (4.6, 2.55)), ((2.3, 0.9), (3.3, 1.0))]
    cols = [SLATE, "6E7F95", GREY]
    ends = []
    t = np.linspace(0, 1, 10)
    for k, ((cx, cy), (ex, ey)) in enumerate(paths):
        bx = (1 - t) ** 2 * start[0] + 2 * (1 - t) * t * cx + t ** 2 * ex
        by = (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * cy + t ** 2 * ey
        ax.plot(bx, by, color=c(cols[k]), lw=2.2, marker="o", ms=3.5, zorder=3)
        ends.append(np.array([ex, ey]))
        text(ax, ex + 0.12, ey, f"machine {k}", size=11, ha="left", color=cols[k])
    mean = np.mean(ends, axis=0)
    for e in ends:
        arrow(ax, tuple(e), tuple(mean), color=ORANGE, lw=1.5, ls="--", ms=10, shrink=4)
    ax.plot([mean[0]], [mean[1]], marker="*", ms=20, color=c(ORANGE), zorder=5)
    text(ax, mean[0] + 0.22, mean[1] - 0.22, "average", size=11.5, weight="bold", color=ORANGE, ha="left")
    ax.plot([start[0]], [start[1]], "o", ms=9, color=c(INK), zorder=4)
    text(ax, start[0] - 0.18, start[1], "last\naverage", size=10.5, ha="right")
    text(ax, 2.75, 0.35, "each copy trains alone on its own samples, then Allreduce(sum) / R:\nall copies are equal again",
         size=11)
    ax.plot([5.75, 5.75], [0.2, 4.0], color=c(GREY_MID), lw=1)
    # right: the loop
    text(ax, 6.05, 3.95, "Our rule: decide when to average", size=14, weight="bold", ha="left", color=ORANGE)
    nodes = [(6.1, 2.75, "train 4 steps\n(no messages)", GREY_LIGHT, None),
             (8.15, 2.75, "drift d on 65,536\nsampled weights", ORANGE_LIGHT, ORANGE),
             (10.2, 2.75, "Allreduce(MAX) of d\n8 bytes", ORANGE_LIGHT, ORANGE)]
    for x, y, lab, fc, ec in nodes:
        chip(ax, x, y, 1.8, 0.85, lab, fc=fc, ec=ec, size=10.5)
    arrow(ax, (7.92, 3.17), (8.13, 3.17), color=INK, lw=1.5, ms=11)
    arrow(ax, (9.97, 3.17), (10.18, 3.17), color=INK, lw=1.5, ms=11)
    # decision
    dx, dy = 11.1, 1.75
    from matplotlib.patches import Polygon
    ax.add_patch(Polygon([(dx, dy + 0.55), (dx + 0.95, dy), (dx, dy - 0.55), (dx - 0.95, dy)], closed=True,
                         fc="#FFFFFF", ec=c(INK), lw=1.3, zorder=2))
    text(ax, dx, dy, "d > threshold\nor 256 steps?", size=9.5)
    arrow(ax, (11.1, 2.73), (11.1, 2.32), color=INK, lw=1.5, ms=11)
    chip(ax, 7.2, 0.35, 2.6, 0.8, "average the weights\nover the sample team", fc=SLATE_LIGHT, ec=SLATE, size=10.5)
    arrow(ax, (11.1, 1.18), (9.82, 0.75), color=SLATE, lw=1.6, ms=11)
    text(ax, 10.85, 0.75, "yes", size=10.5, color=SLATE, weight="bold")
    arrow(ax, (10.13, 1.75), (7.0, 2.73), color=GREY, lw=1.5, ms=11, rad=-0.15)
    text(ax, 8.6, 1.75, "no", size=10.5, color=GREY, weight="bold")
    arrow(ax, (7.18, 0.75), (6.6, 2.73), color=SLATE, lw=1.5, ms=11, rad=-0.25)
    return save(fig, "m_averaging_method")


ALL = [title_motif, one_machine, two_machines, grid2d, paper_vs_ours, novelty, averaging_method, stack, architecture]

if __name__ == "__main__":
    for f in ALL:
        print(f())
