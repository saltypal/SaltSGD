"""Figures for the opening part (problem, data centres, papers, metrics, SGD).

Every number is read from results/aws (JSON) or written next to its source.
"""
import json

import numpy as np

from style import (GREY, GREY_LIGHT, GREY_MID, INK, ORANGE, ORANGE_LIGHT, ORANGE_MID, RESULTS, SLATE,
                   SLATE_LIGHT, arrow, box, c, canvas, chip, clean_axes, plt, save, text)


def load(rel):
    return json.load(open(RESULTS / rel))


# ---------------------------------------------------------------------------------------------- problem
def step_time():
    """One training step, 4 processes on 2 machines: how much is maths, how much is talking (A2)."""
    ddp = load("A2/s0_ddp.json")["result"]
    ours = load("A2/s0_2d_drift.json")["result"]
    tddp = load("A2/s0_torchddp.json")["result"]
    per = lambda r, k: 1000 * r[k] / r["steps"]
    split = lambda r: (per(r, "compute_s"), r["time_per_step_ms"] - per(r, "compute_s"))
    rows = [  # label, compute ms, talk ms, total ms (None = not split); talk = step time - compute
        ("Ours: 2D grid +\nadaptive averaging", *split(ours), None),
        ("PyTorch DDP\n(baseline)", None, None, tddp["time_per_step_ms"]),
        ("MPI data parallel\n(baseline)", *split(ddp), None),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    fig.subplots_adjust(left=0.27, right=0.97, top=0.88, bottom=0.17)
    for i, (lab, comp, talk, total) in enumerate(rows):
        if total is None:
            ax.barh(i, comp, color=c(INK), height=0.55, zorder=2)
            ax.barh(i, talk, left=comp, color=c(ORANGE), height=0.55, zorder=2)
            total = comp + talk
        else:
            ax.barh(i, total, color=c(GREY_MID), height=0.55, zorder=2)
        ax.text(total + 6, i, f"{total:.1f} ms" if total < 10 else f"{total:.0f} ms", va="center",
                fontsize=13, color=c(INK), fontweight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=12.5)
    ax.set_xlim(0, 400)
    ax.set_xlabel("time for one training step (ms)")
    clean_axes(ax)
    # legend drawn by hand, above the plot
    for x0, col, lab in [(0.27, INK, "computing"), (0.47, ORANGE, "sending data"), (0.69, GREY_MID, "total (not split)")]:
        fig.patches.append(plt.Rectangle((x0, 0.925), 0.022, 0.035, transform=fig.transFigure, color=c(col)))
        fig.text(x0 + 0.03, 0.942, lab, va="center", fontsize=12, color=c(INK))
    return save(fig, "p_step_time")


def datacenter():
    """Talking inside a machine vs between machines: measured on our AWS nodes (A0 bench, CloudWatch)."""
    fig, ax = canvas(7.4, 4.9)
    for i, x0 in enumerate([0.25, 4.25]):
        box(ax, x0, 1.15, 2.9, 2.9, fc="FFFFFF", ec=INK, lw=1.6, r=0.12)
        text(ax, x0 + 1.45, 3.75, f"machine {i}", size=13, weight="bold")
        for j, cx in enumerate([x0 + 0.3, x0 + 1.65]):
            box(ax, cx, 1.9, 0.95, 1.2, fc=ORANGE_LIGHT, ec=ORANGE, r=0.06)
            text(ax, cx + 0.475, 2.5, f"core\n{j}", size=11.5)
        arrow(ax, (x0 + 1.27, 2.5), (x0 + 1.63, 2.5), color=ORANGE, style="<|-|>", lw=2.2, ms=12)
        text(ax, x0 + 1.45, 1.5, "shared memory", size=11, color=ORANGE, weight="bold")
    # network link
    arrow(ax, (3.17, 3.3), (4.23, 3.3), color=SLATE, style="<|-|>", lw=2.6, ms=14)
    text(ax, 3.7, 3.55, "network", size=11, color=SLATE, weight="bold")
    # measured numbers
    text(ax, 0.25, 0.72, "inside a machine:", size=12, ha="left", color=ORANGE, weight="bold")
    text(ax, 2.2, 0.72, "3.7 µs start-up,  2.9 GB/s", size=12, ha="left")
    text(ax, 0.25, 0.32, "between machines:", size=12, ha="left", color=SLATE, weight="bold")
    text(ax, 2.2, 0.32, "51 µs start-up,  1.0 GB/s  (0.05 GB/s once AWS throttles)", size=12, ha="left")
    text(ax, 3.7, 4.6, "Measured on our AWS machines (MPI Allreduce benchmark)", size=11.5, color=GREY)
    return save(fig, "p_datacenter")


def papers_timeline():
    """The papers this work builds on, on one time axis; the base paper in orange."""
    items = [  # year, short label, above?
        (2005, "MPICH collectives\nThakur et al.", True),
        (2009, "url dataset\nMa et al.", False),
        (2017, "FedAvg\nMcMahan et al.", True),
        (2019, "Local SGD\nStich", False),
        (2019.6, "AdaComm\nWang & Joshi", True),
        (2020, "Post-local SGD\nLin et al.", False),
        (2020.5, "PyTorch DDP\nLi et al.", True),
        (2020.8, "s-step SGD\nDevarakonda &\nDemmel", False),
        (2025, "HybridSGD (base paper)\nDevarakonda & Kannan", True),
    ]
    fig, ax = canvas(12.1, 2.9)
    years = ["2005", "2009", "2017", "2019", "2019", "2020", "2020", "2020", "2025"]
    xs = [0.85 + i * (10.0 / (len(items) - 1)) for i in range(len(items))]
    ax.plot([0.4, 11.7], [1.45, 1.45], color=c(GREY_MID), lw=2, zorder=1)
    for x, yr, (_, lab, up) in zip(xs, years, items):
        base = "base" in lab
        col = ORANGE if base else INK
        ax.plot([x], [1.45], "o", ms=13 if base else 9, color=c(col), zorder=3)
        text(ax, x, 1.45 + (-0.3 if up else 0.3), yr, size=11, color=ORANGE if base else GREY, weight="bold")
        y1 = 2.0 if up else 0.85
        ax.plot([x, x], [1.45, y1], color=c(GREY_MID), lw=1, zorder=0)
        text(ax, x, y1 + (0.32 if up else -0.32), lab, size=11.5, color=col, weight="bold" if base else "normal")
    return save(fig, "p_papers")


def metrics():
    """Anatomy of one run (A2, 2D + adaptive averaging): what each metric reads off."""
    run = load("A2/s0_2d_drift.json")
    target = json.load(open(RESULTS.parent / "targets.json"))
    tgt = float(target.get("url_k16", target) if isinstance(target, dict) else target)
    curve = np.array(run["curve"])
    t, acc = curve[:, 1], curve[:, 2] * 100
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    fig.subplots_adjust(left=0.12, right=0.96, top=0.95, bottom=0.14)
    ax.plot(t, acc, color=c(ORANGE), lw=2.6, marker="o", ms=4, zorder=3)
    ax.axhline(tgt * 100, color=c(INK), ls="--", lw=1.2)
    ax.text(0.5, tgt * 100 + 0.08, f"target {tgt*100:.2f} %  (99 % of the best single-machine accuracy)",
            fontsize=11.5, color=c(INK), va="bottom")
    ttt = run["result"]["time_to_target_s"]
    ax.annotate("", xy=(ttt, 95.2), xytext=(0, 95.2), arrowprops=dict(arrowstyle="<|-|>", color=c(SLATE), lw=1.8))
    ax.text(ttt / 2, 95.32, f"time to target = {ttt:.1f} s", ha="center", fontsize=12.5, color=c(SLATE),
            fontweight="bold")
    ax.axvline(ttt, color=c(SLATE), lw=1, ls=":")
    ax.set_xlabel("training time (s), evaluation excluded")
    ax.set_ylabel("accuracy on held-out data (%)")
    ax.set_ylim(94.9, 98.0)
    ax.set_xlim(0, ttt * 1.12)
    clean_axes(ax, "y")
    return save(fig, "p_metrics")


def sgd_vs_adam():
    """(a) numbers kept per weight, (b) first-layer rows changed per step (url_k16, batch 128)."""
    # mean unique columns in a batch of 128 url_k16 rows, measured on the prepared data: 2,238 of 65,536
    touched, F = 2238, 65536
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 4.5))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.2, wspace=0.55)
    a.bar([0, 1], [1, 3], color=[c(ORANGE), c(GREY_MID)], width=0.6, zorder=2)
    for i, (v, s) in enumerate([(1, "w"), (3, "w, m, v")]):
        a.text(i, v + 0.08, s, ha="center", fontsize=13, color=c(INK))
    a.set_xticks([0, 1], ["SGD", "Adam"], fontsize=13)
    a.set_ylim(0, 3.6)
    a.set_yticks([0, 1, 2, 3])
    a.set_title("numbers stored\nper weight", fontsize=13, loc="left")
    clean_axes(a, "y")
    b.bar([0, 1], [100 * touched / F, 100], color=[c(ORANGE), c(GREY_MID)], width=0.6, zorder=2)
    b.text(0, 100 * touched / F + 3, f"{100*touched/F:.1f} %", ha="center", fontsize=13, fontweight="bold")
    b.text(1, 103, "100 %", ha="center", fontsize=13)
    b.set_xticks([0, 1], ["SGD\n(sparse)", "Adam\n(dense)"], fontsize=13)
    b.set_ylim(0, 115)
    b.set_ylabel("% of rows")
    b.set_title("first-layer rows changed\nin one step", fontsize=13, loc="left")
    clean_axes(b, "y")
    return save(fig, "p_sgd")


ALL = [step_time, datacenter, papers_timeline, metrics, sgd_vs_adam]

if __name__ == "__main__":
    for f in ALL:
        print(f())
