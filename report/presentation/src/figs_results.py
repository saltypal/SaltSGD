"""Simplified result plots, read straight from results/aws/<experiment>/*.json."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np

from style import (GREY, GREY_LIGHT, GREY_MID, INK, ORANGE, ORANGE_LIGHT, ORANGE_MID, RED, RESULTS, SLATE,
                   SLATE_LIGHT, c, clean_axes, plt, save)


def res(rel):
    return json.load(open(RESULTS / rel))


def _bar_labels(ax, ys, vals, fmt, missing=None, dx=4):
    for i, (y, v) in enumerate(zip(ys, vals)):
        if v is None:
            ax.text(22, y, missing[i], va="center", fontsize=12.5, color=c(RED))
        else:
            ax.text(v + dx, y, fmt(v), va="center", fontsize=13.5, fontweight="bold", color=c(INK))


def methods():
    """Time to target, 4 processes on 2 machines (A2)."""
    runs = [("PyTorch DDP\n(baseline)", "A2/s0_torchddp.json", GREY_MID),
            ("MPI data parallel\n(baseline)", "A2/s0_ddp.json", GREY_MID),
            ("Local SGD 4 × 1, fixed τ = 8\n(baseline)", "A2/s0_local.json", SLATE),
            ("2D grid 2 × 2,\nfixed τ = 8", "A2/s0_2d.json", ORANGE_MID),
            ("2D grid 2 × 2, adaptive,\nthreshold 10⁻³", "A2/s0_2d_drift.json", ORANGE)]
    vals = [res(f)["result"]["time_to_target_s"] for _, f, _ in runs]
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    fig.subplots_adjust(left=0.31, right=0.97, top=0.91, bottom=0.14)
    ys = np.arange(len(runs))[::-1]
    ax.barh(ys, [v or 0 for v in vals], color=[c(col) for _, _, col in runs], height=0.6, zorder=2)
    def stopped(f):
        d = res(f)
        return (f"stopped at {d['config']['max_time']:.0f} s with {100 * d['result']['final_test_acc']:.1f} % "
                f"({d['result']['time_per_step_ms']:.0f} ms per step)")
    _bar_labels(ax, ys, vals, lambda v: f"{v:.0f} s", missing=[stopped(f) for _, f, _ in runs])
    ax.set_title("2 machines × 2 processes (4 processes)", loc="left", fontsize=12.5, color=c(GREY))
    ax.set_yticks(ys, [r[0] for r in runs], fontsize=12.5)
    ax.set_xlim(0, 185)
    ax.set_ylim(-0.6, len(runs) - 0.5)
    ax.set_xlabel("seconds of training to reach 97.61 % held-out accuracy")
    clean_axes(ax)
    return save(fig, "r_methods")


def grid_shapes():
    """Same 16 processes on 8 machines, only the grid shape changes (A4)."""
    shapes = ["16x1", "8x2", "4x4", "2x8", "1x16"]
    vals = [res(f"A4/url_k16_2d_{s}.json")["result"]["time_to_target_s"] for s in shapes]
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.92, bottom=0.25)
    cols = [SLATE, "6E7F95", ORANGE_MID, "F08A3A", ORANGE]
    ax.bar(range(5), vals, color=[c(x) for x in cols], width=0.62, zorder=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 5, f"{v:.0f} s", ha="center", fontsize=14, fontweight="bold", color=c(INK))
    ax.set_xticks(range(5), [s.replace("x", " × ") for s in shapes], fontsize=13.5)
    ax.set_ylabel("seconds to reach 97.61 % accuracy")
    ax.set_ylim(0, 280)
    ax.text(0, -40, "samples split only", ha="center", fontsize=11.5, color=c(SLATE), va="top")
    ax.text(4, -40, "features split only", ha="center", fontsize=11.5, color=c(ORANGE), va="top")
    ax.text(2, -40, "R × C grid (R sample groups × C feature groups)", ha="center", fontsize=11.5, color=c(GREY), va="top")
    ax.set_title("8 machines × 2 processes (16 processes), fixed τ = 8", loc="left", fontsize=12.5, color=c(GREY))
    clean_axes(ax, "y")
    return save(fig, "r_grid")


def averaging():
    """When each rule averaged, over the same 2D 4x2 run (A5, A5b): ticks = averaging rounds."""
    rules = [("fixed τ = 8", "A5/fixed_tau8_2d.json", SLATE),
             ("fixed τ = 64", "A5/fixed_tau64_2d.json", "6E7F95"),
             ("fixed τ = 256", "A5b/fixed_tau256_2d.json", GREY),
             ("adaptive, threshold 10⁻⁴", "A5/drift_1e-4_2d.json", ORANGE)]
    fig = plt.figure(figsize=(12.1, 4.3))
    ax = fig.add_axes([0.17, 0.2, 0.48, 0.64])
    fig.text(0.01, 0.97, "4 machines × 2 processes, grid 4 × 2 (8 processes)", fontsize=12.5, color=c(GREY), va="top")
    for i, (lab, f, col) in enumerate(rules):
        d = res(f)
        y = len(rules) - 1 - i
        steps = [s for s in d["avg_steps"] if s <= 3800]
        ax.vlines(steps, y - 0.3, y + 0.3, color=c(col), lw=1.6 if len(steps) < 100 else 0.7)
        r = d["result"]
        gb = (r["col_bytes"] + r.get("drift_bytes", 0)) / 1e9   # across machines only
        stats = [f"{r['avg_rounds']}", f"{gb:.2f} GB", f"{r['time_to_target_s']:.1f} s"]
        for j, s in enumerate(stats):
            ax.text(4100 + j * 850, y, s, va="center", ha="right" if False else "left", fontsize=13.5,
                    fontweight="bold" if col == ORANGE else "normal", color=c(INK), clip_on=False)
    for j, h in enumerate(["rounds", "sent between\nmachines", "seconds to\n97.61 %"]):
        ax.text(4100 + j * 850, len(rules) - 0.35, h, va="bottom", fontsize=11.5, color=c(GREY), clip_on=False)
    ax.set_yticks(range(len(rules)), [r[0] for r in rules][::-1], fontsize=12.5)
    ax.set_xlim(0, 3800)
    ax.set_ylim(-0.6, len(rules) - 0.4)
    ax.set_xlabel("training step  (each tick = one weight-averaging round across machines)")
    clean_axes(ax, "none")
    ax.spines["left"].set_visible(False)
    return save(fig, "r_averaging")


def scaling_and_network():
    """(a) one process per machine, feature split, 1-8 machines (A2 serial + S). (b) CloudWatch: the cap."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.1, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.17, wspace=0.28)
    pts = [(1, res("A2/s0_serial.json")), (2, res("S/fsplit_n2.json")), (4, res("S/fsplit_n4.json")),
           (8, res("S/fsplit_n8.json"))]
    vals = [d["result"]["time_to_target_s"] for _, d in pts]
    a.bar(range(4), vals, color=[c(GREY_MID)] + [c(ORANGE)] * 3, width=0.6, zorder=2)
    for i, v in enumerate(vals):
        a.text(i, v + 0.4, f"{v:.1f} s", ha="center", fontsize=13.5, fontweight="bold")
    a.set_xticks(range(4), ["1", "2", "4", "8"], fontsize=13)
    a.set_xlabel("N machines × 1 process (1 thread)")
    a.set_ylabel("seconds to reach 97.61 % accuracy")
    a.set_ylim(0, 21)
    a.set_title("(a) 1 process per machine: feature split 1 × N", loc="left", fontsize=13.5)
    clean_axes(a, "y")
    # network
    data = json.load(open(RESULTS / "network" / "cloudwatch.json"))["MetricDataResults"]
    ist = timezone(timedelta(hours=5, minutes=30))
    series = {}
    for r in data:
        node, name = r["Label"].split(":")
        if name != "NetworkOut":
            continue
        for t, v in zip(r["Timestamps"], r["Values"]):
            tt = datetime.fromisoformat(t).astimezone(ist).replace(tzinfo=None)
            series.setdefault(tt, []).append(v * 8 / 300 / 1e9)
    ts = sorted(t for t in series if t.hour * 60 + t.minute >= 17 * 60 + 50)
    ys = [max(series[t]) for t in ts]
    b.plot(ts, ys, color=c(SLATE), lw=2.4, marker="o", ms=4)
    b.axhline(0.39, color=c(ORANGE), ls="--", lw=1.6)
    b.text(ts[0], 0.55, "cap: 0.39 Gbit/s", color=c(ORANGE), fontsize=12, fontweight="bold")
    b.set_ylabel("busiest node, Gbit/s out\n(5-min average)")
    b.set_title("(b) AWS network on our 8 machines (CloudWatch)", loc="left", fontsize=13.5)
    import matplotlib.dates as md
    b.xaxis.set_major_formatter(md.DateFormatter("%H:%M"))
    b.set_xlabel("time (IST)")
    clean_axes(b, "y")
    return save(fig, "r_scale")


def novelty_at_work():
    """A5/A5b only: 4 machines x 2 processes, grid 4 x 2. (a) when each rule averaged; (b) accuracy over time."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.1, 4.7))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.15, wspace=0.25)
    fig.text(0.01, 0.98, "4 machines × 2 processes, grid 4 × 2 (8 processes)", fontsize=12.5, color=c(GREY), va="top")
    runs = [("adaptive, threshold 10⁻⁵", "A5b/drift_1e-5_2d.json", "F4A261", "v"),
            ("adaptive, threshold 10⁻⁴", "A5/drift_1e-4_2d.json", ORANGE, "o"),
            ("adaptive, threshold 10⁻³", "A5/drift_1e-3_2d.json", SLATE, "s"),
            ("adaptive, threshold 10⁻²", "A5/drift_1e-2_2d.json", "6E7F95", "^"),
            ("fixed τ = 256", "A5b/fixed_tau256_2d.json", GREY, "x")]
    for lab, f, col, m in runs:
        st = [0] + [x for x in res(f)["avg_steps"] if x <= 1500]
        a.plot(st[1:], np.diff(st), color=c(col), marker=m, ms=6, lw=2.0, label=lab,
               ls="--" if "fixed" in lab else "-")
    a.axhline(256, color=c(INK), ls=":", lw=1.0)
    a.set_xlabel("training step")
    a.set_ylabel("steps since the previous average")
    a.set_ylim(0, 300)
    a.set_xlim(0, 1500)
    a.legend(loc="lower right", fontsize=10)
    a.set_title("(a) when each rule averaged (limit 256 steps)", loc="left", fontsize=13.5)
    clean_axes(a, "y")
    curves = [("fixed τ = 8", "A5/fixed_tau8_2d.json", SLATE, "-"),
              ("fixed τ = 256", "A5b/fixed_tau256_2d.json", GREY, "--"),
              ("adaptive, threshold 10⁻⁴", "A5/drift_1e-4_2d.json", ORANGE, "-")]
    for lab, f, col, ls in curves:
        cv = np.array(res(f)["curve"])
        b.plot(cv[:, 1], cv[:, 2] * 100, color=c(col), ls=ls, lw=2.4, label=lab, marker="o", ms=3.5)
    b.axhline(97.61, color=c(INK), ls=":", lw=1.2)
    b.text(88, 97.66, "target 97.61 %", ha="right", va="bottom", fontsize=11.5, color=c(INK))
    b.set_xlim(0, 92)
    b.set_ylim(95.0, 98.0)
    b.set_xlabel("training time (s)")
    b.set_ylabel("held-out accuracy (%)")
    b.legend(loc="lower right", fontsize=11)
    b.set_title("(b) accuracy over training time", loc="left", fontsize=13.5)
    clean_axes(b, "y")
    return save(fig, "r_novelty")


def comm_timeline():
    """Which team sends what, step by step, over the first 96 steps (url model, C = 2)."""
    steps = np.arange(1, 97)
    avg_mb = 4 * (65536 * 256 / 2 + 256 * 256 + 3 * 256 + 1) / 1e6       # one average, C = 2
    adaptive = [s for s in res("A5/drift_1e-4_2d.json")["avg_steps"] if s <= 96]
    rows = [  # label, event steps, colour, line width, right-hand text
        ("Data parallel (baseline)", steps, GREY, 1.0, f"96 × 67 MB = 6.4 GB over the network"),
        ("HybridSGD feature team,\ns-step with s = 4", steps[3::4], "B9814E", 2.0, "24 messages (linear models only)"),
        ("Our feature team", steps, ORANGE, 1.0, "96 × 128 KB = 12.6 MB inside one machine"),
        ("Sample team, fixed τ = 8", steps[7::8], SLATE, 2.4, f"12 × {avg_mb:.0f} MB = {12 * avg_mb / 1000:.2f} GB over the network"),
        ("Sample team, adaptive 10⁻⁴ (ours)", np.array(adaptive), ORANGE, 2.4,
         f"{len(adaptive)} × {avg_mb:.0f} MB = {len(adaptive) * avg_mb:.0f} MB, plus 8-byte checks"),
    ]
    fig = plt.figure(figsize=(12.1, 3.9))
    ax = fig.add_axes([0.2, 0.17, 0.42, 0.78])
    n = len(rows)
    for i, (lab, ev, col, lw, right) in enumerate(rows):
        y = n - 1 - i
        ax.vlines(ev, y - 0.3, y + 0.3, color=c(col), lw=lw)
        ax.text(101, y, right, va="center", fontsize=12, color=c(INK), clip_on=False,
                fontweight="bold" if "ours" in lab else "normal")
        if "adaptive" in lab:
            chk = steps[3::4]
            ax.plot(chk, [y - 0.42] * len(chk), "o", ms=2.2, color=c(GREY), clip_on=False)
    ax.set_yticks(range(n), [r[0] for r in rows][::-1], fontsize=12)
    ax.set_xlim(0, 97)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("training step  (each line = one message;  grey dots = 8-byte drift checks)")
    clean_axes(ax, "none")
    ax.spines["left"].set_visible(False)
    return save(fig, "r_comm_timeline")


ALL = [methods, grid_shapes, averaging, novelty_at_work, scaling_and_network, comm_timeline]

if __name__ == "__main__":
    for f in ALL:
        print(f())
