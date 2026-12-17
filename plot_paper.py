"""Figures for the journal paper (IEEE Access, two columns), drawn from the result JSONs only.

    python plot_paper.py            -> figures/paper/*.png  (300 dpi)

One function per figure; every number comes from results/aws/**.json or results/aws/network/cloudwatch.json.
Single-column figures are 3.5 in wide, page-wide figures 7.1 in. Fonts are 8 pt so they match the text.
"""
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
AWS = ROOT / "results" / "aws"
OUT = ROOT / "figures" / "paper"
COL, PAGE = 3.5, 7.1                       # inches

# categorical slots in fixed order (validated palette, light mode)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY, INK, SOFT = "#9e9e9e", "#222222", "#6b6b6b"
# time components: the same colours in every figure
COMPUTE, FEATURE, AVERAGING, GRADIENT = GREY, BLUE, ORANGE, RED

TARGET = 0.9761
B, H = 128, 256                            # batch, hidden width


# ---------------------------------------------------------------------------------------------- data helpers
def run(path):
    """config, result and curve of one run, e.g. run('A5/drift_1e-4_2d')."""
    return json.load(open(AWS / f"{path}.json"))


def res(path):
    return run(path)["result"]


def per_step_ms(r, key):
    return 1000 * (r[key] or 0) / r["steps"]


def fit(name, layout):
    return json.load(open(AWS / f"bench_{name}.json"))["fit"][layout]


def allreduce_s(q, nbytes, f, nic_share=1):
    """alpha-beta Allreduce time; nic_share = processes that push through one network card."""
    if q <= 1:
        return 0.0
    return f["a_s"] * math.log2(q) + 2 * (q - 1) / q * nbytes * f["b_s_per_byte"] * nic_share


# ---------------------------------------------------------------------------------------------- style
def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": SOFT,
        "ytick.color": SOFT, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.4, "savefig.dpi": 300, "font.family": "DejaVu Sans",
    })


def panel(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontweight="bold", fontsize=8, pad=4)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(OUT / f"{name}.png")


def hbars(ax, labels, values, colors, fmt="{:.1f} s", notes=None):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colors, height=0.62, edgecolor="white", linewidth=0.8)
    for yi, v, n in zip(y, values, notes or [None] * len(values)):
        ax.text(v * 1.08 if ax.get_xscale() == "log" else v + max(values) * 0.015, yi, n or fmt.format(v), va="center", fontsize=7, color=INK)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)


def stacked_ms(ax, labels, parts, names, colors, xmax=None, hatch_rows=()):
    """Horizontal stacked bars of milliseconds per step; bars longer than xmax are cut and labelled with an arrow."""
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    totals = np.sum(np.asarray(parts, float), axis=0)
    xmax = xmax or totals.max() * 1.18
    for vals, name, colr in zip(parts, names, colors):
        vals = np.asarray(vals, float)
        start = np.minimum(left, xmax)
        width = np.minimum(left + vals, xmax) - start
        bars = ax.barh(y, width, left=start, color=colr, height=0.62, edgecolor="white", linewidth=0.8, label=name)
        for i in hatch_rows:
            if width[i] > 0:
                bars[i].set_hatch("////")
                bars[i].set_alpha(0.6)
        left += vals
    for yi, tot in zip(y, totals):
        txt = f"{tot:.1f}" if tot <= xmax else f"{tot:.0f} ms →"
        if tot > xmax and parts[0][len(y) - 1 - yi] > 0:     # say how the cut bar splits
            txt = f"{tot:.0f} ms → ({parts[0][len(y) - 1 - yi]:.0f} computing)"
        ax.text(min(tot, xmax) + xmax * 0.012, yi, txt, va="center", fontsize=7)
    ax.set_xlim(0, xmax * 1.16)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)


# ---------------------------------------------------------------------------------------------- figures
METHODS_2M = [   # (label, path, colour): 4 processes on 2 machines (A2)
    ("single process", "A2/s0_serial", GREY),
    ("feature split 1×4", "A2/s0_fsplit", BLUE),
    ("2D 2×2, adaptive", "A2/s0_2d_drift", GREEN),
    ("2D 2×2, fixed τ = 8", "A2/s0_2d", AQUA),
    ("local SGD 4×1, τ = 8", "A2/s0_local", YELLOW),
    ("PyTorch DDP 4×1", "A2/s0_torchddp", VIOLET),
    ("MPI data parallel 4×1", "A2/s0_ddp", RED),
]


def fig_methods():
    """(a) seconds to the target; (b) milliseconds per step split into its parts. 2 machines x 2 processes."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE, 2.0), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.85})
    labels, vals, cols, notes = [], [], [], []
    for lab, path, colr in METHODS_2M:
        r = res(path)
        labels.append(lab)
        cols.append(colr)
        if r["time_to_target_s"]:
            vals.append(r["time_to_target_s"])
            notes.append(None)
        else:   # not reached: the bar shows the extrapolated time, hatched
            steps = 4200
            vals.append(steps * r["time_per_step_ms"] / 1000)
            notes.append(f"≈ {vals[-1] / 60:.0f} min*")
    hbars(a, labels, vals, cols, notes=notes)
    for patch, n in zip(a.patches, notes):
        if n:
            patch.set_hatch("////")
            patch.set_alpha(0.55)
    a.set_xscale("log")
    a.set_xlim(8, 2e4)
    a.set_xticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"])
    a.set_xlabel("seconds to 97.61 % accuracy (log scale)")
    panel(a, "a")

    comp, feat, avg, grad = [], [], [], []
    for lab, path, colr in METHODS_2M:
        r = res(path)
        if r["compute_s"] is None:              # PyTorch DDP overlaps compute and communication
            comp.append(0); feat.append(0); avg.append(0); grad.append(r["time_per_step_ms"])
            continue
        comp.append(per_step_ms(r, "compute_s"))
        feat.append(per_step_ms(r, "row_comm_s"))
        is_dp = run(path)["config"]["mode"] == "ddp"
        a_ms = per_step_ms(r, "col_comm_s") + per_step_ms(r, "drift_comm_s")
        avg.append(0 if is_dp else a_ms)
        grad.append(a_ms if is_dp else 0)
    stacked_ms(b, labels, [comp, feat, avg, grad],
               ["computing", "feature team (every step, inside a machine)", "weight averaging (network)",
                "gradient Allreduce (network; hatched: overlapped with computing)"],
               [COMPUTE, FEATURE, AVERAGING, GRADIENT], xmax=50, hatch_rows=(5,))
    b.set_xlabel("milliseconds per step")
    fig.legend(*b.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=6.8, handlelength=1.2,
               bbox_to_anchor=(0.6, -0.3))
    panel(b, "b")
    save(fig, "p_methods")


def fig_convergence():
    """Evaluation accuracy against training step: every method follows the same curve per step."""
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for lab, path, colr in METHODS_2M:
        c = np.array(run(path)["curve"])
        ax.plot(c[:, 0], 100 * c[:, 2], color=colr, label=lab, marker="o", ms=2.2, lw=1.1)
    ax.axhline(100 * TARGET, color=SOFT, ls="--", lw=0.8)
    ax.text(150, 100 * TARGET + 0.08, "target 97.61 %", fontsize=6.5, color=SOFT)
    ax.set_xlim(0, 4300)
    ax.set_ylim(94, 98)
    ax.set_xlabel("training step")
    ax.set_ylabel("evaluation accuracy (%)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.24), fontsize=6.5, handlelength=1.4,
              columnspacing=0.8)
    save(fig, "p_convergence")


SHAPES = ["16x1", "8x2", "4x4", "2x8", "1x16"]


def fig_grid_shape():
    """(a) seconds to target per grid shape; (b) ms per step split; 16 processes on 8 machines, tau = 8."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE, 1.9), gridspec_kw={"wspace": 0.75})
    rs = [res(f"A4/url_k16_2d_{s}") for s in SHAPES]
    labels = [s.replace("x", " × ") + ("  (local SGD)" if s == "16x1" else "  (feature split)" if s == "1x16" else "")
              for s in SHAPES]
    hbars(a, labels, [r["time_to_target_s"] for r in rs], [BLUE] * 5)
    a.set_xlabel("seconds to 97.61 % accuracy")
    a.set_xlim(0, 300)
    panel(a, "a")
    stacked_ms(b, labels, [[per_step_ms(r, "compute_s") for r in rs], [per_step_ms(r, "row_comm_s") for r in rs],
                           [per_step_ms(r, "col_comm_s") for r in rs]],
               ["computing", "feature team (every step)", "weight averaging (every 8 steps)"],
               [COMPUTE, FEATURE, AVERAGING])
    b.set_xlabel("milliseconds per step")
    b.legend(loc="upper center", bbox_to_anchor=(0.4, -0.3), ncol=3, fontsize=6.5, handlelength=1)
    panel(b, "b")
    save(fig, "p_grid_shape")


def model_comm_ms(cfg, r, nic_share):
    """Feature-team plus sample-team communication per step predicted by the alpha-beta model."""
    intra, inter = fit("intra", "intra"), fit("inter", "inter")
    R, C, F = cfg["R"], cfg["C"], 2 ** int(cfg["data"].split("_k")[1])
    tau = r["steps"] / r["avg_rounds"] if R > 1 else 1
    row = allreduce_s(C, 4 * B * H, intra if C <= cfg["ppn"] else inter, nic_share if C > cfg["ppn"] else 1)
    col = allreduce_s(R, 4 * (F * H / C + H * H + 3 * H + 1), inter, nic_share) / tau
    return 1000 * row, 1000 * col


def fig_cost_model():
    """Measured communication per step against the alpha-beta model, per grid shape (A4)."""
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    meas, plain, shared = [], [], []
    for s in SHAPES:
        d = run(f"A4/url_k16_2d_{s}")
        r = d["result"]
        meas.append(per_step_ms(r, "row_comm_s") + per_step_ms(r, "col_comm_s"))
        plain.append(sum(model_comm_ms(d["config"], r, 1)))
        shared.append(sum(model_comm_ms(d["config"], r, d["config"]["ppn"])))
    x = np.arange(len(SHAPES))
    w = 0.27
    ax.bar(x - w, meas, w, color=BLUE, label="measured")
    ax.bar(x, shared, w, color=ORANGE, label="model, 2 processes share a network card")
    ax.bar(x + w, plain, w, color=YELLOW, label="model, benchmark bandwidth")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xticks(x, [s.replace("x", "×") for s in SHAPES])
    ax.set_xlabel("grid R × C (16 processes, 8 machines, τ = 8)")
    ax.set_ylabel("communication per step (ms)")
    ax.legend(fontsize=6.3, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1)
    save(fig, "p_cost_model")
    return meas, shared, plain


RULES = [   # (label, path, colour): 4 machines x 2 processes, grid 4 x 2
    ("fixed τ = 1", "A5/fixed_tau1_2d", RED),
    ("post-local SGD", "A5/postlocal_2d", MAGENTA),
    ("AdaComm", "A5/adacomm_2d", VIOLET),
    ("fixed τ = 8", "A5/fixed_tau8_2d", YELLOW),
    ("fixed τ = 64", "A5/fixed_tau64_2d", AQUA),
    ("fixed τ = 256", "A5b/fixed_tau256_2d", GREY),
    ("adaptive, 10⁻⁴", "A5/drift_1e-4_2d", GREEN),
]


def fig_averaging():
    """(a) the averaging moments of each rule; (b) accuracy against gigabytes sent between machines."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE, 2.1), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})
    for i, (lab, path, colr) in enumerate(RULES[::-1]):
        steps = [s for s in run(path)["avg_steps"] if s <= 2000]
        a.vlines(steps, i - 0.32, i + 0.32, color=colr, lw=0.6 if len(steps) > 100 else 1.2)
    a.set_yticks(range(len(RULES)), [lab for lab, _, _ in RULES[::-1]])
    a.set_xlim(0, 2000)
    a.set_xlabel("training step (each tick is one average across machines)")
    a.grid(axis="y", visible=False)
    a.tick_params(axis="y", length=0)
    panel(a, "a")
    for lab, path, colr in RULES:
        d = run(path)
        c = np.array(d["curve"])
        r = d["result"]
        gb_per_round = r["col_bytes"] / max(r["avg_rounds"], 1) / 1e9
        keep = c[:, 4] > 0                          # points before the first average sent nothing
        b.plot(c[keep, 4] * gb_per_round, 100 * c[keep, 2], color=colr, label=lab, marker="o", ms=2, lw=1.1)
    b.axhline(100 * TARGET, color=SOFT, ls="--", lw=0.8)
    b.set_xscale("log")
    b.set_xlim(0.02, 100)
    b.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    b.set_ylim(95, 98)
    b.set_xlabel("gigabytes sent between machines (sample team)")
    b.set_ylabel("evaluation accuracy (%)")
    b.legend(fontsize=6.3, ncol=4, loc="upper center", bbox_to_anchor=(-0.25, -0.3), handlelength=1.2,
             columnspacing=0.9)
    panel(b, "b")
    save(fig, "p_averaging")


DRIFTS = [("threshold 10⁻⁵", "A5b/drift_1e-5_2d", RED), ("threshold 10⁻⁴", "A5/drift_1e-4_2d", GREEN),
          ("threshold 10⁻³", "A5/drift_1e-3_2d", BLUE), ("threshold 10⁻²", "A5/drift_1e-2_2d", GREY)]


def fig_adaptive():
    """(a) interval between averages chosen by each threshold; (b) accuracy over time vs fixed tau."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(PAGE, 2.0), gridspec_kw={"wspace": 0.28})
    for lab, path, colr in DRIFTS:
        s = np.array([0] + run(path)["avg_steps"])
        a.step(s[1:], np.diff(s), where="post", color=colr, label=lab, marker="o", ms=2.2)
    a.axhline(256, color=SOFT, ls=":", lw=0.8)
    a.text(1000, 264, "cap τ_max = 256", fontsize=6.5, color=SOFT)
    a.set_xlim(0, 2000)
    a.set_ylim(0, 290)
    a.set_xlabel("training step of the average")
    a.set_ylabel("steps since the previous average")
    a.legend(fontsize=6.3, loc="lower right")
    panel(a, "a")
    for lab, path, colr in [("fixed τ = 8", "A5/fixed_tau8_2d", YELLOW), ("fixed τ = 64", "A5/fixed_tau64_2d", AQUA),
                            ("fixed τ = 256", "A5b/fixed_tau256_2d", GREY),
                            ("adaptive, 10⁻⁴", "A5/drift_1e-4_2d", GREEN)]:
        c = np.array(run(path)["curve"])
        b.plot(c[:, 1], 100 * c[:, 2], color=colr, label=lab, marker="o", ms=2)
    b.axhline(100 * TARGET, color=SOFT, ls="--", lw=0.8)
    b.set_ylim(95, 98)
    b.set_xlabel("training time (s)")
    b.set_ylabel("evaluation accuracy (%)")
    b.legend(fontsize=6.3, loc="lower right")
    panel(b, "b")
    save(fig, "p_adaptive")


def fig_scaling():
    """(a) speed-up of the feature split with one process per machine; (b) sample-direction scaling
    (throughput and time to target, indexed to one machine); (c) dataset size."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(PAGE, 2.0), gridspec_kw={"wspace": 0.42})
    base = res("A2/s0_serial")["time_to_target_s"]
    nodes = [1, 2, 4, 8]
    fs = [base] + [res(f"S/fsplit_n{n}")["time_to_target_s"] for n in (2, 4, 8)]
    a.plot(nodes, nodes, color=SOFT, ls="--", lw=0.8, label="ideal")
    a.plot(nodes, [base / t for t in fs], color=BLUE, marker="o", ms=4, label="feature split 1 × N")
    dr = [res(f"S/2d_drift_n{n}")["time_to_target_s"] for n in (4, 8)]
    a.plot([4, 8], [base / t for t in dr], color=GREEN, marker="s", ms=4, label="2D, adaptive")
    for n, t in zip(nodes, fs):
        a.annotate(f"{base / t:.2f}×", (n, base / t), xytext=(3, -9), textcoords="offset points", fontsize=6.5)
    a.set_xscale("log", base=2)
    a.set_xticks(nodes, [str(n) for n in nodes])
    a.set_ylim(0, 8.5)
    a.set_xlabel("machines (1 process each)")
    a.set_ylabel("speed-up over one process")
    a.legend(fontsize=6.3, loc="upper left")
    panel(a, "a")

    rs = [res(f"A3r/2d_drift_n{n}") for n in nodes]
    thr = [n * B * r["steps"] / r["train_time_s"] for n, r in zip(nodes, rs)]
    ttt = [r["time_to_target_s"] for r in rs]
    b.plot(nodes, [t / thr[0] for t in thr], color=BLUE, marker="o", ms=4, label="training rows per second")
    b.plot(nodes, [t / ttt[0] for t in ttt], color=ORANGE, marker="s", ms=4, label="seconds to target")
    b.plot(nodes, nodes, color=SOFT, ls="--", lw=0.8, label="ideal throughput")
    for n, v in zip(nodes, thr):
        b.annotate(f"{v / thr[0]:.1f}×", (n, v / thr[0]), xytext=(-14, 4), textcoords="offset points", fontsize=6.5)
    b.set_xscale("log", base=2)
    b.set_xticks(nodes, [str(n) for n in nodes])
    b.set_ylim(0, 8.5)
    b.set_xlabel("machines (grid N × 2)")
    b.set_ylabel("relative to one machine")
    b.legend(fontsize=6.3, loc="upper left")
    panel(b, "b")

    strong = [res(f"A7r/strong_n{n}")["time_to_target_s"] for n in (1, 2, 4)]
    weak = [res(f"A7r/weak_n{n}")["time_to_target_s"] for n in (1, 2, 4)]
    x = np.arange(3)
    c.bar(x - 0.19, strong, 0.36, color=BLUE, label="all rows on every team")
    c.bar(x + 0.19, weak, 0.36, color=AQUA, label="¼, ½, all rows")
    c.set_xticks(x, ["1", "2", "4"])
    c.set_ylim(0, 40)
    c.set_xlabel("machines (grid N × 2)")
    c.set_ylabel("seconds to target")
    c.legend(fontsize=6.3, loc="upper left")
    panel(c, "c")
    save(fig, "p_scaling")


def fig_features_fp16():
    """(a) ms per step vs input width, DP and 2D; (b) bytes per step from the model; (c) fp16 accuracy; (d) MB/round."""
    fig, axs = plt.subplots(1, 4, figsize=(PAGE, 1.95), gridspec_kw={"wspace": 0.55})
    a, b, c, d = axs
    ks = [14, 16]
    dp = [res(f"A6/k{k}_ddp")["time_per_step_ms"] for k in ks]
    td = [res(f"A6/k{k}_2d_C2")["time_per_step_ms"] for k in ks]
    x = np.arange(2)
    a.bar(x - 0.19, dp, 0.36, color=RED, label="data parallel")
    a.bar(x + 0.19, td, 0.36, color=BLUE, label="2D grid")
    for xi, p, q in zip(x, dp, td):
        a.text(xi, max(p, q) + 15, f"{p / q:.1f}× faster", ha="center", fontsize=6.3)
    a.set_xticks(x, ["16,384", "65,536"])
    a.set_ylim(0, 640)
    a.set_xlabel("input features")
    a.set_ylabel("ms per step")
    a.legend(fontsize=6, loc="upper left")
    panel(a, "a")

    F = np.array([2 ** k for k in (14, 16, 18, 20)])
    params = F * H + H * H + 3 * H + 1
    b.plot(F, 4 * params / 1e6, color=RED, marker="o", ms=3, label="data parallel")
    b.plot(F, (4 * B * H + 4 * (F * H / 2 + H * H) / 8) / 1e6, color=BLUE, marker="o", ms=3,
           label="2D, C = 2, τ = 8")
    b.set_xscale("log", base=2)
    b.set_yscale("log")
    b.set_xticks(F, ["2¹⁴", "2¹⁶", "2¹⁸", "2²⁰"])
    b.set_xlabel("input features")
    b.set_ylabel("MB sent per step")
    b.legend(fontsize=6, loc="upper left")
    panel(b, "b")

    for lab, path, colr, ls in [("fp32", "A11r/fp32_2d", BLUE, "-"), ("fp16", "A11r/fp16_2d", ORANGE, "--")]:
        cv = np.array(run(path)["curve"])
        c.plot(cv[:, 0], 100 * cv[:, 2], color=colr, ls=ls, label=lab, marker="o", ms=2)
    c.set_xlim(0, 3500)
    c.set_ylim(95, 98)
    c.set_xlabel("training step")
    c.set_ylabel("eval. accuracy (%)")
    c.legend(fontsize=6.3, loc="lower right")
    panel(c, "c")

    mb = [res(p)["col_bytes"] / res(p)["avg_rounds"] / 1e6 for p in ("A11r/fp32_2d", "A11r/fp16_2d")]
    d.bar([0, 1], mb, 0.55, color=[BLUE, ORANGE])
    for xi, v in enumerate(mb):
        d.text(xi, v + 0.8, f"{v:.1f}", ha="center", fontsize=6.5)
    d.set_xticks([0, 1], ["fp32", "fp16"])
    d.set_ylim(0, 40)
    d.set_ylabel("MB per average, per process")
    d.grid(axis="x", visible=False)
    panel(d, "d")
    save(fig, "p_features_fp16")


def fig_network():
    """Outgoing traffic per node from CloudWatch (5-minute averages)."""
    ist = timezone(timedelta(hours=5, minutes=30))
    data = json.load(open(AWS / "network" / "cloudwatch.json"))["MetricDataResults"]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    series = []
    for r in data:
        node, metric = r["Label"].split(":")
        if metric != "NetworkOut":
            continue
        pts = sorted(zip(r["Timestamps"], r["Values"]))
        t = [datetime.fromisoformat(s).astimezone(ist).replace(tzinfo=None) for s, _ in pts]
        series.append((int(node[4:]), t, [v * 8 / 300 / 1e9 for _, v in pts]))
    cols = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
    for n, t, v in sorted(series):
        ax.plot(t, v, color=cols[n % 8], lw=1, marker="o", ms=1.8, label=f"node {n}")
    ax.axhline(0.39, color=INK, ls="--", lw=0.8)
    ax.text(datetime(2026, 12, 6, 16, 22), 0.55, "0.39 Gbit/s baseline", fontsize=6.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlabel("time of day (IST), 6 December 2026")
    ax.set_ylabel("outgoing Gbit/s per node")
    ax.legend(ncol=4, fontsize=5.8, loc="upper right", handlelength=1, columnspacing=0.6)
    ax.set_ylim(0, 5.6)
    save(fig, "p_network")


def fig_timeline():
    """Which team sends what over the first 96 steps (url model, C = 2)."""
    steps = np.arange(1, 97)
    avg_mb = 4 * (2 ** 16 * H / 2 + H * H + 3 * H + 1) / 1e6
    adaptive = [s for s in run("A5/drift_1e-4_2d")["avg_steps"] if s <= 96]
    rows = [  # label, steps with a message, colour, line width, text on the right
        ("data parallelism", steps, RED, 0.7, "96 × 67 MB = 6.4 GB over the network"),
        ("HybridSGD feature team, s-step, s = 4", steps[3::4], VIOLET, 1.3, "24 larger messages (base paper)"),
        ("our feature team", steps, BLUE, 0.7, "96 × 128 KB = 12.6 MB inside one machine"),
        ("sample team, fixed τ = 8", steps[7::8], YELLOW, 1.6,
         f"12 × {avg_mb:.1f} MB = {12 * avg_mb / 1000:.2f} GB over the network"),
        ("sample team, adaptive θ = 10⁻⁴", np.array(adaptive), GREEN, 1.6,
         f"{len(adaptive)} × {avg_mb:.1f} MB = {len(adaptive) * avg_mb:.0f} MB, plus 24 checks of 8 bytes"),
    ]
    fig, ax = plt.subplots(figsize=(PAGE, 1.75))
    n = len(rows)
    for i, (lab, ev, colr, lw, right) in enumerate(rows):
        y = n - 1 - i
        ax.vlines(ev, y - 0.3, y + 0.3, color=colr, lw=lw)
        ax.text(99, y, right, va="center", fontsize=7, clip_on=False)
        if "adaptive" in lab:
            ax.plot(steps[3::4], [y - 0.42] * 24, "o", ms=1.4, color=GREY, clip_on=False)
    ax.set_yticks(range(n), [r[0] for r in rows][::-1])
    ax.set_xlim(0, 97)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("training step (each line is one message; grey dots are drift checks)")
    ax.grid(False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "p_timeline")


def main():
    style()
    fig_timeline()
    fig_methods()
    fig_convergence()
    fig_grid_shape()
    meas, shared, plain = fig_cost_model()
    print("cost model (ms/step) measured / NIC-shared model / plain model:",
          [f"{m:.2f}/{s:.2f}/{p:.2f}" for m, s, p in zip(meas, shared, plain)])
    fig_averaging()
    fig_adaptive()
    fig_scaling()
    fig_features_fp16()
    fig_network()


if __name__ == "__main__":
    main()
