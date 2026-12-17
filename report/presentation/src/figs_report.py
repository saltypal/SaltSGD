"""Extra figures for the written report (machine scaling A3r, feature count A6)."""
import json
import numpy as np
from style import GREY, GREY_MID, INK, ORANGE, SLATE, RESULTS, c, clean_axes, plt, save


def machine_scaling():
    """A3r (journal 21:04-21:14): 2D grid R x 2, adaptive averaging, rows per second and time to target."""
    m = [1, 2, 4, 8]
    ttt = [22.9, 23.8, 27.1, 29.5]
    rps = [23, 45, 72, 132]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.17, wspace=0.3)
    a.bar(range(4), rps, color=c(ORANGE), width=0.6, zorder=2)
    a.plot(range(4), [23 * x for x in m], color=c(INK), ls=":", lw=1.3, label="ideal (linear)")
    for i, v in enumerate(rps):
        a.text(i, v + 4, f"{v} k", ha="center", fontsize=12, fontweight="bold")
    a.set_xticks(range(4), [str(x) for x in m]); a.set_xlabel("N machines × 2 processes, grid N × 2")
    a.set_ylabel("training rows per second (thousands)"); a.legend(loc="upper left")
    a.set_title("(a) throughput", loc="left", fontsize=13); clean_axes(a, "y")
    b.bar(range(4), ttt, color=c(SLATE), width=0.6, zorder=2)
    for i, v in enumerate(ttt):
        b.text(i, v + 0.6, f"{v:.1f} s", ha="center", fontsize=12, fontweight="bold")
    b.set_xticks(range(4), [str(x) for x in m]); b.set_xlabel("N machines × 2 processes, grid N × 2")
    b.set_ylabel("seconds to reach 97.61 % accuracy"); b.set_ylim(0, 35)
    b.set_title("(b) time to target", loc="left", fontsize=13); clean_axes(b, "y")
    fig.suptitle("2 processes per machine: grid N × 2, adaptive threshold 10⁻³", x=0.01, ha="left", fontsize=12, color=c(GREY_MID))
    return save(fig, "rep_machine_scaling")


def feature_count():
    """A6: ms per step, data parallel vs 2D 4x2, for 16k and 65k features."""
    lab = ["16,384 features", "65,536 features"]
    ddp, d2 = [84.67, 406.96], [9.94, 23.00]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.89, bottom=0.14)
    x = np.arange(2)
    ax.bar(x - 0.18, ddp, 0.34, color=c(GREY_MID), label="MPI data parallel, grid 8 × 1", zorder=2)
    ax.bar(x + 0.18, d2, 0.34, color=c(ORANGE), label="2D grid 4 × 2, fixed τ = 8", zorder=2)
    for i in range(2):
        ax.text(i - 0.18, ddp[i] + 6, f"{ddp[i]:.0f}", ha="center", fontsize=11)
        ax.text(i + 0.18, d2[i] + 6, f"{d2[i]:.0f}  ({ddp[i]/d2[i]:.1f}×)", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(x, lab); ax.set_ylabel("ms per training step"); ax.legend(loc="upper left")
    ax.set_title("4 machines × 2 processes (8 processes)", loc="left", fontsize=12, color=c(GREY_MID))
    clean_axes(ax, "y")
    return save(fig, "rep_feature_count")


def breakdown():
    """A2 only (2 machines x 2 processes): ms per step split into compute and communication."""
    runs = [("PyTorch DDP, 4 × 1", "s0_torchddp"), ("MPI data parallel, 4 × 1", "s0_ddp"),
            ("Local SGD 4 × 1, fixed τ = 8", "s0_local"), ("2D grid 2 × 2, fixed τ = 8", "s0_2d"),
            ("2D grid 2 × 2, adaptive 10⁻³", "s0_2d_drift")]
    parts = [("compute", "compute_s", ORANGE), ("feature team (inside a machine)", "row_comm_s", SLATE),
             ("sample team / gradient (across machines)", "col_comm_s", GREY_MID)]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    fig.subplots_adjust(left=0.32, right=0.97, top=0.88, bottom=0.32)
    ys = np.arange(len(runs))[::-1]
    tot = np.zeros(len(runs))
    for lab, key, col in parts:
        v = []
        for _, name in runs:
            r = json.load(open(RESULTS / "A2" / f"{name}.json"))["result"]
            x = r.get(key, 0) or 0
            if key == "col_comm_s":
                x += r.get("drift_comm_s", 0) or 0
            v.append(1000 * x / r["steps"])
        ax.barh(ys, v, left=tot, color=c(col), height=0.6, label=lab, zorder=2)
        tot += np.array(v)
    for y, (_, name) in zip(ys, runs):
        r = json.load(open(RESULTS / "A2" / f"{name}.json"))["result"]
        if r.get("compute_s") is None:          # PyTorch DDP overlaps both; only the total is known
            ms = r["time_per_step_ms"]
            ax.barh([y], [ms], color="none", edgecolor=c(GREY_MID), hatch="///", height=0.6,
                    label="total (DDP overlaps compute and communication)", zorder=2)
            tot[list(ys).index(y)] = ms
    for y, t in zip(ys, tot):
        ax.text(t + 4, y, f"{t:.1f} ms", va="center", fontsize=11)
    ax.set_yticks(ys, [r[0] for r in runs])
    ax.set_xlabel("ms per training step")
    ax.set_xlim(0, max(tot) * 1.15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2, fontsize=9, frameon=False)
    ax.set_title("2 machines × 2 processes (4 processes)", loc="left", fontsize=12, color=c(GREY_MID))
    clean_axes(ax, "x")
    return save(fig, "rep_breakdown")


def more_data():
    """One slide: A3r machine scaling + A7r dataset size. All 2 processes per machine, grid N x 2, threshold 1e-3."""
    m = [1, 2, 4, 8]
    rps, ttt = [23, 45, 72, 132], [22.9, 23.8, 27.1, 29.5]
    fig, (a, b, d) = plt.subplots(1, 3, figsize=(12.1, 4.1))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.8, bottom=0.17, wspace=0.32)
    fig.text(0.01, 0.98, "All runs: N machines × 2 processes, grid N × 2, adaptive threshold 10⁻³",
             fontsize=12.5, color=c(GREY), va="top")
    a.bar(range(4), rps, color=c(ORANGE), width=0.6, zorder=2)
    for i, v in enumerate(rps):
        a.text(i, v + 3, f"{v} k", ha="center", fontsize=12, fontweight="bold")
    a.set_xticks(range(4), [str(x) for x in m]); a.set_xlabel("machines N")
    a.set_ylabel("rows per second (thousands)"); a.set_ylim(0, 150)
    a.set_title("(a) throughput: 5.7× from 1 to 8", loc="left", fontsize=13); clean_axes(a, "y")
    b.bar(range(4), ttt, color=c(SLATE), width=0.6, zorder=2)
    for i, v in enumerate(ttt):
        b.text(i, v + 0.6, f"{v:.1f} s", ha="center", fontsize=12, fontweight="bold")
    b.set_xticks(range(4), [str(x) for x in m]); b.set_xlabel("machines N")
    b.set_ylabel("seconds to 97.61 %"); b.set_ylim(0, 35)
    b.set_title("(b) time to target: flat", loc="left", fontsize=13); clean_axes(b, "y")
    x = np.arange(3)
    strong, weak = [23.9, 27.6, 27.0], [24.3, 26.2, 26.7]
    d.bar(x - 0.18, strong, 0.34, color=c(SLATE), label="all rows (strong)", zorder=2)
    d.bar(x + 0.18, weak, 0.34, color=c(ORANGE), label="rows grow with N: ¼, ½, all (weak)", zorder=2)
    for i in range(3):
        d.text(i - 0.18, strong[i] + 0.5, f"{strong[i]:.1f}", ha="center", fontsize=10.5)
        d.text(i + 0.18, weak[i] + 0.5, f"{weak[i]:.1f}", ha="center", fontsize=10.5)
    d.set_xticks(x, ["1", "2", "4"]); d.set_xlabel("machines N")
    d.set_ylabel("seconds to 97.61 %"); d.set_ylim(0, 40)
    d.legend(loc="upper left", fontsize=9.5)
    d.set_title("(c) dataset size: no effect", loc="left", fontsize=13); clean_axes(d, "y")
    return save(fig, "r_more_data")


ALL = [machine_scaling, feature_count, breakdown, more_data]

if __name__ == "__main__":
    print(machine_scaling(), feature_count(), breakdown())
