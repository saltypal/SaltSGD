"""Where the time goes, in the dashboard's three parts: computing, feature team, averaging (network).

Two panels, each with ONE setup so the bars compare fairly:
  (a) 4 machines x 2 processes, grid 4 x 2: how often we average (fixed tau 8, tau 256, adaptive)
  (b) 8 machines x 2 processes (16 processes), tau 8: the grid shape (16 x 1 ... 1 x 16)
Colours match the dashboard's time split. The 8-byte drift check is counted as averaging.
Output: figures/fig_time_split.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
RESULTS = ROOT / "results" / "aws"
OUT = ROOT / "figures" / "fig_time_split.png"

COMPUTE, FEATURE, AVERAGING = "#9e9e9e", "#1f77b4", "#d62728"
INK = "#232F3E"

PANELS = [
    ("(a) How often we average", "4 machines × 2 processes, grid 4 × 2",
     [("every 8 steps (fixed τ = 8)", "A5/fixed_tau8_2d"),
      ("every 256 steps (fixed τ = 256)", "A5b/fixed_tau256_2d"),
      ("adaptive (threshold 10⁻⁴)", "A5/drift_1e-4_2d")]),
    ("(b) How we split the 16 processes", "8 machines × 2 processes, averaging every 8 steps",
     [("16 × 1   samples only", "A4/url_k16_2d_16x1"),
      ("8 × 2", "A4/url_k16_2d_8x2"),
      ("4 × 4", "A4/url_k16_2d_4x4"),
      ("2 × 8", "A4/url_k16_2d_2x8"),
      ("1 × 16   features only", "A4/url_k16_2d_1x16")]),
]


def split(path):
    """(compute %, feature team %, averaging %, ms per step) of one run."""
    r = json.load(open(RESULTS / f"{path}.json"))["result"]
    compute, feature = r["compute_s"], r["row_comm_s"]
    averaging = r["col_comm_s"] + r["drift_comm_s"]
    total = compute + feature + averaging
    return 100 * compute / total, 100 * feature / total, 100 * averaging / total, r["time_per_step_ms"]


def draw_panel(ax, title, setup, bars):
    for i, (name, path) in enumerate(bars):
        y = len(bars) - 1 - i
        left = 0
        *parts, ms = split(path)
        for pct, colour in zip(parts, (COMPUTE, FEATURE, AVERAGING)):
            ax.barh(y, pct, left=left, color=colour, height=0.66)
            if pct >= 6:
                ax.text(left + pct / 2, y, f"{pct:.0f} %", ha="center", va="center", fontsize=12,
                        fontweight="bold", color="white")
            left += pct
        ax.text(101.5, y, f"{ms:.1f} ms per step", va="center", fontsize=12, color=INK)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars][::-1], fontsize=12.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(bars) - 0.4)
    ax.set_title(f"{title}\n{setup}", loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=10, linespacing=1.4)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100 %"], fontsize=11)


def main():
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.2), gridspec_kw={"height_ratios": [3, 5]})
    for ax, (title, setup, bars) in zip(axes, PANELS):
        draw_panel(ax, title, setup, bars)
    axes[1].set_xlabel("share of the training time", fontsize=12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (COMPUTE, FEATURE, AVERAGING)]
    fig.legend(handles, ["computing", "feature team, every step (shared memory when the team fits in one machine)",
                         "averaging (network)"], loc="lower center", ncol=3, frameon=False, fontsize=11.5)
    fig.subplots_adjust(left=0.24, right=0.86, top=0.91, bottom=0.12, hspace=0.62)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(OUT)


if __name__ == "__main__":
    main()
