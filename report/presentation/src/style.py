"""Shared look for every figure and the deck: one palette, one font, small drawing helpers.

Colour meaning is fixed across the whole deck:
    ORANGE = feature team / inside one machine / ours
    SLATE  = sample team / across machines
    GREY   = baselines and neutral structure
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
DECK_DIR = HERE.parent
FIG_DIR = DECK_DIR / "fig"
PROJECT = DECK_DIR.parent.parent          # SaltSGD/
RESULTS = PROJECT / "results" / "aws"

# ---- palette (hex without '#', usable by python-pptx too) -------------------------------------------
INK = "232F3E"          # text, outlines
ORANGE = "EC7211"       # accent: feature team, ours
ORANGE_MID = "F5A55B"
ORANGE_LIGHT = "FDE6D0"
SLATE = "3E5F7E"        # sample team, across machines
SLATE_LIGHT = "DCE5EE"
GREY = "8C96A1"
GREY_MID = "C4CAD0"
GREY_LIGHT = "F1F3F5"
GREEN = "2E8B57"        # only for "reached / ok" marks
RED = "C0392B"          # only for "did not reach"


def c(hex_):
    """'EC7211' -> '#EC7211' for matplotlib."""
    return "#" + hex_


plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 13,
    "axes.edgecolor": c(GREY),
    "axes.labelcolor": c(INK),
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.titlecolor": c(INK),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": c(INK),
    "ytick.color": c(INK),
    "axes.grid": False,
    "legend.frameon": False,
    "savefig.dpi": 220,
    "savefig.facecolor": "white",
    "mathtext.fontset": "dejavusans",
})


# ---- canvas helpers ------------------------------------------------------------------------------------
def canvas(w_in, h_in, xmax=None, ymax=None):
    """A blank drawing area whose data units are inches (so shapes keep their proportions)."""
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax or w_in)
    ax.set_ylim(0, ymax or h_in)
    ax.set_axis_off()
    return fig, ax


def save(fig, name, transparent=False):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, transparent=transparent)
    plt.close(fig)
    return path


def box(ax, x, y, w, h, fc=GREY_LIGHT, ec=None, lw=1.2, r=0.08, ls="-", z=1, alpha=1.0):
    """Rounded rectangle; (x, y) is the lower-left corner."""
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=c(fc) if fc else "none", ec=c(ec) if ec else "none", lw=lw, ls=ls,
                       zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def rect(ax, x, y, w, h, fc=GREY_LIGHT, ec=None, lw=1.0, z=1, hatch=None, alpha=1.0):
    p = plt.Rectangle((x, y), w, h, fc=c(fc) if fc else "none", ec=c(ec) if ec else "none", lw=lw,
                      zorder=z, hatch=hatch, alpha=alpha)
    ax.add_patch(p)
    return p


def text(ax, x, y, s, size=13, color=INK, weight="normal", ha="center", va="center", z=5, **kw):
    return ax.text(x, y, s, fontsize=size, color=c(color), fontweight=weight, ha=ha, va=va, zorder=z, **kw)


def arrow(ax, p0, p1, color=GREY, lw=1.8, style="-|>", ms=14, rad=0.0, z=4, ls="-", shrink=0):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=c(color), lw=lw,
                        connectionstyle=f"arc3,rad={rad}", zorder=z, linestyle=ls,
                        shrinkA=shrink, shrinkB=shrink)
    ax.add_patch(a)
    return a


def chip(ax, x, y, w, h, label, fc, ec=None, size=11, color=INK, weight="normal", r=0.05):
    """A small labelled rounded block (used for processes, layers, data blocks)."""
    box(ax, x, y, w, h, fc=fc, ec=ec, r=r, z=2)
    text(ax, x + w / 2, y + h / 2, label, size=size, color=color, weight=weight, z=3)


def clean_axes(ax, grid_axis="x"):
    """Quiet chart frame: light grid on one axis, no top/right spines."""
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=c(GREY_LIGHT), lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color(c(GREY_MID))
    ax.spines["bottom"].set_color(c(GREY_MID))
    ax.tick_params(length=0)
