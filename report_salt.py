"""report_salt.py: turn the run JSONs under results/ into figures (PNG) and tables (CSV + Markdown).

    .venv/bin/python report_salt.py [--results results] [--figures figures] [--tables tables]

PLAN-FINAL.md section 8. Every run JSON (section 4.3) becomes one row of a pandas DataFrame
(config + result flattened). The experiment ID is the name of the folder the JSON sits in
(results/aws/A2/x.json -> "A2", results/local/L3/x.json -> "L3"); the platform is "aws" if the path
contains an "aws" folder, else "laptop".

Each figure and table is one small function. A function raises SkipFigure when its data is missing;
main() prints a one-line message and moves on, so the script runs with whatever data exists.

File layout (top to bottom):
    1. constants (sizes, colors, method order and labels, dataset facts)
    2. loader     (JSON files -> DataFrame, bench fits, tests, targets)
    3. data helpers   (filter, medians, cost model)
    4. drawing helpers (style, bars, lines, saving)
    5. figures    (one function each, numbered as in PLAN section 8)
    6. tables
    7. FIGURES / TABLES registry and main()

To add a figure: write a function `fig_x(res) -> Figure`, then add it to FIGURES at the bottom.
"""
import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no screen needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# =============================================================================================
# 1. Constants
# =============================================================================================

# ---- figure size (IEEE two-column paper) and resolution
DPI = 300
COL_W = 3.5      # inches, one column
PAGE_W = 7.16    # inches, both columns
ROW_H = 2.1      # inches, height of one row of panels

# ---- fonts (points)
FONT = 7
FONT_SMALL = 6

# ---- chart chrome (dataviz reference palette, light mode)
SURFACE = "#ffffff"     # also used as the 'surface gap' between touching bars
INK = "#191919"         # titles, values
INK_2 = "#666666"       # axis titles, tick labels, legend text
GRID = "#e7e7e7"        # hairline gridlines
BASELINE = "#c2c2c2"    # axis lines
NEUTRAL = "#9c9c9c"     # reference lines (ideal scaling, target)

# ---- categorical palette, in its validated order (adjacent pairs are colour-blind safe)
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# ---- one sequential hue (blue), light -> dark; used for ordered values (lr, tau, C)
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
ORANGE_RAMP = ["#f9a77c", "#f47230", "#b8501c"]   # tints/shades of slot 2 (drift thresholds)

# ---- methods: display order (top to bottom in bar charts), labels, colours, markers.
# Colours follow the method in every figure. The order equals the palette order, so
# neighbouring bars always get a colour-blind-safe pair.
METHOD_ORDER = ["2d", "2d_drift", "ddp", "torchddp", "local", "fsplit", "serial", "serial_omp"]
METHOD_LABELS = {
    "2d": "2D",
    "2d_drift": "2D + drift",
    "ddp": "MPI DDP",
    "torchddp": "PyTorch DDP",
    "local": "Local SGD",
    "fsplit": "Feature split",
    "serial": "Serial",
    "serial_omp": "Serial",
}
METHOD_COLORS = dict(zip(METHOD_ORDER, SLOT))
METHOD_MARKERS = dict(zip(METHOD_ORDER, ["o", "s", "^", "v", "D", "P", "X", "*"]))

# ---- time breakdown components (per step, milliseconds)
COMPONENTS = [
    ("compute_ms", "Compute"),
    ("row_ms", "Row comm (feature team)"),
    ("col_ms", "Column comm (sample team)"),
]
COMPONENT_COLORS = {"compute_ms": SLOT[0], "row_ms": SLOT[1], "col_ms": SLOT[2]}
UNSPLIT_COLOR = BASELINE   # torchddp: total time only, drawn hatched
UNSPLIT_LABEL = "Total (not split)"

# ---- platforms
PLATFORM_LABELS = {"laptop": "Laptop", "aws": "AWS EC2"}
PLATFORM_COLORS = {"laptop": NEUTRAL, "aws": BLUE_RAMP[3]}

# ---- datasets
DATA_ORDER = ["url_k14", "url_k16", "url_k18", "url_k20", "higgs", "a9a"]
FIXED_FEATURES = {"higgs": 28, "a9a": 123}            # url_kNN has 2**NN features
NNZ_PER_ROW = {"url": 116.0, "higgs": 28.0, "a9a": 14.0}   # non-zeros per sample (cost model)

# ---- tables
MAIN_TABLE_EXPERIMENTS = ["A2", "L3"]   # experiments that feed T-main ...
MAIN_TABLE_SCALING = "A3"                # ... plus this one at its largest P per dataset

# ---- result fields that must exist as numeric columns (older JSONs may lack some)
NUMERIC_RESULT_FIELDS = [
    "time_to_target_s", "steps_to_target", "final_test_acc", "final_test_loss", "train_time_s",
    "time_per_step_ms", "compute_s", "row_comm_s", "col_comm_s", "drift_comm_s", "comm_fraction",
    "row_bytes", "col_bytes", "drift_bytes", "row_bytes_ring", "col_bytes_ring", "avg_rounds",
    "steps", "peak_rss_mb", "wall_s", "cost_usd", "row_param_spread",
]
NUMERIC_CONFIG_FIELDS = ["P", "R", "C", "nodes", "ppn", "threads", "tau", "drift", "hidden",
                         "batch", "frac", "seed", "lr"]
TEXT_CONFIG_FIELDS = ["data", "mode", "avg", "host_type"]


class SkipFigure(Exception):
    """Raised by a figure/table function when the data it needs is not there."""


# =============================================================================================
# 2. Loader
# =============================================================================================

@dataclass
class Results:
    runs: pd.DataFrame                              # one row per training run
    benches: list = field(default_factory=list)     # bench_mpi.py JSONs (+ "platform", "path")
    tests: dict = None                              # results/**/tests.json, or None
    targets: dict = field(default_factory=dict)     # {platform: {data: target accuracy}}


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def is_run(doc):
    return isinstance(doc, dict) and {"config", "result", "curve"} <= doc.keys()


def is_bench(doc):
    return isinstance(doc, dict) and {"measurements", "fit"} <= doc.keys()


def platform_of(path):
    return "aws" if "aws" in Path(path).parts else "laptop"


def dataset_family(data):
    """url_k16 -> url, higgs -> higgs."""
    return "url" if str(data).startswith("url") else str(data)


def n_features(data):
    """Number of input features of a dataset name."""
    match = re.fullmatch(r"url_k(\d+)", str(data))
    if match:
        return 2 ** int(match.group(1))
    return FIXED_FEATURES.get(str(data), np.nan)


def data_label(data):
    match = re.fullmatch(r"url_k(\d+)", str(data))
    if match:
        return f"url ($F=2^{{{match.group(1)}}}$)"
    return {"higgs": "HIGGS", "a9a": "a9a"}.get(str(data), str(data))


def method_key(mode, threads, avg):
    """Which method a run is: the mode, with serial split by threads and 2d split by schedule."""
    if mode == "serial" and threads > 1:
        return "serial_omp"
    if mode == "2d" and avg == "drift":
        return "2d_drift"
    return mode


def method_label(method, R, C, threads):
    """Short display label, e.g. '2D 2x4', 'Serial (4 thr)', 'MPI DDP'."""
    base = METHOD_LABELS.get(method, method)
    if method.startswith("2d"):
        shape = f"{int(R)}×{int(C)}"
        return f"2D {shape}" + (" + drift" if method == "2d_drift" else "")
    if method in ("serial", "serial_omp"):
        return f"{base} ({int(threads)} thr)"
    return base


def flatten_run(doc, path, root):
    """One run JSON -> one flat dict (config, result, env_*, curve, avg_steps, bookkeeping)."""
    row = dict(doc["config"])
    row.update(doc["result"])
    row.update({f"env_{key}": value for key, value in doc.get("env", {}).items()})
    row["curve"] = doc.get("curve", [])
    row["avg_steps"] = doc.get("avg_steps", [])
    row["file"] = str(Path(path).relative_to(root))
    row["experiment"] = Path(path).parent.name
    row["platform"] = platform_of(path)
    return row


def add_derived_columns(df):
    """Columns every figure uses: method, label, dataset family, features, per-step times."""
    for name in NUMERIC_RESULT_FIELDS + NUMERIC_CONFIG_FIELDS:
        if name not in df:
            df[name] = np.nan
        df[name] = pd.to_numeric(df[name], errors="coerce")
    for name in TEXT_CONFIG_FIELDS:
        if name not in df:
            df[name] = ""
        df[name] = df[name].fillna("").astype(str)

    df["threads"] = df["threads"].fillna(1)
    df["method"] = [method_key(m, t, a) for m, t, a in zip(df["mode"], df["threads"], df["avg"])]
    df["label"] = [method_label(m, r, c, t)
                   for m, r, c, t in zip(df["method"], df["R"], df["C"], df["threads"])]
    df["family"] = df["data"].map(dataset_family)
    df["features"] = df["data"].map(n_features)

    steps = df["steps"].where(df["steps"] > 0)
    df["compute_ms"] = 1000 * df["compute_s"] / steps
    df["row_ms"] = 1000 * df["row_comm_s"] / steps
    df["col_ms"] = 1000 * df["col_comm_s"] / steps
    df["total_ms"] = df["time_per_step_ms"]
    df["total_bytes"] = df[["row_bytes", "col_bytes", "drift_bytes"]].sum(axis=1, min_count=1)
    return df


SUPERSEDED_SUFFIX = "_oldcheck"   # runs kept for the record but replaced by a fixed version (A2 drift)


def use_reruns(df):
    """An experiment folder "<X>r" holds re-runs of <X> made after the 18:35 network throttling:
    its runs replace <X>'s and are filed under <X>. Matching runs keep their order (file name stem minus the
    re-run prefix); runs of <X> with no re-run stay."""
    for rerun in sorted(e for e in df["experiment"].unique() if e.endswith("r") and e[:-1] in set(df["experiment"])):
        base = rerun[:-1]
        replaced = set(df.loc[df["experiment"] == rerun, "stem"].str.replace(r"^k(\d+)_2d$", r"k\1_2d_C2", regex=True))
        df = df[~((df["experiment"] == base) & df["stem"].isin(replaced))]
        df.loc[df["experiment"] == rerun, "experiment"] = base
    return df


def load_runs(root):
    rows = []
    for path in sorted(Path(root).rglob("*.json")):
        if path.stem.endswith(SUPERSEDED_SUFFIX):
            continue
        doc = read_json(path)
        if is_run(doc):
            row = flatten_run(doc, path, root)
            row["stem"] = path.stem
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["experiment"] = df["experiment"].replace({"A7r": "A7", "A9r": "A9", "A3r": "A3", "A5b": "A5"})   # new on url only
    return add_derived_columns(use_reruns(df))


def load_benches(root):
    benches = []
    for path in sorted(Path(root).rglob("*.json")):
        doc = read_json(path)
        if is_bench(doc):
            doc["platform"] = platform_of(path)
            doc["path"] = str(path)
            benches.append(doc)
    return benches


def load_tests(root):
    """The first results/**/tests.json: {test id: {"pass": bool, other numbers...}}."""
    for path in sorted(Path(root).rglob("tests.json")):
        doc = read_json(path)
        if isinstance(doc, dict):
            return doc
    return None


def load_targets(root):
    """{platform: {data: target}} from every targets.json (results/targets.json, results/local/...)."""
    targets = {}
    for path in sorted(Path(root).rglob("targets.json")):
        doc = read_json(path)
        if isinstance(doc, dict):
            platform = "laptop" if "local" in path.parts else "aws"   # results/targets.json = AWS
            targets.setdefault(platform, {}).update(doc)
    return targets


def load_results(root):
    return Results(runs=load_runs(root), benches=load_benches(root),
                   tests=load_tests(root), targets=load_targets(root))


# =============================================================================================
# 3. Data helpers
# =============================================================================================

def need_runs(res, experiment, **filters):
    """Runs of one experiment (optionally filtered by column == value); SkipFigure if none."""
    df = res.runs
    if df.empty or "experiment" not in df:
        raise SkipFigure(f"no {experiment} runs")
    df = df[df["experiment"] == experiment]
    for column, value in filters.items():
        df = df[df[column] == value]
    if df.empty:
        raise SkipFigure(f"no {experiment} runs" + (f" with {filters}" if filters else ""))
    return df


def datasets_in(df):
    """Dataset names present, in DATA_ORDER."""
    present = set(df["data"])
    return [d for d in DATA_ORDER if d in present] + sorted(present - set(DATA_ORDER))


def sort_methods(df):
    """Sort rows by METHOD_ORDER, then by label."""
    rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    out = df.assign(_rank=df["method"].map(rank).fillna(len(rank)))
    return out.sort_values(["_rank", "label"]).drop(columns="_rank").reset_index(drop=True)


def summarize(df, keys, value):
    """Median, min, max and counts of `value` over the runs (seeds) of each group."""
    grouped = df.groupby(keys, sort=False)[value]
    return grouped.agg(median="median", min="min", max="max",
                       n_valid="count", n="size").reset_index()


def median_by(df, keys, columns):
    """Median of several columns over the runs (seeds) of each group."""
    return df.groupby(keys, sort=False)[columns].median().reset_index()


def curve_frame(run):
    """The eval curve of one run as a DataFrame."""
    columns = ["step", "time_s", "acc", "loss", "avg_rounds"]
    if len(run["curve"]) == 0:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(run["curve"], columns=columns[:len(run["curve"][0])])


def first_seed(df):
    """Keep one run per configuration: the lowest seed."""
    return df.sort_values("seed").drop_duplicates(
        subset=[c for c in ["data", "method", "R", "C", "avg", "tau", "drift", "nodes", "ppn",
                            "threads", "frac", "hidden", "batch", "lr"] if c in df])


def target_for(res, platform, data):
    return res.targets.get(platform, {}).get(data)


# ---- alpha-beta cost model (PLAN 3.7)

def allreduce_time_s(q, nbytes, fit):
    """T(q, n) = a log2 q + 2 (q-1)/q n b; zero for a group of one."""
    if q <= 1:
        return 0.0
    return fit["a_s"] * math.log2(q) + 2.0 * (q - 1) / q * nbytes * fit["b_s_per_byte"]


def effective_tau(run):
    """Steps per column average: 1 for DDP (every step), else steps / avg_rounds."""
    if run["mode"] in ("ddp", "torchddp"):
        return 1.0
    if run["avg_rounds"] and run["avg_rounds"] > 0:
        return run["steps"] / run["avg_rounds"]
    return run["tau"] if run["tau"] > 0 else 1.0


def model_comm_s(run, intra_fit, inter_fit):
    """(row, column) communication seconds per step predicted by the model.
    The feature team (C ranks) uses the intra-node fit when it fits in one node (C <= ppn), the
    sample team (R ranks) the inter-node fit unless the whole run is on one node."""
    B, H, R, C, F = run["batch"], run["hidden"], int(run["R"]), int(run["C"]), run["features"]
    row_fit = intra_fit if C <= run["ppn"] else inter_fit
    col_fit = intra_fit if run["nodes"] <= 1 else inter_fit
    row = allreduce_time_s(C, 4 * B * H, row_fit)
    column_bytes = 4 * (F * H / C + H * H + 3 * H + 1)
    column = allreduce_time_s(R, column_bytes, col_fit) / effective_tau(run)
    return row, column


def compute_work(run):
    """B (nnz H / C + 2 H^2): the per-step work that c0 multiplies."""
    nnz = NNZ_PER_ROW.get(run["family"], run["features"])
    H = run["hidden"]
    return run["batch"] * (nnz * H / run["C"] + 2 * H * H)


def fit_c0(serial_runs, model_runs):
    """c0 (seconds per unit of work): from 1-thread serial runs if any, else a least-squares
    fit through the origin of the measured compute time of the modelled runs."""
    if not serial_runs.empty:
        per_run = [r["time_per_step_ms"] / 1000 / compute_work(r) for _, r in serial_runs.iterrows()]
        return float(np.median(per_run)), "serial runs"
    rows = model_runs.dropna(subset=["compute_ms"])
    if rows.empty:
        raise SkipFigure("no serial run and no compute times to fit c0")
    work = np.array([compute_work(r) for _, r in rows.iterrows()])
    seconds = rows["compute_ms"].to_numpy() / 1000
    return float(work @ seconds / (work @ work)), "fit to measured compute"


def pick_bench(res, platform, layouts):
    """The bench with the most processes on `platform` whose fit has all `layouts`."""
    candidates = [b for b in res.benches
                  if b["platform"] == platform and all(lay in b["fit"] for lay in layouts)]
    if not candidates:
        return None
    return max(candidates, key=lambda b: b["config"].get("P", 0))


# =============================================================================================
# 4. Drawing helpers
# =============================================================================================

def apply_style():
    plt.rcParams.update({
        "font.size": FONT,
        "axes.titlesize": FONT,
        "axes.labelsize": FONT,
        "xtick.labelsize": FONT_SMALL,
        "ytick.labelsize": FONT_SMALL,
        "legend.fontsize": FONT_SMALL,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "lines.markeredgecolor": SURFACE,   # 'surface ring' around markers
        "lines.markeredgewidth": 0.6,
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def new_figure(nrows=1, ncols=1, width=COL_W, height=None, **kwargs):
    height = height if height is not None else ROW_H * nrows
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False, **kwargs)
    return fig, axes


def panel_title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left")


def ramp_colors(ramp, n):
    """n colours spread evenly over a light -> dark ramp (first and last step included)."""
    if n == 1:
        return [ramp[len(ramp) // 2]]
    return [ramp[round(i * (len(ramp) - 1) / (n - 1))] for i in range(n)]


def plain_number(value, _pos=None):
    """Tick formatter: 0.5, 2, 30, 1,200 (no 10^x)."""
    if value >= 1000:
        return f"{value:,.0f}"
    return f"{value:g}"


def plain_log_axis(axis):
    axis.set_major_formatter(FuncFormatter(plain_number))
    axis.set_minor_formatter(FuncFormatter(lambda v, p: ""))


def format_seconds(value):
    return f"{value:.0f} s" if value >= 10 else f"{value:.1f} s"


def format_ms(value):
    return f"{value:.0f} ms" if value >= 10 else f"{value:.2f} ms"


def horizontal_bars(ax, labels, values, colors, mins=None, maxs=None, fmt=format_seconds):
    """One bar per label (top to bottom). Optional min/max whiskers. A NaN value is written as
    'not reached'. The value is printed at the bar tip."""
    values = np.asarray(values, dtype=float)
    y = np.arange(len(labels))
    ax.barh(y, np.nan_to_num(values), height=0.62, color=colors, edgecolor=SURFACE, linewidth=0.6)

    tips = values.copy()
    if mins is not None and maxs is not None:
        mins, maxs = np.asarray(mins, float), np.asarray(maxs, float)
        ok = ~np.isnan(values)
        ax.errorbar(values[ok], y[ok], xerr=[values[ok] - mins[ok], maxs[ok] - values[ok]],
                    fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, capthick=0.6)
        tips = np.where(ok, maxs, values)

    for yi, value, tip in zip(y, values, tips):
        text = " not reached" if np.isnan(value) else f" {fmt(value)}"
        ax.text(0 if np.isnan(value) else tip, yi, text, va="center", ha="left",
                fontsize=FONT_SMALL, color=INK_2 if np.isnan(value) else INK)

    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)          # first label on top
    finite = tips[~np.isnan(tips)]
    ax.set_xlim(0, (finite.max() if finite.size else 1.0) * 1.3)
    ax.grid(axis="y", visible=False)


def stacked_step_bars(ax, labels, table):
    """Per-step time split into compute / row comm / column comm, one bar per label.
    Rows without a split (torchddp) get one hatched 'total' bar."""
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for key, name in COMPONENTS:
        part = np.nan_to_num(table[key].to_numpy(dtype=float))
        ax.barh(y, part, left=left, height=0.62, color=COMPONENT_COLORS[key],
                edgecolor=SURFACE, linewidth=0.6, label=name)
        left += part

    total = table["total_ms"].to_numpy(dtype=float)
    unsplit = table["compute_ms"].isna().to_numpy() & ~np.isnan(total)
    if unsplit.any():
        ax.barh(y[unsplit], total[unsplit], height=0.62, color=UNSPLIT_COLOR,
                edgecolor=SURFACE, linewidth=0.6, hatch="////", label=UNSPLIT_LABEL)

    ends = np.where(unsplit, np.nan_to_num(total), left)   # the length of each drawn bar
    for yi, end in zip(y, ends):
        if end > 0:
            ax.text(end, yi, f" {format_ms(end)}", va="center", ha="left", fontsize=FONT_SMALL)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(0, max(ends.max(), 1e-9) * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("time per step (ms)")


def component_legend(fig, has_unsplit, ncol=4):
    """Shared legend for stacked step bars, placed under the figure."""
    handles = [plt.Rectangle((0, 0), 1, 1, color=COMPONENT_COLORS[k]) for k, _ in COMPONENTS]
    names = [name for _, name in COMPONENTS]
    if has_unsplit:
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=UNSPLIT_COLOR, edgecolor=SURFACE,
                                     hatch="////"))
        names.append(UNSPLIT_LABEL)
    fig.legend(handles, names, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.02))


def method_line(ax, x, y, method, label=None, linestyle="-"):
    ax.plot(x, y, linestyle=linestyle, marker=METHOD_MARKERS.get(method, "o"),
            color=METHOD_COLORS.get(method, INK), label=label)


def reference_line(ax, x, y, label=None):
    """Hairline for an ideal / reference value (ideal scaling, speed-up 1, target)."""
    ax.plot(x, y, color=NEUTRAL, linewidth=0.7, linestyle=(0, (3, 2)), marker="", label=label)


def save_figure(fig, out_dir, name):
    path = Path(out_dir) / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# =============================================================================================
# 5. Figures (one function each; numbered as in PLAN-FINAL.md section 8)
# =============================================================================================

def fig_l1_lr_curves(res):
    """L1: eval accuracy vs training time of the serial url run, one line per learning rate
    (light -> dark blue = small -> large lr). The provisional target is a dashed hairline."""
    runs = need_runs(res, "L1").sort_values("lr")
    fig, axes = new_figure(width=COL_W, height=2.2)
    ax = axes[0, 0]
    for color, (_, run) in zip(ramp_colors(BLUE_RAMP, len(runs)), runs.iterrows()):
        curve = curve_frame(run)
        ax.plot(curve["time_s"], curve["acc"], color=color, label=f"lr = {run['lr']:g}")
    target = target_for(res, "laptop", runs["data"].iloc[0])
    if target:
        reference_line(ax, [0, runs["train_time_s"].max()], [target, target], label="target")
    ax.set_xlabel("training time (s)")
    ax.set_ylabel("eval accuracy")
    ax.set_title(f"Serial, {data_label(runs['data'].iloc[0])}: learning rate", loc="left")
    ax.legend(loc="lower right")
    return fig


def fig1_time_to_target(res):
    """Fig 1 (A2): time to reach the target accuracy per method. Bar = median over seeds,
    whiskers = min and max. One panel per dataset."""
    runs = need_runs(res, "A2")
    datasets = datasets_in(runs)
    fig, axes = new_figure(1, len(datasets), width=COL_W * len(datasets), height=2.3)
    for ax, letter, data in zip(axes[0], "abcdef", datasets):
        table = sort_methods(summarize(runs[runs["data"] == data], ["method", "label"],
                                       "time_to_target_s"))
        horizontal_bars(ax, table["label"], table["median"],
                        [METHOD_COLORS.get(m, INK) for m in table["method"]],
                        mins=table["min"], maxs=table["max"])
        ax.set_xlabel("time to target (s)")
        if len(datasets) > 1:
            panel_title(ax, letter, data_label(data))
        else:
            ax.set_title(f"Time to target, {data_label(data)}, AWS", loc="left")
    fig.tight_layout()
    return fig


def fig2_node_scaling(res):
    """Fig 2 (A3): strong scaling over nodes. Top: time to target vs nodes. Bottom: speed-up
    relative to the same method on the fewest nodes (dashed grey = ideal). One column per
    dataset; solid lines = most processes per node, dashed = fewer."""
    runs = need_runs(res, "A3")
    datasets = datasets_in(runs)
    fig, axes = new_figure(2, len(datasets), width=PAGE_W if len(datasets) > 1 else COL_W,
                           height=4.0)
    ppn_values = sorted(runs["ppn"].dropna().unique(), reverse=True)
    styles = dict(zip(ppn_values, ["-", "--", ":", "-."]))
    methods_seen = []

    for col, data in enumerate(datasets):
        table = summarize(runs[runs["data"] == data], ["method", "ppn", "nodes"],
                          "time_to_target_s").sort_values("nodes")
        ax_time, ax_speed = axes[0, col], axes[1, col]
        for (method, ppn), group in table.groupby(["method", "ppn"], sort=False):
            group = group.dropna(subset=["median"])
            if group.empty:
                continue
            method_line(ax_time, group["nodes"], group["median"], method, linestyle=styles[ppn])
            base = group.iloc[0]
            method_line(ax_speed, group["nodes"], base["median"] / group["median"], method,
                        linestyle=styles[ppn])
            methods_seen.append(method)
        nodes = np.array(sorted(table["nodes"].unique()))
        reference_line(ax_speed, nodes, nodes / nodes[0])
        for ax in (ax_time, ax_speed):
            ax.set_xscale("log", base=2)
            ax.set_xticks(nodes, [f"{n:g}" for n in nodes])
            ax.minorticks_off()
        ax_time.set_yscale("log")
        plain_log_axis(ax_time.yaxis)
        panel_title(ax_time, "abcd"[col], f"{data_label(data)}: time to target")
        panel_title(ax_speed, "abcd"[col + len(datasets)], f"{data_label(data)}: speed-up")
        ax_time.set_ylabel("time to target (s)")
        ax_speed.set_ylabel("speed-up vs fewest nodes")
        ax_speed.set_xlabel("nodes")

    handles = [Line2D([], [], color=METHOD_COLORS[m], marker=METHOD_MARKERS[m], label=METHOD_LABELS[m])
               for m in METHOD_ORDER if m in methods_seen]
    handles += [Line2D([], [], color=INK_2, linestyle=styles[p], label=f"ppn = {p:g}") for p in ppn_values]
    handles.append(Line2D([], [], color=NEUTRAL, linewidth=0.7, linestyle=(0, (3, 2)), label="ideal"))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6),
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def fig3_grid_shape(res):
    """Fig 3 (A4): every grid shape R x C with the same P. Left: time to target. Right: time per
    step split into compute, row (feature-team) and column (sample-team) communication.
    One row per dataset."""
    runs = need_runs(res, "A4")
    datasets = datasets_in(runs)
    fig, axes = new_figure(len(datasets), 2, width=PAGE_W, height=1.9 * len(datasets) + 0.3)
    has_unsplit = False
    for row, data in enumerate(datasets):
        subset = runs[runs["data"] == data]
        keys = ["method", "label", "R", "C"]
        times = summarize(subset, keys, "time_to_target_s").sort_values("C")
        steps = median_by(subset, keys, [k for k, _ in COMPONENTS] + ["total_ms"]).sort_values("C")
        ax_time, ax_step = axes[row, 0], axes[row, 1]
        horizontal_bars(ax_time, times["label"], times["median"], METHOD_COLORS["2d"],
                        mins=times["min"], maxs=times["max"])
        ax_time.set_xlabel("time to target (s)")
        stacked_step_bars(ax_step, steps["label"], steps)
        has_unsplit |= steps["compute_ms"].isna().any()
        P = int(subset["P"].max())
        panel_title(ax_time, "abcdef"[2 * row], f"{data_label(data)}, P = {P}: time to target")
        panel_title(ax_step, "abcdef"[2 * row + 1], f"{data_label(data)}, P = {P}: time per step")
    component_legend(fig, has_unsplit)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def fig4_time_breakdown(res):
    """Fig 4 (A2, or laptop L3 if A2 is missing): time per step of each method split into
    compute / row comm / column comm (median over seeds). torchddp only reports its total."""
    try:
        runs, where = need_runs(res, "A2"), "AWS"
    except SkipFigure:
        runs, where = need_runs(res, "L3"), "laptop"
    datasets = datasets_in(runs)
    fig, axes = new_figure(1, len(datasets), width=COL_W * len(datasets), height=2.5)
    has_unsplit = False
    for ax, letter, data in zip(axes[0], "abcdef", datasets):
        table = sort_methods(median_by(runs[runs["data"] == data], ["method", "label"],
                                       [k for k, _ in COMPONENTS] + ["total_ms"]))
        stacked_step_bars(ax, table["label"], table)
        has_unsplit |= table["compute_ms"].isna().any()
        ax.set_title(f"Time per step, {data_label(data)}, {where}", loc="left")
    component_legend(fig, has_unsplit, ncol=2)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig


def schedule_key(run):
    """(sort order, label) of an averaging schedule."""
    if run["avg"] == "fixed":
        return (0, run["tau"]), f"fixed τ={run['tau']:g}"
    if run["avg"] == "adacomm":
        return (1, 0), "AdaComm"
    if run["avg"] == "postlocal":
        return (2, 0), "post-local"
    return (3, run["drift"]), f"drift {run['drift']:g}"


def schedule_styles(runs):
    """Colour + marker per schedule: fixed tau = blue ramp (light = small tau), drift = orange
    ramp (light = small threshold), AdaComm = aqua, post-local = violet."""
    fixed = sorted(runs.loc[runs["avg"] == "fixed", "tau"].unique())
    drift = sorted(runs.loc[runs["avg"] == "drift", "drift"].unique())
    fixed_colors = dict(zip(fixed, ramp_colors(BLUE_RAMP, len(fixed))))
    drift_colors = dict(zip(drift, ramp_colors(ORANGE_RAMP, len(drift))))
    styles = {}
    for _, run in runs.iterrows():
        _, label = schedule_key(run)
        if run["avg"] == "fixed":
            styles[label] = (fixed_colors[run["tau"]], "o")
        elif run["avg"] == "drift":
            styles[label] = (drift_colors[run["drift"]], "s")
        elif run["avg"] == "adacomm":
            styles[label] = (SLOT[2], "^")
        else:
            styles[label] = (SLOT[6], "D")
    return styles


def averaging_times(run):
    """Training time (s) of every averaging step, interpolated from the eval curve."""
    curve = curve_frame(run)
    steps = np.concatenate([[0], curve["step"], [run["steps"]]])
    times = np.concatenate([[0], curve["time_s"], [run["train_time_s"]]])
    order = np.argsort(steps)
    return np.interp(np.asarray(run["avg_steps"], float), steps[order], times[order])


def cumulative_bytes(run, curve):
    """Bytes sent per rank up to each eval point: row + drift bytes grow per step,
    column bytes per averaging round."""
    steps = max(run["steps"], 1)
    rounds = run["avg_rounds"] if run["avg_rounds"] and run["avg_rounds"] > 0 else np.nan
    per_step = (np.nan_to_num(run["row_bytes"]) + np.nan_to_num(run["drift_bytes"])) / steps
    per_round = np.nan_to_num(run["col_bytes"]) / rounds if rounds == rounds else 0.0
    rounds_so_far = curve["avg_rounds"] if "avg_rounds" in curve else 0
    return per_step * curve["step"] + per_round * rounds_so_far


def fig5_schedules(res):
    """Fig 5 (A5): averaging schedules of the 2D method. (a) eval accuracy vs training time;
    the strip below marks every averaging step of each schedule. (b) eval accuracy vs bytes
    sent per rank (log scale): fewer bytes for the same accuracy is better."""
    runs = first_seed(need_runs(res, "A5"))
    runs = runs.assign(_key=[schedule_key(r)[0] for _, r in runs.iterrows()],
                       _label=[schedule_key(r)[1] for _, r in runs.iterrows()]).sort_values("_key")
    styles = schedule_styles(runs)
    data = runs["data"].iloc[0]

    fig = plt.figure(figsize=(PAGE_W, 3.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.2], hspace=0.08, wspace=0.28)
    ax_acc = fig.add_subplot(grid[0, 0])
    ax_rug = fig.add_subplot(grid[1, 0], sharex=ax_acc)
    ax_bytes = fig.add_subplot(grid[:, 1])

    for i, (_, run) in enumerate(runs.iterrows()):
        color, marker = styles[run["_label"]]
        curve = curve_frame(run)
        ax_acc.plot(curve["time_s"], curve["acc"], color=color, marker=marker, markersize=3,
                    label=run["_label"])
        ax_bytes.plot(cumulative_bytes(run, curve) / 1e6, curve["acc"], color=color,
                      marker=marker, markersize=3)
        ax_rug.eventplot(averaging_times(run), lineoffsets=i, linelengths=0.7,
                         linewidths=0.4, colors=color)

    target = target_for(res, "aws", data)
    if target:
        for ax in (ax_acc, ax_bytes):
            ax.axhline(target, color=NEUTRAL, linewidth=0.7, linestyle=(0, (3, 2)))
    panel_title(ax_acc, "a", f"Accuracy vs training time, {data_label(data)}")
    ax_acc.set_ylabel("eval accuracy")
    ax_acc.tick_params(labelbottom=False)
    ax_rug.set_yticks(range(len(runs)), runs["_label"])
    ax_rug.set_ylim(len(runs) - 0.5, -0.5)
    ax_rug.tick_params(axis="y", labelsize=5.5, length=0)
    ax_rug.grid(axis="y", visible=False)
    ax_rug.set_xlabel("training time (s); ticks = averaging steps")
    panel_title(ax_bytes, "b", "Accuracy vs bytes sent per rank")
    ax_bytes.set_xscale("log")
    plain_log_axis(ax_bytes.xaxis)
    ax_bytes.set_xlabel("MB sent per rank")
    ax_bytes.set_ylabel("eval accuracy")
    fig.legend(*ax_acc.get_legend_handles_labels(), loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.1))
    return fig


def fig6_column_scaling(res):
    """Fig 6 (A6): more features, more benefit. x = number of url features 2^k. (a) time to
    target of MPI DDP and of 2D with different C. (b) speed-up of each 2D shape over MPI DDP
    at the same k (above 1 = 2D is faster)."""
    runs = need_runs(res, "A6")
    runs = runs[runs["family"] == "url"]
    if runs.empty:
        raise SkipFigure("no url runs in A6")
    table = summarize(runs, ["method", "C", "features"], "time_to_target_s").sort_values("features")
    ddp = table[table["method"] == "ddp"].set_index("features")["median"]
    two_d = table[table["method"].str.startswith("2d")]
    c_values = sorted(two_d["C"].unique())
    c_colors = dict(zip(c_values, ramp_colors(BLUE_RAMP[1:], len(c_values))))

    fig, axes = new_figure(1, 2, width=PAGE_W, height=2.3)
    ax_time, ax_speed = axes[0]
    if not ddp.empty:
        method_line(ax_time, ddp.index, ddp.values, "ddp", label=METHOD_LABELS["ddp"])
    for c, group in two_d.groupby("C"):
        style = dict(color=c_colors[c], marker="o", label=f"2D, C = {c:g}")
        ax_time.plot(group["features"], group["median"], **style)
        speed = ddp.reindex(group["features"]).to_numpy() / group["median"].to_numpy()
        ax_speed.plot(group["features"], speed, **style)
    features = np.array(sorted(table["features"].unique()))
    reference_line(ax_speed, features, np.ones_like(features, dtype=float))
    for ax in (ax_time, ax_speed):
        ax.set_xscale("log", base=2)
        ax.set_xticks(features, [f"$2^{{{int(np.log2(f))}}}$" for f in features])
        ax.minorticks_off()
        ax.set_xlabel("features F")
    ax_time.set_yscale("log")
    plain_log_axis(ax_time.yaxis)
    ax_time.set_ylabel("time to target (s)")
    ax_speed.set_ylabel("speed-up of 2D over MPI DDP")
    panel_title(ax_time, "a", "Time to target vs features")
    panel_title(ax_speed, "b", "Speed-up of 2D over MPI DDP")
    ax_time.legend(loc="upper left")
    fig.tight_layout()
    return fig


def split_strong_weak(runs):
    """Strong scaling = frac 1.0 on every node count. Weak scaling = frac proportional to
    nodes (the frac/nodes ratio of the runs with frac < 1, plus any frac 1.0 run that fits it)."""
    strong = runs[np.isclose(runs["frac"], 1.0)]
    partial = runs[runs["frac"] < 1.0]
    if partial.empty:
        return strong, partial
    ratio = float(np.median(partial["frac"] / partial["nodes"]))
    weak = runs[np.isclose(runs["frac"] / runs["nodes"], ratio, rtol=0.05)]
    return strong, weak


def fig7_dataset_scaling(res):
    """Fig 7 (A7, HIGGS): (a) strong scaling, full dataset: time to target vs nodes with the
    ideal T(1)/n. (b) weak scaling, data per node fixed: time to target vs nodes with the
    ideal flat line."""
    runs = need_runs(res, "A7")
    strong, weak = split_strong_weak(runs)
    if strong["nodes"].nunique() < 2 and weak["nodes"].nunique() < 2:
        raise SkipFigure("A7 needs at least two node counts")
    fig, axes = new_figure(1, 2, width=PAGE_W, height=2.3)
    panels = [(axes[0, 0], strong, "a", "Strong scaling (full data)", "strong"),
              (axes[0, 1], weak, "b", "Weak scaling (data ∝ nodes)", "weak")]
    for ax, subset, letter, title, kind in panels:
        panel_title(ax, letter, f"{data_label(runs['data'].iloc[0])}: {title}")
        ax.set_xlabel("nodes")
        ax.set_ylabel("time to target (s)")
        if subset.empty:
            ax.text(0.5, 0.5, "no runs", transform=ax.transAxes, ha="center", color=INK_2)
            continue
        table = summarize(subset, ["method", "nodes"], "time_to_target_s").sort_values("nodes")
        for method, group in table.groupby("method", sort=False):
            group = group.dropna(subset=["median"])
            if group.empty:
                continue
            method_line(ax, group["nodes"], group["median"], method, label=METHOD_LABELS.get(method))
            first = group.iloc[0]
            ideal = first["median"] * (first["nodes"] / group["nodes"] if kind == "strong"
                                       else np.ones(len(group)))
            reference_line(ax, group["nodes"], ideal)
        nodes = sorted(table["nodes"].unique())
        ax.set_xscale("log", base=2)
        ax.set_xticks(nodes, [f"{n:g}" for n in nodes])
        ax.minorticks_off()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=NEUTRAL, linewidth=0.7, linestyle=(0, (3, 2))))
    labels.append("ideal")
    axes[0, 1].legend(handles, labels, loc="best")
    fig.tight_layout()
    return fig


def fig8_mpi_openmp(res):
    """Fig 8 (A8): same cores per node, split as MPI processes x OpenMP threads. Time per step,
    split into compute / row comm / column comm. One panel per instance type."""
    runs = need_runs(res, "A8")
    runs = runs.assign(layout=[f"{int(p)} proc × {int(t)} thr"
                               for p, t in zip(runs["P"], runs["threads"])])
    hosts = sorted(runs["host_type"].unique())
    fig, axes = new_figure(1, len(hosts), width=COL_W * len(hosts), height=2.2)
    for ax, letter, host in zip(axes[0], "abcd", hosts):
        subset = runs[runs["host_type"] == host]
        table = median_by(subset, ["layout", "threads", "P"],
                          [k for k, _ in COMPONENTS] + ["total_ms"]).sort_values("threads")
        stacked_step_bars(ax, table["layout"], table)
        title = f"{data_label(subset['data'].iloc[0])}, {host or 'unknown host'}"
        if len(hosts) > 1:
            panel_title(ax, letter, title)
        else:
            ax.set_title(title, loc="left")
    component_legend(fig, False, ncol=3 if len(hosts) > 1 else 2)
    fig.tight_layout(rect=(0, 0.12 if len(hosts) == 1 else 0.07, 1, 1))
    return fig


def cost_model_inputs(res):
    """(runs, intra fit, inter fit, platform, where) for figure 9: A4 + an AWS bench with intra
    and inter fits; if A4 is missing, the laptop L3 runs + the laptop bench (all intra-node)."""
    bench = pick_bench(res, "aws", ["intra", "inter"])
    a4 = res.runs[res.runs["experiment"] == "A4"] if not res.runs.empty else pd.DataFrame()
    if not a4.empty and bench is not None:
        return a4, bench["fit"]["intra"], bench["fit"]["inter"], "aws", "AWS A4"
    laptop_bench = pick_bench(res, "laptop", ["intra"])
    l3 = res.runs[res.runs["experiment"] == "L3"] if not res.runs.empty else pd.DataFrame()
    if not l3.empty and laptop_bench is not None:
        fit = laptop_bench["fit"]["intra"]
        return l3[l3["mode"] != "torchddp"], fit, fit, "laptop", "laptop L3"
    raise SkipFigure("needs A4 runs + an AWS bench (intra and inter fits), or L3 + laptop bench")


def fig9_cost_model(res):
    """Fig 9: alpha-beta cost model vs measured time per step for every grid shape.
    Model: T = c0 B (nnz H/C + 2H^2) + T_row(C, 4BH) + T_col(R, 4(FH/C + H^2 + 3H + 1)) / tau,
    with T(q, n) = a log2 q + 2(q-1)/q n b; row uses the intra-node fit, column the inter-node fit
    (see model_comm_s), c0 from the serial runs. Bars = measured, diamonds = model.
    (a) total time per step, (b) communication only."""
    runs, intra_fit, inter_fit, platform, where = cost_model_inputs(res)
    datasets = datasets_in(runs)
    fig, axes = new_figure(len(datasets), 2, width=PAGE_W, height=1.9 * len(datasets) + 0.3)
    for row, data in enumerate(datasets):
        subset = median_by(runs[runs["data"] == data],
                           ["method", "label", "mode", "family", "R", "C", "nodes", "ppn"],
                           ["batch", "hidden", "features", "tau", "steps", "avg_rounds",
                            "compute_ms", "row_ms", "col_ms", "total_ms", "time_per_step_ms"])
        subset = subset.sort_values(["C", "R"]).reset_index(drop=True)
        serial = res.runs[(res.runs["platform"] == platform) & (res.runs["mode"] == "serial")
                          & (res.runs["threads"] == 1) & (res.runs["data"] == data)
                          & (res.runs["hidden"] == subset["hidden"].iloc[0])
                          & (res.runs["batch"] == subset["batch"].iloc[0])]
        c0, c0_source = fit_c0(serial, subset)
        comm = [model_comm_s(r, intra_fit, inter_fit) for _, r in subset.iterrows()]
        model_comm_ms = np.array([1000 * (a + b) for a, b in comm])
        model_total_ms = np.array([1000 * c0 * compute_work(r) for _, r in subset.iterrows()]) \
            + model_comm_ms
        measured_comm_ms = subset[["row_ms", "col_ms"]].sum(axis=1, min_count=1).to_numpy()

        panels = [(axes[row, 0], subset["total_ms"].to_numpy(), model_total_ms, "time per step"),
                  (axes[row, 1], measured_comm_ms, model_comm_ms, "communication per step")]
        for col, (ax, measured, model, what) in enumerate(panels):
            y = np.arange(len(subset))
            ax.barh(y, np.nan_to_num(measured), height=0.62, color=SLOT[0], edgecolor=SURFACE,
                    linewidth=0.6, label="measured")
            ax.plot(model, y, linestyle="none", marker="D", markersize=4.5, color=SLOT[1],
                    label="model")
            ax.set_yticks(y, subset["label"])
            ax.set_ylim(len(y) - 0.5, -0.5)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel(f"{what} (ms)")
            panel_title(ax, "abcdef"[2 * row + col], f"{data_label(data)}, {where}: {what}")
        print(f"    fig9 {data}: c0 = {c0:.3e} s/unit ({c0_source}); "
              f"intra a={intra_fit['a_s'] * 1e6:.1f} us b={intra_fit['b_s_per_byte'] * 1e9:.3f} ns/B; "
              f"inter a={inter_fit['a_s'] * 1e6:.1f} us b={inter_fit['b_s_per_byte'] * 1e9:.3f} ns/B")
    axes[0, 1].legend(loc="lower right")
    fig.tight_layout()
    return fig


def fig10_laptop_methods(res):
    """Fig 10a (L3, laptop half of figure 10): each method on the 4-core laptop.
    (a) time to target, (b) time per step. Bars not reaching the target are marked."""
    runs = need_runs(res, "L3")
    table = sort_methods(summarize(runs, ["method", "label"], "time_to_target_s"))
    steps = sort_methods(summarize(runs, ["method", "label"], "time_per_step_ms"))
    colors = [METHOD_COLORS.get(m, INK) for m in table["method"]]
    fig, axes = new_figure(1, 2, width=PAGE_W, height=2.2)
    horizontal_bars(axes[0, 0], table["label"], table["median"], colors)
    horizontal_bars(axes[0, 1], steps["label"], steps["median"], colors, fmt=format_ms)
    axes[0, 0].set_xlabel("time to target (s)")
    axes[0, 1].set_xlabel("time per step (ms)")
    axes[0, 1].tick_params(labelleft=False)
    data = data_label(runs["data"].iloc[0])
    panel_title(axes[0, 0], "a", f"Laptop (P = {int(runs['P'].max())}), {data}: time to target")
    panel_title(axes[0, 1], "b", "Time per step")
    fig.tight_layout()
    return fig


def fig10_laptop_vs_cloud(res):
    """Fig 10 (L3 vs A3): the same methods with the same number of processes P on the laptop
    (grey) and on AWS (blue). (a) time to target, (b) time per step. If A3 has several node
    layouts for that P, the one with the most nodes is used."""
    laptop = need_runs(res, "L3")
    P = int(laptop["P"].max())
    cloud = need_runs(res, "A3", P=P)
    cloud = cloud[cloud["data"].isin(laptop["data"])]
    cloud = cloud[cloud["nodes"] == cloud["nodes"].max()]
    common = [m for m in METHOD_ORDER if m in set(laptop["method"]) & set(cloud["method"])]
    if not common:
        raise SkipFigure(f"no method in both L3 and A3 at P = {P}")

    fig, axes = new_figure(1, 2, width=PAGE_W, height=2.2)
    y = np.arange(len(common))
    for ax, value, fmt, letter, title in [
            (axes[0, 0], "time_to_target_s", format_seconds, "a", "time to target (s)"),
            (axes[0, 1], "time_per_step_ms", format_ms, "b", "time per step (ms)")]:
        for offset, (platform, runs) in zip([-0.19, 0.19], [("laptop", laptop), ("aws", cloud)]):
            medians = runs.groupby("method")[value].median().reindex(common).to_numpy()
            ax.barh(y + offset, np.nan_to_num(medians), height=0.36,
                    color=PLATFORM_COLORS[platform], edgecolor=SURFACE, linewidth=0.6,
                    label=PLATFORM_LABELS[platform])
            for yi, v in zip(y + offset, medians):
                text = " not reached" if np.isnan(v) else f" {fmt(v)}"
                ax.text(0 if np.isnan(v) else v, yi, text, va="center", fontsize=5.5,
                        color=INK_2 if np.isnan(v) else INK)
        ax.set_yticks(y, [METHOD_LABELS[m] for m in common])
        ax.set_ylim(len(common) - 0.5, -0.5)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.25)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(title)
        panel_title(ax, letter, f"P = {P}: {title.split(' (')[0]}")
    axes[0, 1].tick_params(labelleft=False)
    axes[0, 1].legend(loc="lower right")
    fig.tight_layout()
    return fig


# =============================================================================================
# 6. Tables (each returns a DataFrame; main() writes CSV + Markdown)
# =============================================================================================

def table_main(res):
    """T-main: method x dataset x platform (median over seeds): time to target, how many seeds
    reached it, final test accuracy, communication share, MB sent per rank, cost.
    Rows: MAIN_TABLE_EXPERIMENTS, plus MAIN_TABLE_SCALING (A3) at its largest P per dataset."""
    df = res.runs
    if df.empty:
        raise SkipFigure("no runs")
    scaling = df[df["experiment"] == MAIN_TABLE_SCALING]
    scaling = scaling[scaling["P"] == scaling.groupby("data")["P"].transform("max")]
    df = pd.concat([df[df["experiment"].isin(MAIN_TABLE_EXPERIMENTS)], scaling])
    if df.empty:
        raise SkipFigure(f"no runs from {MAIN_TABLE_EXPERIMENTS}")
    df = df.assign(comm_pct=100 * df["comm_fraction"], mb_per_rank=df["total_bytes"] / 1e6,
                   reached=df["time_to_target_s"].notna())
    keys = ["platform", "experiment", "data", "method", "label", "P", "nodes"]
    grouped = df.groupby(keys, sort=False)
    table = grouped.agg(runs=("file", "size"), reached=("reached", "sum"),
                        time_to_target_s=("time_to_target_s", "median"),
                        final_test_acc=("final_test_acc", "median"),
                        time_per_step_ms=("time_per_step_ms", "median"),
                        comm_pct=("comm_pct", "median"), mb_per_rank=("mb_per_rank", "median"),
                        cost_usd=("cost_usd", "median")).reset_index()
    table = sort_methods(table).sort_values(["platform", "experiment", "data", "P"], kind="stable")
    return table.drop(columns="method").rename(columns={"label": "method"})


def table_tests(res):
    """T-tests: one row per correctness test from tests.json: pass/fail and its numbers."""
    if not res.tests:
        raise SkipFigure("no tests.json")
    rows = []
    for test, info in sorted(res.tests.items()):
        info = info if isinstance(info, dict) else {"value": info}
        numbers = "; ".join(f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}"
                            for k, v in info.items() if k != "pass")
        rows.append({"test": test, "pass": "yes" if info.get("pass") else "no", "numbers": numbers})
    return pd.DataFrame(rows)


def table_hw(res):
    """T-hw: hardware and software of each platform / instance type, from the runs' env fields."""
    df = res.runs
    if df.empty:
        raise SkipFigure("no runs")
    columns = ["platform", "host_type", "env_cpu_model", "env_torch", "env_mpi_library", "env_python"]
    for column in columns:
        if column not in df:
            df[column] = ""
    df = df.assign(**{c: df[c].fillna("").astype(str) for c in columns})
    table = df.groupby(columns, sort=True).agg(runs=("file", "size"),
                                               max_nodes=("nodes", "max")).reset_index()
    return table.rename(columns={c: c.replace("env_", "") for c in columns})


# =============================================================================================
# 7. Registry and main
# =============================================================================================

FIGURES = [
    ("figL1_lr_curves", fig_l1_lr_curves),
    ("fig1_time_to_target", fig1_time_to_target),
    ("fig2_node_scaling", fig2_node_scaling),
    ("fig3_grid_shape", fig3_grid_shape),
    ("fig4_time_breakdown", fig4_time_breakdown),
    ("fig5_schedules", fig5_schedules),
    ("fig6_column_scaling", fig6_column_scaling),
    ("fig7_dataset_scaling", fig7_dataset_scaling),
    ("fig8_mpi_openmp", fig8_mpi_openmp),
    ("fig9_cost_model", fig9_cost_model),
    ("fig10a_laptop_methods", fig10_laptop_methods),
    ("fig10_laptop_vs_cloud", fig10_laptop_vs_cloud),
]

TABLES = [
    ("T_main", table_main),
    ("T_tests", table_tests),
    ("T_hw", table_hw),
]


def format_cell(value):
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.4g}"
    return " ".join(str(value).replace("|", "/").split())   # one line, single spaces


def to_markdown(df):
    """A plain Markdown table (no extra dependency)."""
    header = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(format_cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule] + rows) + "\n"


def write_table(df, out_dir, name):
    csv_path = Path(out_dir) / f"{name}.csv"
    df.to_csv(csv_path, index=False, float_format="%.6g")
    (Path(out_dir) / f"{name}.md").write_text(to_markdown(df))
    return csv_path


def print_loaded(res, root):
    runs = res.runs
    if runs.empty:
        print(f"loaded 0 runs from {root}")
    else:
        counts = runs["experiment"].value_counts().sort_index()
        print(f"loaded {len(runs)} runs from {root}: "
              + ", ".join(f"{exp} {n}" for exp, n in counts.items()))
    print(f"bench files: {len(res.benches)}   tests.json: {'yes' if res.tests else 'no'}   "
          f"targets: {res.targets or 'none'}")


def parse_args():
    ap = argparse.ArgumentParser(description="SaltSGD figures and tables")
    ap.add_argument("--results", default="results", help="folder searched recursively for JSONs")
    ap.add_argument("--figures", default="figures", help="output folder for PNGs")
    ap.add_argument("--tables", default="tables", help="output folder for CSV + Markdown tables")
    return ap.parse_args()


def main():
    args = parse_args()
    apply_style()
    res = load_results(args.results)
    print_loaded(res, args.results)
    Path(args.figures).mkdir(parents=True, exist_ok=True)
    Path(args.tables).mkdir(parents=True, exist_ok=True)

    for name, make in FIGURES:
        try:
            path = save_figure(make(res), args.figures, name)
            print(f"  wrote {path}")
        except SkipFigure as why:
            plt.close("all")
            print(f"  skip  {name}: {why}")

    for name, make in TABLES:
        try:
            path = write_table(make(res), args.tables, name)
            print(f"  wrote {path} (+ .md)")
        except SkipFigure as why:
            print(f"  skip  {name}: {why}")


if __name__ == "__main__":
    main()
