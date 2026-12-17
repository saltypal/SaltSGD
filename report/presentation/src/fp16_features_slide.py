"""One stand-alone slide: fp16 vs fp32 weight averaging (A11, A11r) and feature count (A6, A6r).
All runs: 4 machines x 2 processes, fixed tau = 8; 2D grid 4 x 2, data parallel grid 8 x 1.
    python fp16_features_slide.py   ->  ../SaltSGD_fp16_features.pptx  (and fig/r_fp16_features.png)"""
import json

import numpy as np

from deck_kit import BODY_Y, MARGIN, blank, new_deck, notes, picture, title
from style import DECK_DIR, GREY, GREY_MID, INK, ORANGE, RESULTS, SLATE, c, clean_axes, plt, save

OUT = DECK_DIR / "SaltSGD_fp16_features.pptx"


def res(rel):
    return json.load(open(RESULTS / rel))


def fp16_panels(a, b):
    # (a) accuracy per training step: same steps, same accuracy
    for name, f, col, ls in (("fp32 averaging", "A11r/fp32_2d.json", SLATE, "-"),
                             ("fp16 averaging", "A11r/fp16_2d.json", ORANGE, "--")):
        cv = np.array(res(f)["curve"])
        a.plot(cv[:, 0], cv[:, 2] * 100, color=c(col), ls=ls, lw=2.4, marker="o", ms=4, label=name)
    a.set_xlim(0, 2500); a.set_ylim(95.0, 97.6)
    a.set_xlabel("training step"); a.set_ylabel("held-out accuracy (%)")
    a.legend(loc="lower right", fontsize=10.5)
    a.set_title("(a) same accuracy per step", loc="left", fontsize=12.5)
    clean_axes(a, "y")
    # (b) fp16 relative to fp32: bytes per averaging round, and ms per step on the same capped network
    r32, r16 = res("A11/fp32_2d.json")["result"], res("A11/fp16_2d.json")["result"]
    mb = [r32["col_bytes"] / r32["avg_rounds"] / 1e6, r16["col_bytes"] / r16["avg_rounds"] / 1e6]
    ms = [r32["time_per_step_ms"], r16["time_per_step_ms"]]
    groups = [("MB per\naveraging round", mb, "MB"), ("ms per step\n(same capped\nnetwork)", ms, "ms")]
    for g, (lab, v, unit) in enumerate(groups):
        for k, (col, name) in enumerate(((SLATE, "fp32"), (ORANGE, "fp16"))):
            y = g * 1.3 + (-0.25 if k == 0 else 0.25)
            pct = 100 * v[k] / v[0]
            b.barh(y, pct, 0.42, color=c(col), zorder=2)
            b.text(pct + 2, y, f"{name}: {v[k]:.1f} {unit}" if unit == "MB" else f"{name}: {v[k]:.0f} {unit}",
                   va="center", fontsize=10.5, fontweight="bold" if k else "normal")
    b.set_yticks([0, 1.3], [g[0] for g in groups], fontsize=10.5)
    b.invert_yaxis()
    b.set_xlim(0, 175); b.set_xlabel("% of fp32")
    b.set_title("(b) half the bytes, 24 % faster", loc="left", fontsize=12.5)
    clean_axes(b, "x")


def feature_panels(d, e):
    feats = np.array([2 ** 14, 2 ** 16, 2 ** 18, 2 ** 20])
    lab = ["16 k", "65 k", "262 k", "1 M"]
    # (c) measured ms per step
    ddp = {0: res("A6/k14_ddp.json"), 1: res("A6/k16_ddp.json")}
    d2 = {0: res("A6/k14_2d_C2.json"), 1: res("A6/k16_2d_C2.json")}
    d.plot([0, 1], [ddp[i]["result"]["time_per_step_ms"] for i in (0, 1)], color=c(GREY), marker="s", ms=8, lw=2.4,
           label="data parallel 8 × 1")
    d.plot([0, 1], [d2[i]["result"]["time_per_step_ms"] for i in (0, 1)], color=c(ORANGE), marker="o", ms=8, lw=2.4,
           label="2D grid 4 × 2")
    thr = [(2, res("A6r/k18_2d.json")["result"]["time_per_step_ms"]), (3, res("A6/k20_2d_C2.json")["result"]["time_per_step_ms"])]
    d.plot([p for p, _ in thr], [v for _, v in thr], ls="none", marker="o", ms=8, mfc="white", mec=c(ORANGE), mew=2,
           label="2D, capped network")
    d.plot([2], [3.5e3], marker="^", ms=9, color=c(GREY))
    d.text(2, 2.2e3, "data parallel:\nno step in 9 min", ha="center", va="top", fontsize=9.5, color=c(GREY))
    for i in (0, 1):
        v1, v2 = ddp[i]["result"]["time_per_step_ms"], d2[i]["result"]["time_per_step_ms"]
        d.text(i, v2 * 1.9, f"{v1 / v2:.1f}× faster", ha="center", fontsize=11, fontweight="bold", color=c(ORANGE))
    d.set_yscale("log"); d.set_ylim(3, 1e5)
    d.set_xticks(range(4), lab); d.set_xlabel("input features (2¹⁴ to 2²⁰)")
    d.set_ylabel("ms per training step (log)")
    d.legend(loc="upper left", fontsize=9)
    d.set_title("(c) measured time per step", loc="left", fontsize=12.5)
    clean_axes(d, "y")
    # (e) MB sent per step: data parallel gradient vs 2D (feature team + sample team / tau)
    params = feats * 256 + 256 * 256 + 256 + 256 + 1
    ddp_mb = params * 4 / 1e6
    d2_mb = (feats * 256 * 4 / 2 / 8 + 128 * 256 * 4) / 1e6        # W1 half every 8 steps + 128 KB every step
    x = np.arange(4)
    e.bar(x - 0.2, ddp_mb, 0.38, color=c(GREY_MID), label="data parallel", zorder=2)
    e.bar(x + 0.2, d2_mb, 0.38, color=c(ORANGE), label="2D grid 4 × 2", zorder=2)
    for i in range(4):
        e.text(i - 0.2, ddp_mb[i] * 1.15, f"{ddp_mb[i]:.0f}", ha="center", fontsize=9.5)
        e.text(i + 0.2, d2_mb[i] * 1.15, f"{d2_mb[i]:.1f}", ha="center", fontsize=9.5, color=c(ORANGE), fontweight="bold")
    e.set_yscale("log"); e.set_ylim(0.1, 3e4)
    e.set_xticks(x, lab); e.set_xlabel("input features")
    e.set_ylabel("MB per step, per process (log)")
    e.legend(loc="upper left", fontsize=9.5)
    e.set_title("(d) MB sent per step", loc="left", fontsize=12.5)
    clean_axes(e, "y")


def figure():
    fig, axs = plt.subplots(1, 4, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1, 1.1, 1, 1]})
    fig.subplots_adjust(left=0.06, right=0.99, top=0.8, bottom=0.13, wspace=0.62)
    fp16_panels(axs[0], axs[1])
    feature_panels(axs[2], axs[3])
    fig.text(0.01, 0.97, "fp16 vs fp32 weight averaging", fontsize=14, fontweight="bold", color=c(INK), va="top")
    fig.text(0.53, 0.97, "Number of input features", fontsize=14, fontweight="bold", color=c(INK), va="top")
    fig.text(0.01, 0.905, "4 machines × 2 processes, grid 4 × 2, fixed τ = 8", fontsize=11, color=c(GREY), va="top")
    fig.text(0.53, 0.905, "4 machines × 2 processes (8 processes), fixed τ = 8", fontsize=11, color=c(GREY), va="top")
    fig.add_artist(plt.Line2D([0.515, 0.515], [0.08, 0.98], color=c(GREY_MID), lw=1.0))
    return save(fig, "r_fp16_features")


def slide(prs):
    s = blank(prs, number=False)
    title(s, "Results: fp16 Averaging and Number of Features")
    picture(s, "r_fp16_features", MARGIN, BODY_Y - 0.05, w=12.1)
    from deck_kit import add_text
    from slides import b
    add_text(s, MARGIN, 6.15, 12.1, 1.0, [
        b("fp16 halves each averaging round (33.8 → 16.9 MB) with the same accuracy per step; both runs hit the network cap, "
          "so only that same-network pair is compared (205 → 156 ms per step)", size=12, space_after=3),
        b("Data parallel sends the whole gradient every step, so it grows with the features; the 2D grid was 8.5× to 17.7× "
          "faster per step, and at 262 k features data parallel could not finish one step", size=12),
    ])
    notes(s, """
SAY: Two more experiments, both on 4 machines with 2 processes each and tau fixed at 8.
SAY: Left, fp16 averaging. Normally the sample team averages its weights in 32-bit floats. With fp16 each process converts its W1 block to 16-bit floats before the Allreduce, the Allreduce adds them with a small custom MPI operation, and the result is converted back to 32-bit. Training itself stays in 32-bit; only the message is smaller.
SAY: Panel a: accuracy at the same training step is the same for both. At step 200 it is 95.6 percent for both, at step 400 96.3 percent. So the rounding does not hurt.
SAY: Panel b: one averaging round sends half the bytes, 33.8 MB instead of 16.9. Both of these runs happened after the AWS network cap started, so the fair comparison is the pair on the same capped network: 205 ms per step with fp32, 156 with fp16, 24 percent faster. We could not get a clean time-to-target for fp16, because the re-run was throttled again within two minutes.
SAY: Right, the number of features, 2 to the 14 up to 2 to the 20. Panel c is measured: data parallel needs 85 ms per step at 16 thousand features and 407 at 65 thousand; our 2D grid needs 10 and 23, so 8.5 and 17.7 times faster. At 262 thousand features data parallel could not finish one step in 9 minutes. The hollow points for 2D at 262 thousand and 1 million were measured on the capped network, so they are slow for that reason.
SAY: Panel d explains why: data parallel sends the whole gradient every step, which grows with the first layer: 17, 67, 268, then over 1000 MB. The 2D grid sends 128 KB every step inside the node, plus half of W1 every 8 steps, so about 16 times less per step.
IF ASKED why fp16 is not faster in general: on a rested network the averaging is a small part of the step with adaptive averaging, so halving it matters little; it helps most when averaging is frequent or the network is slow.
""")


if __name__ == "__main__":
    figure()
    prs = new_deck()
    slide(prs)
    prs.save(OUT)
    print(OUT)
