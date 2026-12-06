"""plot_network.py: network throughput per node from CloudWatch (5-minute sums) -> figures/network_throttling.png

    .venv/bin/python plot_network.py results/aws/network/cloudwatch.json

Shows each node's outgoing traffic in Gbit/s and packets/s. The m7i-flex.large burst allowance runs out
and traffic flattens at the baseline rate (dashed line = the measured plateau).
"""
import json
import sys
from datetime import datetime, timedelta, timezone

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

IST = timedelta(hours=5, minutes=30)
PERIOD_S = 300                       # basic monitoring: one sum per 5 minutes
THROTTLED = ((2026, 12, 6, 18, 35), (2026, 12, 6, 19, 0))   # IST, read off this figure; see JOURNAL.md 18:52


def series(results, metric):
    out = {}
    for r in results:
        node, name = r["Label"].split(":")
        if name == metric:
            pts = sorted(zip(r["Timestamps"], r["Values"]))
            out[node] = ([datetime.fromisoformat(t).astimezone(timezone(IST)).replace(tzinfo=None) for t, _ in pts], [v for _, v in pts])
    return dict(sorted(out.items(), key=lambda kv: int(kv[0][4:])))


def main(path, out="figures/network_throttling.png"):
    results = json.load(open(path))["MetricDataResults"]
    gbit = {n: (t, [v * 8 / PERIOD_S / 1e9 for v in vs]) for n, (t, vs) in series(results, "NetworkOut").items()}
    pps = {n: (t, [v / PERIOD_S / 1e3 for v in vs]) for n, (t, vs) in series(results, "NetworkPacketsOut").items()}

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    for n, (t, v) in gbit.items():
        a1.plot(t, v, marker="o", ms=3, lw=1.3, label=n)
    for n, (t, v) in pps.items():
        a2.plot(t, v, marker="o", ms=3, lw=1.3, label=n)
    # throttled window: every node flat at the same low rate (the instance's baseline bandwidth)
    t0, t1 = datetime(*THROTTLED[0]), datetime(*THROTTLED[1])
    flat = [v for t, vs in gbit.values() for ti, v in zip(t, vs) if t0 <= ti < t1]
    base = sorted(flat)[len(flat) // 2]
    for a in (a1, a2):
        a.axvspan(t0, t1, color="#d62728", alpha=0.08, lw=0)
    a1.axhline(base, ls="--", c="k", lw=1)
    a1.annotate(f"capped at about {base:.2f} Gbit/s: burst allowance used up", (t0, base), xytext=(-330, 45),
                textcoords="offset points", fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    a1.set_ylabel("outgoing Gbit/s\n(5-min average)")
    a2.set_ylabel("outgoing packets/s\n(thousands, 5-min average)")
    a2.set_xlabel("time (IST)")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    a1.set_title("Network per node, m7i-flex.large (CloudWatch)")
    a1.legend(ncol=4, fontsize=8, loc="upper left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
