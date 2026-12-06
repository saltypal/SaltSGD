"""bench_mpi.py: measure MPI Allreduce time and fit the alpha-beta cost model.

Cost model fitted (one fit per layout):
    T(q, n) ~ a * log2(q) + 2 * (q - 1) / q * n * b
    a = latency in seconds, b = seconds per byte, q = group size, n = message bytes.

Usage:
    mpirun -n P .venv/bin/python bench_mpi.py --out results/local/bench_laptop.json \
        [--max-bytes 67108864] [--reps 20] [--warmup 3] [--tag laptop]

What it does:
    - message sizes: powers of 2 from 8 B to --max-bytes (float32 numpy buffers),
      each timed with comm.Allreduce(MPI.IN_PLACE, buf, op=MPI.SUM);
    - group sizes q = 2 .. P: the first q world ranks form a sub-communicator
      (made with COMM_WORLD.Split), the other ranks wait at a Barrier;
    - if the ranks span several nodes, q = 2 is also measured for one pair on the
      same node ("intra") and one pair on different nodes ("inter");
    - each measurement is labelled with a layout: intra / inter / mixed;
    - per-call time = max over ranks of each rank's median per-call time
      (t_min_s = max over ranks of each rank's fastest call);
    - big messages get fewer repetitions so the whole run stays short.

Output: one JSON file written by rank 0 (config, env, measurements, fit) and a
short summary table printed by rank 0.
"""
import argparse
import datetime
import json
import math
import socket
import sys
from pathlib import Path

import mpi4py
import numpy as np
from mpi4py import MPI
from scipy.optimize import nnls

MIN_BYTES = 8                        # smallest message (2 float32 values)
DEFAULT_MAX_BYTES = 64 * 2**20       # 64 MB
DEFAULT_REPS = 20
DEFAULT_WARMUP = 3
MIN_REPS = 3                         # never fewer timed calls than this
BYTES_PER_SIZE_BUDGET = 512 * 2**20  # reps * bytes is capped at this (keeps big sizes ~<1 s)
DTYPE = np.float32
ROOT = 0                             # world rank that gathers results and writes the JSON


# ----------------------------------------------------------------------------- setup
def parse_args():
    parser = argparse.ArgumentParser(description="MPI Allreduce latency/bandwidth benchmark")
    parser.add_argument("--out", required=True, help="path of the JSON file to write")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--tag", default="")
    return parser.parse_args()


def message_sizes(max_bytes):
    """Powers of 2 from MIN_BYTES up to max_bytes (inclusive)."""
    sizes = []
    nbytes = MIN_BYTES
    while nbytes <= max_bytes:
        sizes.append(nbytes)
        nbytes *= 2
    return sizes


def reps_for_size(nbytes, max_reps):
    """Fewer repetitions for big messages: reps * nbytes stays under the budget."""
    budget_reps = BYTES_PER_SIZE_BUDGET // nbytes
    return int(max(MIN_REPS, min(max_reps, budget_reps)))


def environment_info():
    return {
        "mpi_library_version": MPI.Get_library_version().strip(),
        "mpi4py_version": mpi4py.__version__,
        "python": sys.version.split()[0],
        "hostname": socket.gethostname(),
        "utc_start": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }


# ----------------------------------------------------------------------------- groups
def gather_node_names(world):
    """Node name of every world rank, known on every rank."""
    return world.allgather(MPI.Get_processor_name())


def layout_of(members, node_of_rank):
    """intra = all members on one node, inter = every member on its own node, else mixed."""
    nodes = {node_of_rank[rank] for rank in members}
    if len(nodes) == 1:
        return "intra"
    if len(nodes) == len(members):
        return "inter"
    return "mixed"


def find_intra_pair(node_of_rank):
    """First two ranks that share a node, or None."""
    for first in range(len(node_of_rank)):
        for second in range(first + 1, len(node_of_rank)):
            if node_of_rank[first] == node_of_rank[second]:
                return [first, second]
    return None


def find_inter_pair(node_of_rank):
    """Rank 0 plus the first rank on a different node, or None."""
    for other in range(1, len(node_of_rank)):
        if node_of_rank[other] != node_of_rank[0]:
            return [0, other]
    return None


def group_plans(node_of_rank):
    """List of member lists to benchmark: the first q ranks for q = 2..P, plus
    an intra and an inter pair when the ranks span more than one node."""
    world_size = len(node_of_rank)
    plans = [list(range(q)) for q in range(2, world_size + 1)]
    if len(set(node_of_rank)) > 1:
        for pair in (find_intra_pair(node_of_rank), find_inter_pair(node_of_rank)):
            if pair is not None and pair not in plans:
                plans.append(pair)
    return plans


def make_subcomm(world, members):
    """Sub-communicator of the given world ranks (COMM_NULL on the other ranks).
    Collective over world: every rank must call it."""
    rank = world.Get_rank()
    if rank in members:
        return world.Split(color=0, key=members.index(rank))
    return world.Split(color=MPI.UNDEFINED, key=rank)


# ----------------------------------------------------------------------------- timing
def time_allreduce(comm, nbytes, reps, warmup):
    """Time `reps` in-place Allreduce calls of `nbytes` bytes on `comm`.
    Returns (t_median_s, t_min_s): max over ranks of each rank's median / min."""
    buf = np.zeros(nbytes // np.dtype(DTYPE).itemsize, dtype=DTYPE)  # zeros: sums never overflow
    for _ in range(warmup):
        comm.Allreduce(MPI.IN_PLACE, buf, op=MPI.SUM)

    times = []
    comm.Barrier()
    for _ in range(reps):
        start = MPI.Wtime()
        comm.Allreduce(MPI.IN_PLACE, buf, op=MPI.SUM)
        times.append(MPI.Wtime() - start)

    t_median = comm.allreduce(float(np.median(times)), op=MPI.MAX)
    t_min = comm.allreduce(float(np.min(times)), op=MPI.MAX)
    return t_median, t_min


def benchmark_group(comm, members, layout, sizes, args):
    """All message sizes on one group. Returns the records (on the group's rank 0 only)."""
    records = []
    for nbytes in sizes:
        reps = reps_for_size(nbytes, args.reps)
        warmup = min(args.warmup, reps)
        t_median, t_min = time_allreduce(comm, nbytes, reps, warmup)
        records.append({
            "q": len(members),
            "members": members,
            "bytes": nbytes,
            "layout": layout,
            "reps": reps,
            "t_median_s": t_median,
            "t_min_s": t_min,
            "bandwidth_GBps": nbytes / t_median / 1e9,
        })
    return records if comm.Get_rank() == 0 else []


def run_all_groups(world, plans, node_of_rank, sizes, args):
    """Benchmark every group in turn; returns all records on ROOT (empty list elsewhere)."""
    my_records = []
    for members in plans:
        sub = make_subcomm(world, members)
        if sub != MPI.COMM_NULL:
            layout = layout_of(members, node_of_rank)
            my_records += benchmark_group(sub, members, layout, sizes, args)
            sub.Free()
        world.Barrier()   # idle ranks wait here until the group is done

    gathered = world.gather(my_records, root=ROOT)
    if world.Get_rank() != ROOT:
        return []
    return [record for rank_records in gathered for record in rank_records]


# ----------------------------------------------------------------------------- fit
def model_columns(q, nbytes):
    """The two regressors of the alpha-beta model: log2(q) and 2(q-1)/q * n."""
    return [math.log2(q), 2.0 * (q - 1) / q * nbytes]


def fit_alpha_beta(measurements):
    """Non-negative least squares fit of a, b to t_median_s.
    Rows are divided by the measured time, so the fit minimises *relative* error;
    otherwise the 64 MB points dominate and the latency a is meaningless.
    r2 is the ordinary R^2 of the fitted model on the raw times."""
    X = np.array([model_columns(m["q"], m["bytes"]) for m in measurements])
    t = np.array([m["t_median_s"] for m in measurements])
    (a, b), _ = nnls(X / t[:, None], np.ones_like(t))

    predicted = X @ np.array([a, b])
    ss_res = float(np.sum((t - predicted) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"a_s": float(a), "b_s_per_byte": float(b), "r2": r2, "n_points": len(t)}


def fit_per_layout(measurements):
    layouts = sorted({m["layout"] for m in measurements})
    return {layout: fit_alpha_beta([m for m in measurements if m["layout"] == layout])
            for layout in layouts}


# ----------------------------------------------------------------------------- output
def write_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))


def format_bytes(nbytes):
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes}{unit}"
        nbytes //= 1024
    return f"{nbytes}TB"


def print_summary(measurements, fits, sizes):
    """Table of median time (us) per size and group, then the fitted a, b."""
    groups = []
    for m in measurements:
        key = (m["q"], m["layout"], tuple(m["members"]))
        if key not in groups:
            groups.append(key)
    lookup = {(m["q"], m["layout"], tuple(m["members"]), m["bytes"]): m for m in measurements}

    header = f"{'bytes':>8} " + " ".join(f"{f'q={q} {layout}':>14}" for q, layout, _ in groups)
    print("\nAllreduce median time per call [us] (bandwidth = bytes / time)")
    print(header)
    for nbytes in sizes:
        cells = [f"{lookup[group + (nbytes,)]['t_median_s'] * 1e6:14.1f}" for group in groups]
        print(f"{format_bytes(nbytes):>8} " + " ".join(cells))

    largest = sizes[-1]
    bandwidths = [f"{lookup[group + (largest,)]['bandwidth_GBps']:14.2f}" for group in groups]
    print(f"{'GB/s':>8} " + " ".join(bandwidths) + f"   (at {format_bytes(largest)})")

    print("\nalpha-beta fit  T = a*log2(q) + 2(q-1)/q * n * b")
    for layout, fit in fits.items():
        print(f"  {layout:6s} a = {fit['a_s'] * 1e6:8.2f} us   "
              f"b = {fit['b_s_per_byte'] * 1e9:.4f} ns/byte "
              f"(1/b = {1e-9 / fit['b_s_per_byte'] if fit['b_s_per_byte'] > 0 else float('inf'):.2f} GB/s)   "
              f"R^2 = {fit['r2']:.4f}")


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    world = MPI.COMM_WORLD
    world_size = world.Get_size()
    if world_size < 2:
        raise SystemExit("bench_mpi.py needs at least 2 MPI processes")

    env = environment_info()
    node_of_rank = gather_node_names(world)
    sizes = message_sizes(args.max_bytes)
    plans = group_plans(node_of_rank)

    start = MPI.Wtime()
    measurements = run_all_groups(world, plans, node_of_rank, sizes, args)
    elapsed = MPI.Wtime() - start

    if world.Get_rank() != ROOT:
        return

    fits = fit_per_layout(measurements)
    result = {
        "config": {
            "P": world_size,
            "nodes": sorted(set(node_of_rank)),
            "node_of_rank": node_of_rank,
            "sizes": sizes,
            "reps": args.reps,
            "reps_per_size": [reps_for_size(n, args.reps) for n in sizes],
            "warmup": args.warmup,
            "tag": args.tag,
            "elapsed_s": elapsed,
        },
        "env": env,
        "measurements": measurements,
        "fit": fits,
    }
    write_json(args.out, result)
    print_summary(measurements, fits, sizes)
    print(f"\nwrote {args.out}  ({len(measurements)} measurements, {elapsed:.1f} s)")


if __name__ == "__main__":
    main()
