"""Live progress files for the dashboard (dashboard/server.py).

Every rank appends one JSON line every --live-every steps to its own file on its own node:
    <live-dir>/<run>/rank003.jsonl
No MPI messages and nothing inside the training clock: the dashboard's node collects the files.

Line types:
    {"type": "meta", rank, r, c, node, R, C, mode, data, P}     first line
    {"type": "step", step, t, loss, row_s, col_s, drift_s, rounds}
    {"type": "eval", step, t, acc, loss}                        rank 0 only
    {"type": "avg",  step, sec, bytes}                          every averaging round (sample-team message)
"""
import json
from pathlib import Path

from mpi4py import MPI


class LiveLog:
    def __init__(self, live_dir, run_name, grid, args, every):
        self.every = every
        self.file = None
        if not live_dir:
            return
        folder = Path(live_dir) / run_name
        folder.mkdir(parents=True, exist_ok=True)
        self.file = open(folder / f"rank{grid.rank:03d}.jsonl", "w", buffering=1)   # line-buffered
        self._write({"type": "meta", "rank": grid.rank, "r": grid.r, "c": grid.c,
                     "node": MPI.Get_processor_name(), "R": grid.R, "C": grid.C, "P": grid.size,
                     "mode": args.mode, "data": args.data, "batch": args.batch, "hidden": args.hidden,
                     "avg": args.avg, "tau": args.tau, "lr": args.lr, "threads": args.threads})

    def _write(self, obj):
        self.file.write(json.dumps(obj) + "\n")

    def step(self, step, train_time, loss, stats, rounds):
        if self.file is None or step % self.every:
            return
        s = stats.seconds
        self._write({"type": "step", "step": step, "t": round(train_time, 4), "loss": float(loss.detach() if hasattr(loss, "detach") else loss),
                     "row_s": round(s["row"], 4), "col_s": round(s["col"], 4),
                     "drift_s": round(s["drift"], 4), "rounds": rounds})

    def avg(self, step, seconds, nbytes):
        """One sample-team averaging round: when (step), how long, how many bytes this rank sent."""
        if self.file is not None:
            self._write({"type": "avg", "step": step, "sec": round(seconds, 6), "bytes": int(nbytes)})

    def eval(self, step, t, acc, loss):
        if self.file is not None:
            self._write({"type": "eval", "step": step, "t": round(t, 4), "acc": acc, "loss": loss})

    def close(self):
        if self.file is not None:
            self.file.close()
