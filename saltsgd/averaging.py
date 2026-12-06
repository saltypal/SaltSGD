"""Column averaging (local SGD) and keeping the feature team's replicated params identical.

    average():       flat = Allreduce_sum(flat, col_comm) / R        (sample team, "col" bytes)
                     then Bcast replicated params from row rank 0     (feature team, "row" bytes)
    drift():         ||flat - flat_at_last_avg||^2 / ||flat_at_last_avg||^2, Allreduce(MAX) over WORLD
    averaged_copy(): temporarily average for evaluation, nothing counted, then restore
"""
from contextlib import contextmanager

import torch
from mpi4py import MPI

from .comm import allreduce_, allreduce_fp16_, bcast_


class Averager:
    def __init__(self, flat_params, grid, stats, fp16=False, row_sync=True, track_drift=False):
        self.fp = flat_params
        self.grid, self.stats = grid, stats
        self.fp16, self.row_sync = fp16, row_sync
        self.reference = flat_params.flat.clone() if track_drift else None
        self.rounds = 0

    def average(self):
        flat, g = self.fp.flat, self.grid
        if g.R > 1:
            if self.fp16:
                allreduce_fp16_(g.col_comm, flat, self.stats, "col")
            else:
                allreduce_(g.col_comm, flat, self.stats, "col")
            flat /= g.R
        if g.C > 1 and self.row_sync:
            bcast_(g.row_comm, self.fp.replicated, self.stats, "row")
        if self.reference is not None:
            self.reference.copy_(flat)
        self.rounds += 1

    def drift(self):
        """Global max of the relative squared distance moved since the last average (8 bytes)."""
        ref = self.reference
        d = torch.tensor([float((self.fp.flat - ref).pow(2).sum() / ref.pow(2).sum().clamp_min(1e-30))],
                         dtype=torch.float64)
        allreduce_(self.grid.world, d, self.stats, "drift", op=MPI.MAX)
        return float(d[0])

    @contextmanager
    def averaged_copy(self):
        """The averaged model for evaluation; the training state is restored afterwards."""
        if self.grid.R == 1:
            yield
            return
        saved = self.fp.flat.clone()
        with self.stats.pause():
            allreduce_(self.grid.col_comm, self.fp.flat, self.stats, "col")
        self.fp.flat /= self.grid.R
        try:
            yield
        finally:
            self.fp.flat.copy_(saved)
