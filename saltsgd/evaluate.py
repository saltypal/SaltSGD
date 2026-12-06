"""Accuracy and loss on a split. Each grid row scores its own rows (the feature team cooperates
through the row Allreduce); the sums are then added over the sample team. Nothing is counted."""
import torch
import torch.nn.functional as Fn

from .comm import allreduce_
from .data import iterate_chunks


@torch.no_grad()
def evaluate(model, shard, grid, stats):
    """Global (accuracy, mean BCE loss); identical on every rank."""
    sums = torch.zeros(3, dtype=torch.float64)          # correct, loss sum, rows
    with stats.pause():
        for inputs, y in iterate_chunks(shard):
            logits = model(*inputs)
            sums[0] += ((logits > 0).float() == y).sum().item()
            sums[1] += Fn.binary_cross_entropy_with_logits(logits, y, reduction="sum").item()
            sums[2] += len(y)
        allreduce_(grid.col_comm, sums, stats, "col")    # one rank per grid row in each column
    return float(sums[0] / sums[2]), float(sums[1] / sums[2])
