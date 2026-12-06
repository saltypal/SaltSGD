"""After training: reduce the per-rank numbers into the "result" block, and dump parameters for tests."""
import numpy as np
import torch
from mpi4py import MPI

from .comm import allreduce_
from .results import peak_rss_mb


def _reduce(grid, values, op):
    buf = torch.tensor(values, dtype=torch.float64)
    grid.world.Allreduce(MPI.IN_PLACE, buf.numpy(), op=op)
    return buf.tolist()


def row_param_spread(trainer):
    """Largest max-min of any replicated parameter across a feature team (test T4)."""
    grid, model = trainer.grid, trainer.model
    rep = torch.cat([p.detach().reshape(-1) for p in model.upper.parameters()]).double()
    hi, lo = rep.clone(), rep.clone()
    with trainer.stats.pause():
        allreduce_(grid.row_comm, hi, trainer.stats, "row", op=MPI.MAX)
        allreduce_(grid.row_comm, lo, trainer.stats, "row", op=MPI.MIN)
    return _reduce(grid, [float((hi - lo).max())], MPI.MAX)[0]


def ddp_bytes(trainer, steps):
    """PyTorch DDP's gradient bytes per rank (it hides its own timing, so we count analytically)."""
    n = sum(p.numel() for p in trainer.model.parameters())
    return 4 * n * steps


def build_result(trainer, log, test, wall, nodes):
    a, grid, s = trainer.args, trainer.grid, trainer.stats
    P = grid.size
    train_max = _reduce(grid, [log.train_time], MPI.MAX)[0]
    mean = [v / P for v in _reduce(grid, [log.train_time, s.seconds["row"], s.seconds["col"], s.seconds["drift"]],
                                   MPI.SUM)]
    train_mean, row_s, col_s, drift_s = mean
    comm_s = row_s + col_s + drift_s
    col_bytes = s.bytes["col"]
    if a.mode == "torchddp":
        col_bytes, col_s, comm_s = ddp_bytes(trainer, log.steps), None, None
    return {
        "time_to_target_s": log.time_to_target,
        "steps_to_target": log.steps_to_target,
        "final_test_acc": test[0] if test else None,
        "final_test_loss": test[1] if test else None,
        "train_time_s": train_max,
        "time_per_step_ms": 1000 * train_max / max(log.steps, 1),
        "compute_s": None if comm_s is None else train_mean - comm_s,
        "row_comm_s": row_s,
        "col_comm_s": None if col_s is None else col_s + drift_s,
        "drift_comm_s": drift_s,
        "comm_fraction": None if comm_s is None else comm_s / max(train_mean, 1e-12),
        "row_bytes": s.bytes["row"],
        "col_bytes": col_bytes,
        "drift_bytes": s.bytes["drift"],
        "row_bytes_ring": s.ring_bytes["row"],
        "col_bytes_ring": s.ring_bytes["col"],
        "avg_rounds": trainer.averager.rounds if trainer.averager else 0,
        "steps": log.steps,
        "peak_rss_mb": _reduce(grid, [peak_rss_mb()], MPI.MAX)[0],
        "wall_s": wall,
        "cost_usd": nodes * a.price_per_node_hour * wall / 3600.0,
        "row_param_spread": row_param_spread(trainer),
    }


def dump_params(trainer, path):
    """Gather the full (averaged) model on rank 0 and save it as .npz: W1 plus every replicated param."""
    grid, model = trainer.grid, trainer.model
    with trainer.averaged_view():
        block = model.first.weight.detach().numpy().copy()
        upper = {name: p.detach().numpy().copy() for name, p in model.upper.named_parameters()}
    blocks = grid.row_comm.gather(block, root=0)
    if grid.is_root:
        np.savez(path, W1=np.concatenate(blocks, axis=0), **{f"upper.{k}": v for k, v in upper.items()})
