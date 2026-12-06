"""Every MPI message of our methods goes through here, so each one is timed and its bytes counted.

Axes (PLAN-FINAL.md section 4.2):
    row   : feature-team Allreduce of the partial pre-activation (every step) + Bcast of replicated params
    col   : sample-team averaging of the weights (every tau steps), or of the gradients in --mode ddp
    drift : the 8-byte Allreduce(MAX) of the drift rule
"""
from contextlib import contextmanager

import numpy as np
import torch
from mpi4py import MPI


class CommStats:
    AXES = ("row", "col", "drift")

    def __init__(self):
        self.seconds = dict.fromkeys(self.AXES, 0.0)
        self.bytes = dict.fromkeys(self.AXES, 0)
        self.ring_bytes = dict.fromkeys(self.AXES, 0.0)   # 2(q-1)/q * n per call
        self.calls = dict.fromkeys(self.AXES, 0)
        self.paused = False                                # True during evaluation: nothing is counted

    @contextmanager
    def track(self, axis, nbytes, q):
        if self.paused:
            yield
            return
        t0 = MPI.Wtime()
        yield
        self.seconds[axis] += MPI.Wtime() - t0
        self.bytes[axis] += nbytes
        self.ring_bytes[axis] += 2 * (q - 1) / q * nbytes
        self.calls[axis] += 1

    @contextmanager
    def pause(self):
        old, self.paused = self.paused, True
        try:
            yield
        finally:
            self.paused = old


# ----------------------------------------------------------------------------- primitives
def _np(t):
    assert t.is_contiguous()
    return t.detach().numpy()


def allreduce_(comm, tensor, stats, axis, op=MPI.SUM):
    """In-place Allreduce of a contiguous tensor, timed and counted on `axis`."""
    with stats.track(axis, tensor.numel() * tensor.element_size(), comm.Get_size()):
        comm.Allreduce(MPI.IN_PLACE, _np(tensor), op=op)
    return tensor


def bcast_(comm, tensor, stats, axis, root=0):
    with stats.track(axis, tensor.numel() * tensor.element_size(), comm.Get_size()):
        comm.Bcast(_np(tensor), root=root)
    return tensor


_FP16_SUM = None


def _fp16_sum_op():
    """User-defined MPI op that adds float16 buffers (MPICH has no built-in float16 sum)."""
    global _FP16_SUM
    if _FP16_SUM is None:
        def add(inbuf, inoutbuf, datatype):
            acc = np.frombuffer(inoutbuf, dtype=np.float16)
            acc += np.frombuffer(inbuf, dtype=np.float16)
        _FP16_SUM = MPI.Op.Create(add, commute=True)
    return _FP16_SUM


def allreduce_fp16_(comm, tensor, stats, axis):
    """Sum a float32 tensor over comm sending float16 (2 bytes per value on the wire)."""
    half = tensor.to(torch.float16).contiguous()
    with stats.track(axis, half.numel() * 2, comm.Get_size()):
        comm.Allreduce(MPI.IN_PLACE, [_np(half).view(np.int16), MPI.INT16_T], op=_fp16_sum_op())
    tensor.copy_(half.to(torch.float32))
    return tensor


# ----------------------------------------------------------------------------- the per-step row message
class _RowAllreduce(torch.autograd.Function):
    """forward: u = sum over the feature team of u_c.   backward: identity.

    Every rank of the row then holds the same u, computes the same loss and the same du,
    and dW1_c = X_c^T du needs no message (PLAN-FINAL.md section 3.3)."""

    @staticmethod
    def forward(ctx, u_c, comm, stats):
        u = u_c.detach().clone().contiguous()
        return allreduce_(comm, u, stats, "row")

    @staticmethod
    def backward(ctx, grad_u):
        return grad_u, None, None


def make_row_reduce(row_comm, stats):
    """The function SaltNet applies to the partial pre-activation (identity if the team has 1 rank)."""
    if row_comm.Get_size() == 1:
        return None
    return lambda u_c: _RowAllreduce.apply(u_c, row_comm, stats)
