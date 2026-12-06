"""The training loop for every mode (PLAN-FINAL.md sections 3.3-3.6 and 4.2).

One step on rank (r, c):
    1. draw batch rows from my shard (seed + 1000 r + step: the whole feature team draws the same rows)
    2. forward  (the first layer's partial result is summed over the feature team: the row message)
    3. backward (no message)
    4. ddp only: average the flat gradient over all ranks (col message)
    5. optimiser step
    6. if the schedule says so: average the weights over the sample team (col message) + row Bcast

Evaluation (every --eval-every steps) is excluded from the training clock.
"""
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as Fn
from mpi4py import MPI

from .averaging import Averager
from .comm import allreduce_
from .evaluate import evaluate
from .flat import FlatGrads, FlatParams
from .schedules import make_schedule

WEIGHT_AVERAGING_MODES = ("local", "fsplit", "2d")


@dataclass
class RunLog:
    steps: int = 0
    train_time: float = 0.0                       # this rank's training seconds
    curve: list = field(default_factory=list)     # [step, train_time_s (max over ranks), acc, loss, rounds]
    avg_steps: list = field(default_factory=list)
    losses: list = field(default_factory=list)
    time_to_target: float = None
    steps_to_target: int = None


def make_optimizer(args, params):
    if args.opt == "adam":
        return torch.optim.Adam(params, lr=args.lr)
    return torch.optim.SGD(params, lr=args.lr)


class Trainer:
    def __init__(self, args, grid, data, model, stats, target=None, live=None):
        self.args, self.grid, self.data, self.stats, self.target = args, grid, data, stats, target
        self.live = live                           # LiveLog for the dashboard (may be disabled)
        self.model = model                         # the plain module (used for evaluation and dumps)
        self.net = model                           # what the step calls (DDP wrapper for torchddp)
        self.schedule = make_schedule(args)
        self.flat = self.grads = self.averager = None

        if args.mode in WEIGHT_AVERAGING_MODES:
            self.flat = FlatParams(*model.param_groups())
            self.averager = Averager(self.flat, grid, stats, fp16=args.fp16_avg,
                                     row_sync=not args.no_row_sync, track_drift=args.avg == "drift",
                                     drift_sample=args.drift_sample)
        elif args.mode == "ddp":
            self.grads = FlatGrads(model.parameters())
        elif args.mode == "torchddp":
            from torch.nn.parallel import DistributedDataParallel
            self.net = DistributedDataParallel(model)

        self.opt = make_optimizer(args, list(model.parameters()))
        self.log = RunLog()

    # ------------------------------------------------------------------ one step
    def sample_batch(self, step):
        rng = np.random.default_rng(self.args.seed + 1000 * self.grid.r + step)
        return rng.integers(0, len(self.data.train), self.args.batch)

    def zero_grad(self):
        if self.grads is not None:
            self.grads.zero()                      # keep .grad bound to the flat buffer
        else:
            self.opt.zero_grad(set_to_none=True)

    def average_gradients(self):
        if self.log.steps == 0 and not self.grads.check_bound():
            raise RuntimeError("gradients are not views into the flat buffer")
        allreduce_(self.grid.world, self.grads.flat, self.stats, "col")
        self.grads.flat /= self.grid.size

    def train_step(self, step):
        inputs, y = self.data.train.batch(self.sample_batch(step))
        self.zero_grad()
        loss = Fn.binary_cross_entropy_with_logits(self.net(*inputs), y)
        loss.backward()
        if self.grads is not None:
            self.average_gradients()
        self.opt.step()
        return loss

    def maybe_average(self, step):
        if self.averager is None:
            return
        if self.schedule.should_average(step, self.averager.drift):
            t0, b0 = MPI.Wtime(), self.stats.bytes["col"] + self.stats.bytes["row"]
            self.averager.average()
            self.schedule.averaged(step)
            self.log.avg_steps.append(step)
            if self.live is not None:
                self.live.avg(step, MPI.Wtime() - t0, self.stats.bytes["col"] + self.stats.bytes["row"] - b0)

    # ------------------------------------------------------------------ evaluation
    def averaged_view(self):
        return self.averager.averaged_copy() if self.averager else nullcontext()

    def global_max(self, value):
        buf = torch.tensor([value], dtype=torch.float64)
        with self.stats.pause():
            allreduce_(self.grid.world, buf, self.stats, "col", op=MPI.MAX)
        return float(buf[0])

    def evaluate_now(self, step):
        """Record one curve point; return True if training should stop."""
        with self.averaged_view():
            acc, loss = evaluate(self.model, self.data.eval, self.grid, self.stats)
        t = self.global_max(self.log.train_time)
        self.schedule.on_eval(loss)
        rounds = self.averager.rounds if self.averager else 0
        self.log.curve.append([step, t, acc, loss, rounds])
        if self.live is not None and self.grid.is_root:
            self.live.eval(step, t, acc, loss)
        if self.target is not None and self.log.time_to_target is None and acc >= self.target:
            self.log.time_to_target, self.log.steps_to_target = t, step
        if self.grid.is_root:
            print(f"step {step:6d}  t {t:7.2f}s  eval acc {acc:.4f}  loss {loss:.4f}  rounds {rounds}", flush=True)
        reached = self.log.time_to_target is not None and self.args.stop_at_target
        return t >= self.args.max_time or reached

    def final_test(self):
        with self.averaged_view():
            return evaluate(self.model, self.data.test, self.grid, self.stats)

    # ------------------------------------------------------------------ main loop
    def run(self):
        a, log = self.args, self.log
        self.grid.world.Barrier()
        stop = False
        while not stop and log.steps < a.max_steps:
            t0 = MPI.Wtime()
            loss = self.train_step(log.steps)
            log.steps += 1
            self.maybe_average(log.steps)
            log.train_time += MPI.Wtime() - t0
            if a.record_loss:
                log.losses.append(float(loss))
            if self.live is not None:
                self.live.step(log.steps, log.train_time, loss, self.stats,
                               self.averager.rounds if self.averager else 0)
            if log.steps % a.eval_every == 0:
                stop = self.evaluate_now(log.steps)
        if not log.curve or log.curve[-1][0] != log.steps:
            self.evaluate_now(log.steps)
        return log
