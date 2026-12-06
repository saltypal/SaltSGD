"""When to average across the sample team (PLAN-FINAL.md section 3.5).

Every schedule answers `should_average(step, measure_drift)` after each optimiser step.
All inputs to the decision are identical on every rank (step counts, globally reduced eval loss,
globally reduced drift), so all columns average at the same step.
"""


class Schedule:
    def __init__(self):
        self.last_avg = 0           # step of the last averaging round

    def since_last(self, step):
        return step - self.last_avg

    def should_average(self, step, measure_drift):
        raise NotImplementedError

    def averaged(self, step):
        self.last_avg = step

    def on_eval(self, eval_loss):
        """Called with the global eval loss at every evaluation (AdaComm uses it)."""


class Never(Schedule):
    """serial / ddp / torchddp: no weight averaging."""

    def should_average(self, step, measure_drift):
        return False


class Fixed(Schedule):
    def __init__(self, tau):
        super().__init__()
        self.tau = tau

    def should_average(self, step, measure_drift):
        return self.since_last(step) >= self.tau


class PostLocal(Schedule):
    """Lin et al. 2020: tau = 1 for the first `warm` steps, then `tau`."""

    def __init__(self, warm, tau):
        super().__init__()
        self.warm, self.tau = warm, tau

    def should_average(self, step, measure_drift):
        return self.since_last(step) >= (1 if step <= self.warm else self.tau)


class AdaComm(Schedule):
    """Wang & Joshi 2019 style: start at tau0, halve tau when the eval loss stops improving by 1%."""

    def __init__(self, tau0):
        super().__init__()
        self.tau, self.best = tau0, None

    def should_average(self, step, measure_drift):
        return self.since_last(step) >= self.tau

    def on_eval(self, eval_loss):
        if self.best is not None and eval_loss > 0.99 * self.best:
            self.tau = max(1, self.tau // 2)
        self.best = eval_loss if self.best is None else min(self.best, eval_loss)


class Drift(Schedule):
    """Ours: every `check` steps measure d = ||w - w_last_avg||^2 / ||w_last_avg||^2 (global max);
    average if d > threshold, or if tau_max steps have passed since the last average."""

    def __init__(self, check, threshold, tau_max):
        super().__init__()
        self.check, self.threshold, self.tau_max = check, threshold, tau_max

    def should_average(self, step, measure_drift):
        if self.since_last(step) >= self.tau_max:
            return True
        if step % self.check == 0:
            return measure_drift() > self.threshold
        return False


def make_schedule(args):
    if args.mode in ("serial", "ddp", "torchddp"):
        return Never()
    return {
        "fixed": lambda: Fixed(args.tau),
        "postlocal": lambda: PostLocal(args.warm, args.tau),
        "adacomm": lambda: AdaComm(args.tau0),
        "drift": lambda: Drift(args.check, args.drift, args.tau_max),
    }[args.avg]()
