"""One flat float32 buffer for all parameters (and optionally their gradients).

Each param.data becomes a view into the buffer, so averaging the whole model is a single
MPI call on one contiguous array (PLAN-FINAL.md section 3.4). Layout: [W1 block | replicated params].
"""
import torch


def _bind_views(params, flat):
    offset, views = 0, []
    for p in params:
        n = p.numel()
        views.append(flat[offset:offset + n].view_as(p))
        offset += n
    return views


class FlatParams:
    def __init__(self, first_params, replicated_params):
        self.params = list(first_params) + list(replicated_params)
        self.n_first = sum(p.numel() for p in first_params)
        self.flat = torch.cat([p.detach().reshape(-1) for p in self.params]).contiguous()
        for p, view in zip(self.params, _bind_views(self.params, self.flat)):
            p.data = view

    @property
    def replicated(self):
        """The replicated part (b1, W2, b2, w3, b3, ...): a view."""
        return self.flat[self.n_first:]

    @property
    def first(self):
        return self.flat[:self.n_first]


class FlatGrads:
    """Gradients as views into one buffer (used by --mode ddp to average gradients in one call).

    autograd accumulates into an existing dense .grad in place, so after zero() + backward()
    the buffer holds the full gradient."""

    def __init__(self, params):
        self.params = list(params)
        self.flat = torch.zeros(sum(p.numel() for p in self.params))
        for p, view in zip(self.params, _bind_views(self.params, self.flat)):
            p.grad = view

    def zero(self):
        self.flat.zero_()

    def check_bound(self):
        """True if every .grad is still a view into the buffer (autograd did not replace it)."""
        base = self.flat.data_ptr()
        end = base + self.flat.numel() * self.flat.element_size()
        return all(p.grad is not None and base <= p.grad.data_ptr() < end for p in self.params)
