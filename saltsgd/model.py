"""The wide MLP  F -> H -> H -> 1  with a feature-split first layer (PLAN-FINAL.md section 3.2).

    W1 (F x H) : each rank holds only its feature block, rows [lo, hi)          -> FirstLayer
    the rest   : b1, W2, b2, w3, b3 (+ residual layers) replicated on all ranks  -> UpperMLP

forward:  u_c = X[:, block] @ W1_c   ->   u = row_reduce(u_c)  (sum over the feature team)   ->   UpperMLP(u)
"""
import math

import numpy as np
import torch
import torch.nn as nn

INIT_CHUNK = 1024  # rows of W1 drawn per random seed, so any block can be built without the full matrix


def init_w1_block(F, H, lo, hi, scale, seed):
    """Rows [lo, hi) of a full F x H matrix drawn U(-scale, scale) in chunks with seeds (seed, chunk).

    Every rank gets exactly the rows it would get by drawing the full matrix and slicing it,
    but never materialises the full matrix (k = 20 would be 1 GB)."""
    out = np.empty((hi - lo, H), dtype=np.float32)
    for chunk in range(lo // INIT_CHUNK, (hi - 1) // INIT_CHUNK + 1):
        a, b = chunk * INIT_CHUNK, min((chunk + 1) * INIT_CHUNK, F)
        rows = np.random.default_rng([seed, chunk]).uniform(-scale, scale, (b - a, H)).astype(np.float32)
        s, e = max(a, lo), min(b, hi)
        out[s - lo:e - lo] = rows[s - a:e - a]
    return torch.from_numpy(out)


class SparseFirstLayer(nn.Module):
    """u_c = sum over a row's non-zeros of value * W1_c[column]  (nn.EmbeddingBag)."""

    def __init__(self, weight, sparse_grad):
        super().__init__()
        self.bag = nn.EmbeddingBag(weight.shape[0], weight.shape[1], mode="sum", sparse=sparse_grad)
        self.bag.weight.data.copy_(weight)

    @property
    def weight(self):
        return self.bag.weight

    def forward(self, indices, offsets, values):
        return self.bag(indices, offsets, per_sample_weights=values)


class DenseFirstLayer(nn.Module):
    """u_c = x_c @ W1_c  (W1_c stored feature-major, like the sparse layer)."""

    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())

    def forward(self, x):
        return x @ self.weight


class Residual(nn.Module):
    """h + relu(Linear(h))  (--arch resmlp)."""

    def __init__(self, H):
        super().__init__()
        self.fc = nn.Linear(H, H)

    def forward(self, h):
        return h + torch.relu(self.fc(h))


class UpperMLP(nn.Module):
    """Everything above the first matmul; identical on every rank."""

    def __init__(self, H, arch):
        super().__init__()
        self.b1 = nn.Parameter(torch.zeros(H))
        self.res1 = Residual(H) if arch == "resmlp" else nn.Identity()
        self.fc2 = nn.Linear(H, H)
        self.res2 = Residual(H) if arch == "resmlp" else nn.Identity()
        self.out = nn.Linear(H, 1)

    def forward(self, u):
        h1 = self.res1(torch.relu(u + self.b1))
        h2 = self.res2(torch.relu(self.fc2(h1)))
        return self.out(h2).squeeze(-1)


class SaltNet(nn.Module):
    def __init__(self, first, upper, row_reduce=None):
        super().__init__()
        self.first, self.upper = first, upper
        self.row_reduce = row_reduce or (lambda u: u)

    def forward(self, *inputs):
        return self.upper(self.row_reduce(self.first(*inputs)))

    def param_groups(self):
        """(first-layer params, replicated params): the order used by the flat buffer."""
        return [self.first.weight], list(self.upper.parameters())


def build_model(args, data):
    F, H = data.n_features, args.hidden
    lo, hi = data.block
    scale = 1.0 / math.sqrt(data.nnz_per_row)    # like nn.Linear's 1/sqrt(fan_in), on the active inputs
    w1 = init_w1_block(F, H, lo, hi, scale, args.seed)
    if data.sparse:
        first = SparseFirstLayer(w1, sparse_grad=not args.dense_w1)
    else:
        first = DenseFirstLayer(w1)
    torch.manual_seed(args.seed + 1)               # same seed on every rank -> identical replicated params
    upper = UpperMLP(H, args.arch)
    return SaltNet(first, upper)
