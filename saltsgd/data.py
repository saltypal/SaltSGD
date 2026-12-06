"""Load exactly the slice of the data that one rank needs (PLAN-FINAL.md section 2.3).

Rank (r, c) trains on rows [r*N/R, (r+1)*N/R) restricted to its feature block [c*F/C, (c+1)*F/C).
Eval / test rows are split over the R grid rows the same way, with the same feature block.

A shard returns batches ready for the model's first layer:
    sparse (url):        (indices, offsets, weights)   -> nn.EmbeddingBag
    dense (higgs, a9a):  (x,)                          -> x @ W1
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .cli import DATASETS

FILTER_CHUNK = 500_000  # rows filtered at once when cutting out a feature block


def split_range(n, parts, i):
    """[lo, hi) of part i when n items are split into `parts` nearly equal contiguous parts."""
    return n * i // parts, n * (i + 1) // parts


# ----------------------------------------------------------------------------- shards
class DenseShard:
    def __init__(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)

    def __len__(self):
        return len(self.y)

    def batch(self, ids):
        return (torch.from_numpy(self.X[ids]),), torch.from_numpy(self.y[ids])


class SparseShard:
    """CSR rows with local column ids (0 .. block width - 1)."""

    def __init__(self, indptr, indices, data, y):
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices, self.data = indices, data
        self.y = np.asarray(y, dtype=np.float32)

    def __len__(self):
        return len(self.y)

    def batch(self, ids):
        starts = self.indptr[ids]
        lengths = self.indptr[ids + 1] - starts
        offsets = np.zeros(len(ids) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        src = np.repeat(starts - offsets[:-1], lengths) + np.arange(offsets[-1])
        inputs = (torch.from_numpy(self.indices[src].astype(np.int64)),
                  torch.from_numpy(offsets[:-1]),
                  torch.from_numpy(np.ascontiguousarray(self.data[src], dtype=np.float32)))
        return inputs, torch.from_numpy(self.y[ids])


def iterate_chunks(shard, size=4096):
    """Yield (inputs, y) over the whole shard in order (for evaluation)."""
    for lo in range(0, len(shard), size):
        yield shard.batch(np.arange(lo, min(lo + size, len(shard))))


# ----------------------------------------------------------------------------- loading
def load_meta(folder):
    return json.loads((Path(folder) / "meta.json").read_text())


def _npy(folder, name):
    return np.load(Path(folder) / f"{name}.npy", mmap_mode="r")


def keep_feature_block(indptr, indices, data, lo, hi):
    """Keep only entries with column in [lo, hi) and shift them to local ids. Works in row chunks."""
    n = len(indptr) - 1
    new_indptr = np.zeros(n + 1, dtype=np.int64)
    kept_idx, kept_val = [], []
    total = 0
    for a in range(0, n, FILTER_CHUNK):
        b = min(a + FILTER_CHUNK, n)
        s, e = indptr[a], indptr[b]
        idx, val = np.asarray(indices[s:e]), np.asarray(data[s:e])
        mask = (idx >= lo) & (idx < hi)
        row_of = np.repeat(np.arange(b - a), np.diff(indptr[a:b + 1]))
        counts = np.bincount(row_of[mask], minlength=b - a)
        new_indptr[a + 1:b + 1] = total + np.cumsum(counts)
        total += int(counts.sum())
        kept_idx.append((idx[mask] - lo).astype(np.int32))
        kept_val.append(val[mask].astype(np.float32))
    return new_indptr, np.concatenate(kept_idx), np.concatenate(kept_val)


def load_shard(folder, meta, split, rows, cols):
    """Rows [rows[0], rows[1]) and feature block [cols[0], cols[1]) of one split."""
    r0, r1 = rows
    c0, c1 = cols
    y = np.asarray(_npy(folder, f"{split}_y")[r0:r1])
    if meta["format"] == "dense":
        return DenseShard(_npy(folder, f"{split}_X")[r0:r1, c0:c1], y)

    indptr = np.asarray(_npy(folder, f"{split}_indptr")[r0:r1 + 1], dtype=np.int64)
    s, e = indptr[0], indptr[-1]
    indptr = indptr - s
    indices = _npy(folder, f"{split}_indices")[s:e]
    data = _npy(folder, f"{split}_data")[s:e]
    if (c0, c1) == (0, meta["n_features"]):
        # whole width: read into RAM now, so page faults do not land inside the training clock
        return SparseShard(indptr, np.array(indices), np.array(data), y)
    return SparseShard(*keep_feature_block(indptr, indices, data, c0, c1), y)


@dataclass
class Data:
    train: object           # this rank's training shard
    eval: object            # this rank's part of the eval subset (time-to-target checks)
    test: object            # this rank's part of the full test split
    n_features: int         # F (full width)
    block: tuple            # (lo, hi) feature block of this rank
    sparse: bool
    nnz_per_row: float      # average non-zeros per row (sets the first-layer init scale)
    n_train_used: int


def open_data(args, grid):
    folder = Path(args.data_dir) / DATASETS[args.data]
    meta = load_meta(folder)
    F = meta["n_features"]
    block = split_range(F, grid.C, grid.c)
    n_used = int(meta["n_train"] * args.frac)
    n_eval = min(args.eval_rows, meta["n_test"])

    train = load_shard(folder, meta, "train", split_range(n_used, grid.R, grid.r), block)
    eval_ = load_shard(folder, meta, "test", split_range(n_eval, grid.R, grid.r), block)
    test = load_shard(folder, meta, "test", split_range(meta["n_test"], grid.R, grid.r), block)

    sparse = meta["format"] == "csr"
    nnz = meta["train_nnz"] / meta["n_train"] if sparse else float(F)
    return Data(train, eval_, test, F, block, sparse, nnz, n_used)
