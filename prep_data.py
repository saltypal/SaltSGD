"""prep_data.py: turn the raw dataset files into .npy arrays that salt.py memory-maps.

Deterministic: the same output on any machine (PLAN-FINAL.md section 2.2).

Usage (run with -I so nothing in the current folder is imported):
    python -I prep_data.py url   --raw data/url_raw/url_combined_normalized.bz2 --ks 14 16 18 20
    python -I prep_data.py higgs --raw data/higgs_raw/HIGGS.svm     (xz -dk HIGGS.xz first; LIBSVM svmlight format)
    python -I prep_data.py a9a   --raw data/a9a data/a9a.t

Output: one folder per dataset name under data/, read by saltsgd/data.py
    data/<name>/meta.json                         {"format": "csr"|"dense", "n_features", "n_train", "n_test", ...}
    csr   (url_k*):        {train,test}_{indptr,indices,data,y}.npy
    dense (higgs, a9a):    {train,test}_{X,y}.npy
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

SEED = 0
HASH_MULT = 2654435761          # Knuth's multiplicative hash constant
URL_TEST_FRAC = 0.10            # last 10% of the shuffled rows
HIGGS_N_TEST = 500_000          # the standard HIGGS split
HIGGS_FEATURES = 28
A9A_FEATURES = 123
ROW_CHUNK = 250_000             # rows processed at once (bounds the RAM peak)


# ----------------------------------------------------------------------------- helpers
def log(msg):
    print(f"[prep {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_arrays(out_dir, arrays, meta):
    """Write each array as <name>.npy plus a meta.json describing the folder."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in arrays.items():
        np.save(out_dir / f"{name}.npy", arr)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"wrote {out_dir}  {meta}")


def labels_to_01(y):
    """LIBSVM labels {-1, +1} (or {0, 1}) -> uint8 {0, 1}."""
    return (np.asarray(y) > 0).astype(np.uint8)


def hash_columns(cols, k):
    """Feature hashing of column ids into 2^k buckets: (col * HASH_MULT) mod 2^k."""
    return ((cols.astype(np.int64) * HASH_MULT) % (1 << k)).astype(np.int32)


def gather_csr_rows(indptr, indices, data, rows):
    """Return the CSR pieces (indptr, indices, data) of the selected rows, in that order."""
    starts, ends = indptr[rows], indptr[rows + 1]
    lengths = ends - starts
    new_indptr = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(lengths, out=new_indptr[1:])
    # position j of the output reads input position starts[row_of_j] + (j - new_indptr[row_of_j])
    src = np.repeat(starts - new_indptr[:-1], lengths) + np.arange(new_indptr[-1])
    return new_indptr, indices[src], data[src]


# ----------------------------------------------------------------------------- url
def hashed_split(X, rows, k):
    """Rows of X (in the given order), columns hashed into 2^k, duplicates summed. Returns CSR arrays."""
    from scipy.sparse import csr_matrix

    n_out = len(rows)
    indptr = np.zeros(n_out + 1, dtype=np.int64)
    # Upper bound on nnz; np.empty does not touch RAM until written, so only the real size is used.
    indices = np.empty(X.indptr[rows + 1].sum() - X.indptr[rows].sum(), dtype=np.int32)
    data = np.empty(indices.shape[0], dtype=np.float32)
    nnz = 0
    for lo in range(0, n_out, ROW_CHUNK):
        chunk = rows[lo:lo + ROW_CHUNK]
        p, i, d = gather_csr_rows(X.indptr, X.indices, X.data, chunk)
        part = csr_matrix((d, hash_columns(i, k), p), shape=(len(chunk), 1 << k))
        part.sum_duplicates()                       # also sorts the columns inside each row
        m = part.nnz
        indices[nnz:nnz + m] = part.indices
        data[nnz:nnz + m] = part.data
        indptr[lo + 1:lo + 1 + len(chunk)] = nnz + part.indptr[1:]
        nnz += m
    return indptr, indices[:nnz].copy(), data[:nnz].copy()


def prep_url(raw, ks, out_root):
    from sklearn.datasets import load_svmlight_file

    log(f"parsing {raw} (several minutes)")
    X, y = load_svmlight_file(str(raw), dtype=np.float32)
    y = labels_to_01(y)
    n, f_raw = X.shape
    log(f"parsed: {n} rows, {f_raw} columns, {X.nnz} non-zeros")

    perm = np.random.default_rng(SEED).permutation(n)
    n_test = int(round(n * URL_TEST_FRAC))
    splits = {"train": perm[:n - n_test], "test": perm[n - n_test:]}

    for k in ks:
        arrays = {}
        for split, rows in splits.items():
            indptr, indices, data = hashed_split(X, rows, k)
            arrays.update({f"{split}_indptr": indptr, f"{split}_indices": indices,
                           f"{split}_data": data, f"{split}_y": y[rows]})
        meta = {"format": "csr", "n_features": 1 << k, "n_train": len(splits["train"]),
                "n_test": n_test, "raw_features": f_raw, "hash_k": k, "seed": SEED,
                "train_nnz": int(arrays["train_indptr"][-1]), "test_nnz": int(arrays["test_indptr"][-1])}
        save_arrays(Path(out_root) / f"url_k{k}", arrays, meta)
        del arrays


# ----------------------------------------------------------------------------- HIGGS
def standardise(train_X, test_X):
    """Scale every column with the train mean / std (in place, float32)."""
    mean = train_X.mean(axis=0, dtype=np.float64)
    std = train_X.std(axis=0, dtype=np.float64)
    std[std == 0] = 1.0
    for X in (train_X, test_X):
        X -= mean.astype(np.float32)
        X /= std.astype(np.float32)


def prep_higgs(raw, out_root):
    """The LIBSVM copy of HIGGS is in svmlight format (label then index:value), not CSV."""
    from sklearn.datasets import load_svmlight_file

    log(f"parsing {raw} (several minutes)")
    if str(raw).endswith(".xz"):                    # sklearn reads .gz/.bz2 itself, but not .xz (slow: unpack first)
        import lzma
        with lzma.open(raw, "rb") as f:
            X_sparse, y = load_svmlight_file(f, n_features=HIGGS_FEATURES, dtype=np.float32)
    else:
        X_sparse, y = load_svmlight_file(str(raw), n_features=HIGGS_FEATURES, dtype=np.float32)
    X, y = X_sparse.toarray(), labels_to_01(y)
    del X_sparse
    train_X, test_X = X[:-HIGGS_N_TEST], X[-HIGGS_N_TEST:]
    standardise(train_X, test_X)
    arrays = {"train_X": train_X, "train_y": y[:-HIGGS_N_TEST], "test_X": test_X, "test_y": y[-HIGGS_N_TEST:]}
    meta = {"format": "dense", "n_features": X.shape[1], "n_train": len(train_X), "n_test": len(test_X)}
    save_arrays(Path(out_root) / "higgs", arrays, meta)


# ----------------------------------------------------------------------------- a9a (laptop tests)
def prep_a9a(train_file, test_file, out_root):
    from sklearn.datasets import load_svmlight_file

    def load(path):
        X, y = load_svmlight_file(str(path), n_features=A9A_FEATURES, dtype=np.float32)
        return X.toarray(), labels_to_01(y)

    train_X, train_y = load(train_file)
    test_X, test_y = load(test_file)
    perm = np.random.default_rng(SEED).permutation(len(train_X))     # the raw file may be ordered
    arrays = {"train_X": train_X[perm], "train_y": train_y[perm], "test_X": test_X, "test_y": test_y}
    meta = {"format": "dense", "n_features": A9A_FEATURES, "n_train": len(train_X), "n_test": len(test_X)}
    save_arrays(Path(out_root) / "a9a_np", arrays, meta)


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["url", "higgs", "a9a"])
    ap.add_argument("--raw", nargs="+", required=True, help="raw file(s); a9a takes train then test")
    ap.add_argument("--ks", nargs="+", type=int, default=[16], help="url only: hash sizes 2^k")
    ap.add_argument("--out", default="data", help="output root folder")
    args = ap.parse_args()

    t0 = time.time()
    if args.dataset == "url":
        prep_url(args.raw[0], args.ks, args.out)
    elif args.dataset == "higgs":
        prep_higgs(args.raw[0], args.out)
    else:
        prep_a9a(args.raw[0], args.raw[1], args.out)
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
