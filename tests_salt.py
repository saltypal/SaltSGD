"""tests_salt.py: correctness tests T1-T6 (PLAN-FINAL.md section 5).

Runs salt.py under mpirun with different grids and compares losses / final parameters.

    .venv/bin/python tests_salt.py                 # all tests
    .venv/bin/python tests_salt.py T2 T6           # some tests
    .venv/bin/python tests_salt.py --skip-url      # a9a only (before url_k14 exists)

Output: results/local/tests.json and results/local/tests.log

Note on T3: `2d` R x C with tau = 1 is mathematically equal to `ddp` with R processes (the same R
sample shards; the feature split is exact). So T3 compares 2d 2x2 with ddp 2x1 (the plan's "ddp 4x1"
would use 4 sample shards, i.e. different data, and could not match).
Note on T2: float32 rounding of the 4-way sum is amplified by the network over many steps, so the
1e-6 parameter check is made at 50 steps; losses are checked over all 200 steps (1e-5).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PY = str(ROOT / ".venv/bin/python")
MPIRUN = str(ROOT / ".venv/bin/mpirun")
WORK = ROOT / "results/local/tests"
COMMON = ["--hidden", "64", "--max-steps", "200", "--eval-every", "200", "--no-final-test",
          "--record-loss", "--seed", "0", "--lr", "0.1"]
URL_SUBSET = ["--data", "url_k14", "--frac", "0.02"]
A9A = ["--data", "a9a"]


# ----------------------------------------------------------------------------- helpers
def log(msg, lines):
    print(msg, flush=True)
    lines.append(msg)


def run_salt(tag, nproc, flags):
    """Run salt.py once; return (json dict, dict of final parameters)."""
    WORK.mkdir(parents=True, exist_ok=True)
    out, npz = WORK / f"{tag}.json", WORK / f"{tag}.npz"
    cmd = [MPIRUN, "-n", str(nproc), PY, str(ROOT / "salt.py"), *COMMON, *flags,
           "--out", str(out), "--dump-params", str(npz)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{tag} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    with np.load(npz) as z:
        params = {k: z[k] for k in z.files}
    return json.loads(out.read_text()), params


def rel_diff(a, b):
    """max |a - b| / max |b|  (0 if both are zero)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    scale = max(np.abs(b).max(), 1e-12)
    return float(np.abs(a - b).max() / scale)


def param_diff(p, q):
    return max(rel_diff(p[k], q[k]) for k in q)


def loss_diff(run_a, run_b):
    a, b = np.array(run_a["losses"]), np.array(run_b["losses"])
    return float((np.abs(a - b) / np.maximum(np.abs(b), 1e-12)).max())


def verdict(name, ok, detail, lines, results):
    log(f"{name}: {'PASS' if ok else 'FAIL'}  {detail}", lines)
    results[name] = {"pass": bool(ok), **detail}


# ----------------------------------------------------------------------------- tests
def t1_feature_split(lines, results, datasets):
    """fsplit 1x2 and 1x4 give the same losses and parameters as serial."""
    for label, data in datasets:
        base, base_p = run_salt(f"T1_{label}_1x1", 1, [*data, "--mode", "serial"])
        for C in (2, 4):
            run, p = run_salt(f"T1_{label}_1x{C}", C, [*data, "--mode", "fsplit"])
            ld, pd = loss_diff(run, base), param_diff(p, base_p)
            verdict(f"T1_{label}_1x{C}", ld < 1e-5 and pd < 1e-5,
                    {"loss_rel": ld, "param_rel": pd}, lines, results)


def t2_weight_vs_gradient_averaging(lines, results):
    """local 4x1 (tau=1) == ddp 4x1. The two only differ by float32 rounding of the 4-way sum, which the
    network amplifies over steps, so parameters are checked at 50 steps (1e-6) and losses over 200 (1e-5)."""
    local, ddp = [*A9A, "--mode", "local", "--tau", "1"], [*A9A, "--mode", "ddp"]
    run_l, p_l = run_salt("T2_local_4x1", 4, local)
    run_d, p_d = run_salt("T2_ddp_4x1", 4, ddp)
    _, p_l50 = run_salt("T2_local_4x1_50", 4, [*local, "--max-steps", "50"])
    _, p_d50 = run_salt("T2_ddp_4x1_50", 4, [*ddp, "--max-steps", "50"])
    pd50, pd200, ld = param_diff(p_l50, p_d50), param_diff(p_l, p_d), loss_diff(run_l, run_d)
    verdict("T2", pd50 < 1e-6 and ld < 1e-5,
            {"param_rel_50": pd50, "loss_rel_200": ld, "param_rel_200 (info)": pd200}, lines, results)


def t3_2d_composes(lines, results):
    run_2, p_2 = run_salt("T3_2d_2x2", 4, [*A9A, "--mode", "2d", "--grid", "2,2", "--tau", "1"])
    run_d, p_d = run_salt("T3_ddp_2x1", 2, [*A9A, "--mode", "ddp"])
    pd = param_diff(p_2, p_d)
    verdict("T3", pd < 1e-5, {"param_rel": pd}, lines, results)


def t4_row_sync(lines, results, data):
    flags = [*data, "--mode", "2d", "--grid", "2,2", "--tau", "8"]
    with_sync, _ = run_salt("T4_sync", 4, flags)
    without, _ = run_salt("T4_nosync", 4, [*flags, "--no-row-sync"])
    s_on = with_sync["result"]["row_param_spread"]
    s_off = without["result"]["row_param_spread"]
    verdict("T4", s_on == 0.0, {"spread_with_bcast": s_on, "spread_without_bcast": s_off}, lines, results)


def t5_drift_bookkeeping(lines, results):
    steps = 64
    base = [*A9A, "--mode", "local", "--avg", "drift", "--check", "1", "--max-steps", str(steps)]
    always, _ = run_salt("T5_drift0", 2, [*base, "--drift", "0"])
    never, _ = run_salt("T5_drift1e9", 2, [*base, "--drift", "1e9", "--tau-max", "16"])
    ok_a = always["avg_steps"] == list(range(1, steps + 1))
    ok_n = never["avg_steps"] == list(range(16, steps + 1, 16))
    verdict("T5", ok_a and ok_n, {"drift0_is_tau1": ok_a, "drift1e9_is_taumax": ok_n}, lines, results)


def t6_torch_ddp(lines, results):
    run_t, p_t = run_salt("T6_torchddp_4x1", 4, [*A9A, "--mode", "torchddp"])
    run_d, p_d = run_salt("T6_ddp_4x1", 4, [*A9A, "--mode", "ddp"])
    pd = param_diff(p_t, p_d)
    verdict("T6", pd < 1e-5, {"param_rel": pd}, lines, results)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="*", default=["T1", "T2", "T3", "T4", "T5", "T6"])
    ap.add_argument("--skip-url", action="store_true")
    args = ap.parse_args()

    datasets = [("a9a", A9A)] + ([] if args.skip_url else [("url", URL_SUBSET)])
    tests = {
        "T1": lambda l, r: t1_feature_split(l, r, datasets),
        "T2": t2_weight_vs_gradient_averaging,
        "T3": t3_2d_composes,
        "T4": lambda l, r: t4_row_sync(l, r, datasets[-1][1]),
        "T5": t5_drift_bookkeeping,
        "T6": t6_torch_ddp,
    }
    lines, results, t0 = [], {}, time.time()
    for name in args.tests:
        tests[name](lines, results)
    log(f"all passed: {all(v['pass'] for v in results.values())}  ({time.time() - t0:.0f} s)", lines)

    out = ROOT / "results/local"
    (out / "tests.json").write_text(json.dumps(results, indent=1))
    (out / "tests.log").write_text("\n".join(lines) + "\n")
    return 0 if all(v["pass"] for v in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
