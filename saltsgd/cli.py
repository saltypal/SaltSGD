"""Command line of salt.py (PLAN-FINAL.md section 4.1) and the grid shape each mode uses."""
import argparse

MODES = ["serial", "ddp", "local", "fsplit", "2d", "torchddp"]
SCHEDULES = ["fixed", "adacomm", "postlocal", "drift"]

# --data name -> folder under --data-dir (written by prep_data.py)
DATASETS = {
    "a9a": "a9a_np",
    "higgs": "higgs",
    "url_k14": "url_k14",
    "url_k16": "url_k16",
    "url_k18": "url_k18",
    "url_k20": "url_k20",
}


def build_parser():
    ap = argparse.ArgumentParser(description="SaltSGD: 2D (feature x sample) parallel SGD for wide MLPs")
    a = ap.add_argument
    # what to train on
    a("--data", choices=list(DATASETS), default="a9a")
    a("--data-dir", default="data")
    a("--frac", type=float, default=1.0, help="use the first frac * N training rows")
    # how to parallelise
    a("--mode", choices=MODES, default="serial")
    a("--grid", default="", help="R,C for --mode 2d (R = sample teams, C = feature team size)")
    # model and optimiser
    a("--arch", choices=["mlp", "resmlp"], default="mlp")
    a("--hidden", type=int, default=256)
    a("--batch", type=int, default=128)
    a("--lr", type=float, default=0.1)
    a("--opt", choices=["sgd", "adam"], default="sgd", help="adam forces a dense first layer")
    a("--dense-w1", action="store_true", help="dense gradients for the first layer (always on for ddp/torchddp)")
    # averaging schedule (local / fsplit / 2d)
    a("--avg", choices=SCHEDULES, default="fixed")
    a("--tau", type=int, default=8)
    a("--tau0", type=int, default=64)
    a("--warm", type=int, default=500)
    a("--check", type=int, default=4)
    a("--drift", type=float, default=1e-3)
    a("--drift-sample", type=int, default=1 << 16, help="weights sampled per rank for the drift measure")
    a("--tau-max", type=int, default=256)
    a("--fp16-avg", action="store_true")
    a("--no-row-sync", action="store_true", help="skip the Bcast of replicated params (test T4 only)")
    # threads, stopping, evaluation
    a("--threads", type=int, default=1)
    a("--target", type=float, default=0.0, help="0 = read from results/targets.json")
    a("--targets-file", default="results/targets.json")
    a("--eval-every", type=int, default=200)
    a("--eval-rows", type=int, default=20000)
    a("--max-steps", type=int, default=50000)
    a("--max-time", type=float, default=300.0, help="training seconds (evaluation excluded)")
    a("--stop-at-target", action="store_true", help="stop at the first evaluation that reaches the target")
    a("--no-final-test", action="store_true", help="skip the full test-split pass at the end")
    # bookkeeping
    a("--seed", type=int, default=0)
    a("--price-per-node-hour", type=float, default=0.0)
    a("--host-type", default="", help="e.g. c7i-flex.xlarge (also read from $SALT_HOST_TYPE)")
    a("--out", default="", help="results JSON path (empty = do not write)")
    a("--record-loss", action="store_true", help="store every step's loss in the JSON (tests)")
    a("--dump-params", default="", help="write the gathered final parameters to this .npz (tests)")
    a("--live-dir", default="", help="write live progress for the dashboard here (e.g. results/live)")
    a("--live-every", type=int, default=20, help="steps between live progress lines")
    a("--run-name", default="", help="name shown on the dashboard (default: --out file name)")
    return ap


def grid_shape(mode, grid, P):
    """(R, C) for a mode: R splits samples, C splits features."""
    if mode == "serial":
        shape = (1, 1)
    elif mode in ("ddp", "local", "torchddp"):
        shape = (P, 1)
    elif mode == "fsplit":
        shape = (1, P)
    else:
        if not grid:
            raise SystemExit("--mode 2d needs --grid R,C")
        shape = tuple(int(v) for v in grid.split(","))
    if shape[0] * shape[1] != P:
        raise SystemExit(f"grid {shape} does not match {P} MPI processes (mode {mode})")
    return shape


def parse_args(argv=None):
    args = build_parser().parse_args(argv)
    # dense first-layer gradients where sparse ones are impossible or unfair
    if args.mode in ("ddp", "torchddp") or args.opt == "adam":
        args.dense_w1 = True
    return args
