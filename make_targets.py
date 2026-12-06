"""make_targets.py: set a dataset's accuracy target = 0.99 x the best eval accuracy of its serial runs.

    .venv/bin/python make_targets.py --runs results/local/L1 --data url_k16 --out results/local/targets.json

Merges into an existing targets file (one entry per dataset). PLAN-FINAL.md section 4.2.
"""
import argparse
import json
from pathlib import Path

FACTOR = 0.99


def best_eval_acc(run_dir, data):
    best, best_file = 0.0, None
    for path in sorted(Path(run_dir).glob("*.json")):
        run = json.loads(path.read_text())
        if run["config"]["data"] != data or run["config"]["mode"] != "serial":
            continue
        acc = max(point[2] for point in run["curve"])
        if acc > best:
            best, best_file = acc, path.name
    return best, best_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    best, source = best_eval_acc(args.runs, args.data)
    if source is None:
        raise SystemExit(f"no serial runs for {args.data} in {args.runs}")
    out = Path(args.out)
    targets = json.loads(out.read_text()) if out.exists() else {}
    targets[args.data] = round(FACTOR * best, 4)
    out.write_text(json.dumps(targets, indent=1))
    print(f"{args.data}: best eval acc {best:.4f} ({source}) -> target {targets[args.data]}")


if __name__ == "__main__":
    main()
