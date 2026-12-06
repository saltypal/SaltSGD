"""salt.py: train one configuration and write one JSON (PLAN-FINAL.md sections 3-4).

    mpirun -n P [-f hosts -ppn PPN] .venv/bin/python salt.py --data url_k16 --mode 2d --grid 2,2 --out results/local/x.json

All the logic lives in the saltsgd/ package; this file only wires it together.
"""
import sys
from pathlib import Path

from mpi4py import MPI  # initialise MPI before torch starts its thread pools

import torch

from saltsgd import torchddp
from saltsgd.cli import grid_shape, parse_args
from saltsgd.comm import CommStats, make_row_reduce
from saltsgd.data import open_data
from saltsgd.grid import make_grid, node_layout
from saltsgd.livelog import LiveLog
from saltsgd.model import build_model
from saltsgd.results import env_info, load_target, run_config, utc_now, write_json
from saltsgd.summary import build_result, dump_params
from saltsgd.trainer import Trainer


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    utc_start, t_start = utc_now(), MPI.Wtime()

    grid = make_grid(*grid_shape(args.mode, args.grid, MPI.COMM_WORLD.Get_size()))
    layout = node_layout(grid.world)
    if args.mode == "torchddp":
        torchddp.init_gloo(grid)

    data = open_data(args, grid)
    stats = CommStats()
    model = build_model(args, data)
    model.row_reduce = make_row_reduce(grid.row_comm, stats) or model.row_reduce
    run_name = args.run_name or (Path(args.out).stem if args.out else f"{args.mode}_{grid.R}x{grid.C}")
    live = LiveLog(args.live_dir, run_name, grid, args, args.live_every)
    trainer = Trainer(args, grid, data, model, stats, target=load_target(args), live=live)
    if grid.is_root:
        print(f"[salt] {args.mode} grid {grid.R}x{grid.C} data {args.data} F={data.n_features} "
              f"train rows/rank {len(data.train)} target {trainer.target}", flush=True)

    log = trainer.run()
    live.close()
    test = None if args.no_final_test else trainer.final_test()
    wall = MPI.Wtime() - t_start
    result = build_result(trainer, log, test, wall, nodes=layout[1])
    if args.dump_params:
        dump_params(trainer, args.dump_params)

    if grid.is_root:
        out = {"config": run_config(args, grid, layout, torch.get_num_threads()), "result": result,
               "curve": log.curve, "avg_steps": log.avg_steps, "env": env_info(utc_start)}
        if args.record_loss:
            out["losses"] = log.losses
        if args.out:
            write_json(args.out, out)
        print(f"[salt] done: steps {log.steps}  train {result['train_time_s']:.1f}s  "
              f"test acc {result['final_test_acc']}  ttt {result['time_to_target_s']}", flush=True)
    if args.mode == "torchddp":
        torchddp.close()


if __name__ == "__main__":
    sys.exit(main())
