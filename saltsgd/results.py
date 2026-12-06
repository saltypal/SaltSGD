"""Everything about the output JSON (PLAN-FINAL.md section 4.3) and the accuracy targets."""
import json
import os
import platform
import resource
import socket
from datetime import datetime, timezone
from pathlib import Path

import torch
from mpi4py import MPI


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def env_info(utc_start):
    return {"torch": torch.__version__,
            "mpi_library": MPI.Get_library_version().splitlines()[0].strip(),
            "python": platform.python_version(),
            "cpu_model": cpu_model(),
            "hostname0": socket.gethostname(),
            "utc_start": utc_start}


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0   # Linux reports KB


def load_target(args):
    """--target if given, else results/targets.json[data], else None (no time-to-target)."""
    if args.target > 0:
        return args.target
    path = Path(args.targets_file)
    if path.exists():
        return json.loads(path.read_text()).get(args.data)
    return None


def run_config(args, grid, layout, threads):
    node_of_rank, nodes, ppn = layout
    return {**vars(args), "P": grid.size, "R": grid.R, "C": grid.C, "nodes": nodes, "ppn": ppn,
            "threads": threads, "host_type": args.host_type or os.environ.get("SALT_HOST_TYPE", ""),
            "node_of_rank": node_of_rank}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))
