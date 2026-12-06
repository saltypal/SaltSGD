"""Process-group setup for the PyTorch DDP baseline (--mode torchddp, gloo backend).

Launched by the same mpirun as everything else; MPI is used only here, once, to share rank 0's address.
On EC2 the launcher should export GLOO_SOCKET_IFNAME=ens5.
"""
import os
import socket

import torch.distributed as dist


def init_gloo(grid):
    addr = os.environ.get("MASTER_ADDR") or socket.gethostbyname(socket.gethostname())
    addr = grid.world.bcast(addr, root=0)
    port = int(os.environ.get("MASTER_PORT", "29500"))
    dist.init_process_group("gloo", init_method=f"tcp://{addr}:{port}", rank=grid.rank, world_size=grid.size)


def close():
    if dist.is_initialized():
        dist.destroy_process_group()
