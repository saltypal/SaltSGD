"""The R x C process grid and its two communicators (PLAN-FINAL.md section 3.1).

    world rank w  ->  grid row r = w // C,  grid column c = w % C
    row_comm : the C ranks of one grid row    = feature team (same samples, different feature blocks)
    col_comm : the R ranks of one grid column = sample team  (same feature block, different samples)

MPICH places consecutive ranks on the same node, so with C == ppn each feature team sits inside one node.
"""
from collections import OrderedDict
from dataclasses import dataclass

from mpi4py import MPI


@dataclass
class Grid:
    world: MPI.Comm
    rank: int
    size: int
    R: int
    C: int
    r: int
    c: int
    row_comm: MPI.Comm
    col_comm: MPI.Comm

    @property
    def is_root(self):
        return self.rank == 0


def make_grid(R, C, world=MPI.COMM_WORLD):
    rank, size = world.Get_rank(), world.Get_size()
    assert R * C == size, f"grid {R}x{C} needs {R * C} processes, got {size}"
    r, c = divmod(rank, C)
    row_comm = world.Split(color=r, key=c)
    col_comm = world.Split(color=c, key=r)
    return Grid(world, rank, size, R, C, r, c, row_comm, col_comm)


def node_layout(world=MPI.COMM_WORLD):
    """Which node each rank runs on: (node_of_rank list, number of nodes, processes per node)."""
    names = world.allgather(MPI.Get_processor_name())
    nodes = list(OrderedDict.fromkeys(names))
    node_of_rank = [nodes.index(n) for n in names]
    return node_of_rank, len(nodes), len(names) // len(nodes)
