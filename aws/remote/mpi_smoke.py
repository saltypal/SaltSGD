"""2-line MPI check: every rank prints its host and the sum of ranks (= n(n-1)/2)."""
from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
total = np.zeros(1)
comm.Allreduce(np.array([float(comm.rank)]), total)
print(f"rank {comm.rank}/{comm.size} on {MPI.Get_processor_name()} allreduce_sum={total[0]:.0f}", flush=True)
