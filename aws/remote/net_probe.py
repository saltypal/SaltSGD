"""net_probe.py: one bandwidth sample between two nodes (rank 0 <-> rank 1), 4 x 64 MB each way.
    mpirun -f hosts -n 2 -ppn 1 .venv/bin/python aws/remote/net_probe.py
Prints one JSON line: time, GB/s one way. Used to watch an m7i-flex network allowance refill."""
import json, time
import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
buf, out = np.ones(16 << 20, np.float32), np.empty(16 << 20, np.float32)   # 64 MB
peer = 1 - comm.rank
comm.Sendrecv(buf[:1024], peer, recvbuf=out[:1024], source=peer)            # warm up
comm.Barrier(); t0 = MPI.Wtime()
for _ in range(4):
    comm.Sendrecv(buf, peer, recvbuf=out, source=peer)
dt = MPI.Wtime() - t0
if comm.rank == 0:
    print(json.dumps({"utc": time.strftime("%H:%M:%S", time.gmtime()), "seconds": round(dt, 3),
                      "gbit_s": round(4 * buf.nbytes * 8 / dt / 1e9, 3)}), flush=True)
