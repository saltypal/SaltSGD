# aws/ : run SaltSGD on EC2 (plain EC2 + MPI over SSH)

Everything is driven from the laptop. All settings live in [`config.sh`](config.sh). Every resource is tagged `Project=SaltSGD`.
`DRY_RUN=1 ./<script>` prints what a script would do and changes nothing.

## Account facts (checked 6 Dec 2026, read-only)
| Item | Value |
|---|---|
| Account / role | a friend's AWS account (id only in `config.sh` bucket names), CLI profile `saltsgd` (`aws login`) |
| Plan | **FREE plan**, ACTIVE, **199.98 USD credits left** (valid to 28 May 2027): the run is paid from credits |
| Region | ap-southeast-2 (Sydney), one AZ (first one offering the type), default VPC |
| vCPU quota (On-Demand Standard, L-1216C47A) | **16** (adjustable, no request pending). 16 vCPU = 4 x xlarge **or** 2 x 2xlarge, never both at once |
| Instance types | `c7i-flex.xlarge` (4 vCPU = 2 cores, 8 GiB) and `c7i-flex.2xlarge` (8 vCPU = 4 cores, 16 GiB) are offered; `RunInstances --dry-run` accepted both on the free plan |
| Placement group | these types support only partition/spread, **not cluster**: no cluster placement group is used |
| Prices (Linux, On-Demand) | xlarge 0.22145 USD/h, 2xlarge 0.44289 USD/h |
| Permissions | `AccountFullAccessRole`: run/terminate instances, security groups, key pairs, tags, service-quotas read all worked |

## Cost estimate (paid from credits, not cash)
| Item | Calculation | USD |
|---|---|---|
| 4 x c7i-flex.xlarge | 4 x 0.22145 x 3.4 h (13:10 to 16:30) | 3.01 |
| 2 x c7i-flex.2xlarge for A8-type runs (optional, after tearing down the xlarge nodes) | 2 x 0.44289 x 1 h | 0.89 |
| EBS gp3 50 GB x 4 nodes | about 0.006 USD/h each | 0.10 |
| Public IPv4 (0.005 USD/h each) | 4 x 0.005 x 3.4 h | 0.07 |
| **Total** | | **about 4.1** (hard cap in practice below 6) |

Safety nets: nodes shut themselves down (and terminate) after `MAX_LIFETIME_MIN` = 240 min; `teardown.sh` verifies nothing is left.

## Order of use
```bash
./launch.sh --yes                 # 1. key pair, security group, 4 instances (ask the student first!)
./setup_node.sh all               # 2. code, Python env, ssh mesh, MPI check, evidence
./push_data.sh --speedtest url_k16 a9a_np   # 3. data: upload speed, then the packed tarballs (laptop does all preprocessing)
./make_hosts.sh a --first 0 --nodes 2     # 4. hostfiles for node groups (all = every node)
./make_hosts.sh b --first 2 --nodes 2
./run_aws.sh A0 state/hosts_all   # 5. matrices, in the order of PLAN-FINAL.md 7.5
./collect.sh --loop 20            # 6. every 20 min in a second terminal
./teardown.sh --yes               # 7. by 16:30: final collect, delete, verify
```

### First launch (about 13:10): 2 nodes for A0, then the rest
```bash
./launch.sh --count 2 --yes                  # only after the student's yes
./setup_node.sh all                          # code, env, mesh, MPI check, evidence
./push_data.sh url_k16 a9a_np                # packed data (needed from A1 on, not for A0)
./make_hosts.sh all && ./run_aws.sh A0 state/hosts_all
./launch.sh --count 2 --add --yes            # if A0 is fine: 2 more nodes (quota 16 vCPU = 4 xlarge)
./setup_node.sh all && ./push_data.sh url_k16 a9a_np   # idempotent: sets up all 4, only missing pieces are sent
./make_hosts.sh all; ./make_hosts.sh a --first 0 --nodes 2; ./make_hosts.sh b --first 2 --nodes 2
```
To switch to 2 x 2xlarge for A8-type runs: `./teardown.sh --instances-only --yes`, then `NODE_TYPE=c7i-flex.2xlarge CORES_PER_NODE=4 ./launch.sh --count 2 --yes` (data must be uploaded again).

## Scripts
| Script | What it does |
|---|---|
| `config.sh` | region, profile, names, instance type/count, paths, pins, trainer defaults, prices |
| `lib.sh` | `log/die/mutate/require_yes`, node table, `ssh_node`, `rsync_*`, `for_each_node` |
| `launch.sh [--count N] [--type T] --yes` | key pair `saltsgd-key` (file `~/.ssh/saltsgd-key.pem`, never printed), `saltsgd-sg` (SSH only from your IP /32, all traffic inside the SG), N instances (Ubuntu 24.04, gp3, IMDSv2, self-terminate), writes `state/nodes.tsv` |
| `setup_node.sh <step>` | `code` `install` `mesh` `verify` `evidence` or `all`; `data` / `sync <names>` call `push_data.sh`; `targets` pushes `results/targets.json`. Remote parts are in `remote/` |
| `push_data.sh [--speedtest] <name>...` | uploads `data/packed/<name>.tar.zst` laptop -> node 0, checks sha256, extracts to `~/SaltSGD/data`, copies the tarball to the other nodes over private IPs and extracts there. Idempotent. No downloads or parsing on AWS |
| `make_hosts.sh <name> [--first N] [--nodes K] [--ppn P]` | MPICH hostfile of private IPs, `ip:ppn` lines, to `state/hosts_<name>` |
| `run_aws.sh <A0..A12> <hostfile> [--only s] [--list]` | builds the matrix from `matrix.sh`, runs each job with `mpirun` on the hostfile's first node, one JSON per run at `results/aws/<ID>/<name>.json` (bench: `results/aws/bench_<tag>.json`), skips existing JSONs (resumable), logs to `results/aws/logs/` |
| `collect.sh [--loop MIN]` | rsync `results/aws/` from every node to the laptop (never deletes) |
| `teardown.sh [--instances-only] [--verify-only] --yes` | final collect, terminate, delete SG + key pair (+ local key file), verify, write `results/aws/teardown-check.txt` |
| `ssh.sh <node> [cmd]` | shell on a node |
| `matrix.sh` | the A0..A12 definitions (sourced by `run_aws.sh`) |

## What `setup_node.sh` does on the nodes
1. `code`: rsync the project folder minus `.venv/ data/ _archive/ results/ report/ figures/ explainer/ aws/state/` to `/home/ubuntu/SaltSGD`.
2. `install`: apt build tools, uv, `.venv` (Python 3.12), torch 2.15.0 CPU, mpich 5.0.2, mpi4py 4.1.2, numpy scipy scikit-learn pandas matplotlib (same pins as the laptop).
3. `mesh`: one ed25519 cluster key made on node 0 and copied to the others (through the laptop pipe, never stored there), `StrictHostKeyChecking accept-new`, host keys of all private IPs pre-accepted.
4. data is separate (`push_data.sh`, see the table): the laptop prepares and packs everything; the nodes only download packages (apt, pip), never datasets.
5. `verify`: `mpirun -f hostfiles/hosts_all -n N -ppn 1 hostname`, then a 1-rank-per-node allreduce. If it hangs it retries with `-iface ens5` and remembers it in `state/mpi_iface` (used by `run_aws.sh`).
6. `evidence`: `lscpu`, `nproc`, instance type (IMDSv2), `describe-instances` (no IPs) into `results/aws/evidence/`. Take the console screenshots by hand.
7. After A1 the main chat runs `make_targets.py --runs results/aws/A1 ...` on the laptop to write `results/targets.json`: push it with `./setup_node.sh targets`.

## The matrices (4 nodes x 2 cores = P 8; counts change with the hostfile)
Grid R x C with P = R x C: the feature team (C ranks) sits inside one node, the sample team (R) spans nodes. ddp/local/torchddp use R = P, C = 1; fsplit R = 1, C = P; 2d R = nodes, C = ppn.
| ID | Jobs | Notes |
|---|---|---|
| A0 | 4 | bench intra / inter / 2node (intra + inter fits for fig 9) / all nodes |
| A1 | 2 | serial url_k16 and higgs, 900 s, no early stop; run on two groups with `--only url` / `--only higgs` |
| A2 | 21 | 7 methods x 3 seeds, url_k16 |
| A3 | 26 | nodes 1,2,4 x ppn 1,2 x {ddp, torchddp, 2d} x {url_k16, higgs} |
| A4 | 4 | 8x1, 4x2, 2x4, 1x8 |
| A5 | 10 | fixed tau 1/4/8/16/64, adacomm, postlocal, drift 1e-4/1e-3/1e-2 |
| A6 | 7 | url k = 14/16/18/20; ddp skipped at k=20 (1 GB W1 per copy) |
| A7 | 7 | HIGGS strong and weak |
| A8 | 4 | ppn x threads = 2x1 and 1x2, url_k16 and higgs |
| A9 | 12 | widths, ddp vs 2d |
| A10 | 2 | feature team inside a node vs scattered (`mpirun -ppn 1` wraps ranks round-robin over the nodes) |
| A11 / A12 | 2 / 3 | fp16 averaging on/off; batch 32/128/512 |

Every run: `--max-time 300 --stop-at-target`. `LR_URL=0.2 LR_HIGGS=0.05 ./run_aws.sh ...` sets the tuned learning rates.
Two groups at once: `./run_aws.sh A5 state/hosts_a` in one terminal and `./run_aws.sh A6 state/hosts_b` in another (each uses its own first node as launcher).
A run that fails is logged, the matrix continues, and the exit code is non-zero; run the same command again to retry only the missing JSONs.

## If MPI hangs
Check the security group has the self-rule (`launch.sh` adds it), `GLOO_SOCKET_IFNAME=ens5` (set by `run_aws.sh`), `-iface ens5` (found by `verify`). Last fallback in PLAN-FINAL.md section 11: Open MPI from apt.
