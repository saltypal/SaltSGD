# SaltSGD: FINAL PLAN (v4, 6 Dec 2026, ~11:40 IST). Hard deadline 18:00 IST.

**This file is self-contained and is the single source of truth.** A new chat should read only this file, then build.
It supersedes PLAN.md, HANDOFF.md and all earlier versions of this file.

- Code: a public GitHub repo (nodes git pull it); data: S3 (prepared on the laptop). No secrets, keys or data in the repo.
- Parked idea (NOT in scope): a 3D grid, described in `~/.claude/ideas/saltsgd-3d-grid.md`.
- The student is studying the theory separately (guide: `explainer/training-optimizers-parallelism.docx`).
  - Don't run a teaching syllabus in the build chat.
  - Explain briefly and in plain English when asked.
  - Keep each final reply self-contained.

======================================================================================================
## 0. Decision log (fixed by the student; do NOT re-open)
| # | Decision |
|---|---|
| D1 | **2D grid only** (same structure as HybridSGD). No 3D. |
| D2 | **Neural networks only.** Model = wide MLP (optional `--arch resmlp`). **No logistic regression at all.** |
| D3 | **Row team splits FEATURES (input columns); column team splits SAMPLES (row shards) and runs local SGD.** No neuron split. |
| D4 | **Placement:** the row team (talks every step) lives on the cores **inside one EC2 instance**; the column team (talks every tau steps) spans **instances**. |
| D5 | **PyTorch** does all the maths (layers, autograd, SGD). **MPI (mpi4py + MPICH) carries every message** of our methods. Our methods do not use PyTorch's parallel wrappers. |
| D6 | **Baseline: PyTorch's built-in DDP** (torch.distributed, gloo backend) on the same nodes. This is the only place gloo is used. |
| D7 | **Hybrid MPI + OpenMP** is shown: PyTorch CPU kernels use OpenMP threads (`OMP_NUM_THREADS`, `torch.set_num_threads`). We compare processes x threads per node. |
| D8 | **Datasets: url (main) + HIGGS (second).** Tabular only. Rejected: rcv1, epsilon, the ORION 2026 / SDN DDoS sets on the PC (few columns, near-perfect accuracy), image sets. |
| D9 | **MPI is compulsory. AWS multi-node is compulsory** and never a cut line. |
| D10 | **AWS-first:** the laptop runs only the correctness tests and a small single-machine baseline. All sweeps and scaling run on AWS. |
| D11 | **No Docker / Kubernetes.** Plain EC2 + MPI over SSH. Containers = limitation / future work. |
| D12 | Own contribution: **drift-triggered averaging** (+ fp16 averaging). |
| D13 | Optimizer flag `--opt sgd|adam`, **SGD default.** |
| D14 | Deadline **18:00 IST**. By then: code, tests, laptop + AWS results, figures, report draft; AWS torn down. |
| D15 | Ask the student before: downloads (url already approved and downloading; HIGGS approved for AWS-side download), anything billable on AWS, any AWS account/setting change. Never type passwords, keys or tokens. |

======================================================================================================
## 1. Story of the project (for the report and the viva)
**Title:** *Communication-Efficient, 2D Parallel Stochastic Gradient Descent for Distributed-Memory Optimization*
(subtitle: *HybridSGD for wide neural networks on CPU clusters*).

**Background:**
- Devarakonda & Kannan (arXiv 2501.07526, 2025) arrange P processes as an R x C grid for **linear models**.
  - Processes in a grid row split the **features** and combine partial dot products. They use s-step SGD to bundle s steps into one message.
  - Processes in a grid column split the **samples** and average weights every tau steps (local SGD / FedAvg).
  - They test logistic regression on the LIBSVM datasets url, news20, rcv1 and epsilon, on a Cray supercomputer. They win big on sparse wide data (url, news20) and lose to FedAvg on dense epsilon.

**Our project:**
- Bring the same 2D grid to **neural networks** (an MLP), on **CPU clusters in the cloud (AWS EC2)**, in PyTorch + MPI.
- s-step does not carry over to neural networks: each step depends nonlinearly on the previous one. So the gain must come from small communication groups and infrequent averaging.
- Measure **when** it helps:
  - wide data (url) vs narrow data (HIGGS);
  - more features (column scaling);
  - more data (dataset scaling);
  - more nodes (node scaling);
  - processes vs threads (MPI + OpenMP);
  - our averaging rule vs fixed and published schedules.

**Contributions:**
1. HybridSGD's feature x sample grid carried over to MLPs (feature-split first layer, one Allreduce per step, replicated upper layers).
2. A placement rule (feature team inside a node, sample team across nodes) plus a hybrid MPI + OpenMP study.
3. **Drift-triggered averaging**, compared with fixed tau, AdaComm and post-local SGD.
4. An alpha-beta cost model that predicts the best grid shape, checked against measurements.
5. A full cloud evaluation (node scaling, column scaling, dataset scaling, cost in $), including a comparison with PyTorch DDP.

======================================================================================================
## 2. Datasets

### 2.1 Why these two
The 2D grid has two axes. Each dataset stresses one of them:
| | **url** (Ma et al., ICML 2009) | **HIGGS** (Baldi et al., Nature Comm. 2014) |
|---|---|---|
| What a row is | one web address; label = malicious (1) / benign (0); columns = URL tokens + host/DNS features | one particle collision; label = Higgs signal (1) / background (0); 21 detector + 7 derived features |
| Rows | 2,396,130 | 11,000,000 |
| Columns | 3,231,961 (sparse, ~116 non-zeros per row) | 28 (dense) |
| Stresses | the **feature split** (row team) | the **sample split** (column team), dataset scaling |
| Link | **used in the HybridSGD paper itself** | the standard benchmark for neural networks on tabular data |
| Expected | 2D beats plain data parallel; the gain grows with the column count | little gain from the feature split (like the paper's epsilon result) |
| Source | `https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/url_combined_normalized.bz2` (715,296,163 bytes) | `.../binary/HIGGS.xz` (1,369,767,436 bytes) |
| Where downloaded | laptop only (done 11:42) | laptop only (changed 6 Dec 12:30: all preprocessing is local; AWS only trains) |

### 2.2 Preprocessing: `prep_data.py` (deterministic; the same output on any machine)
**url:**
1. Parse with `sklearn.datasets.load_svmlight_file(path, dtype=np.float32)`. It reads .bz2 directly; run Python with `-I`.
2. Labels: {-1, +1} -> {0, 1}.
3. **Feature hashing** of the 3.2M columns into `F = 2^k`: `new_col = (col * 2654435761) % 2^k` (int64), then `sum_duplicates`.
   Build k = 14, 16, 18, 20 (column scaling). The default is **k = 16 (65,536 columns)**.
4. Shuffle rows with seed 0. Last 10% = **test**; first 20,000 rows of test = **eval subset** (used for time-to-target checks).
5. Save as separate `.npy` files so each rank can memory-map only its slice: `data/url_k16/{train,test}_{indptr,indices,data,y}.npy`.

**HIGGS:**
1. Read with `pandas.read_csv(..., header=None, dtype=float32)`. Column 0 = label.
2. Last 500,000 rows = test (the standard split); eval subset = first 20,000 test rows.
3. Standardise each column with the train mean/std.
4. Save `data/higgs/{train_X,train_y,test_X,test_y}.npy` (float32 / uint8).

**Laptop tests** also use `data/a9a` (already present; 123 columns), densified for the dense code path.

**Row fractions** (dataset scaling): `--frac f` uses the first f*N train rows.

### 2.3 What each rank loads
Rank (r, c) needs train rows `[r*N/R, (r+1)*N/R)` restricted to its feature block `[c*F/C, (c+1)*F/C)`.
- Rows: slice the memory-mapped CSR via `indptr` (contiguous read).
- Columns: keep the entries in the block, then re-index them to local columns.
- Eval/test: the same column block, with rows split over all R grid rows for evaluation.

======================================================================================================
## 3. Method (exact)

### 3.1 Grid and communicators
- `P = R x C` MPI processes. World rank `w`; grid row `r = w // C`; grid column `c = w % C`.
- `row_comm = COMM_WORLD.Split(color=r, key=c)`: **feature team**, C processes. Same samples, different feature blocks.
- `col_comm = COMM_WORLD.Split(color=c, key=r)`: **sample team**, R processes. Same feature block, different sample shards.
- Placement: MPICH places `ppn` consecutive ranks per node. With `C == ppn`, each feature team sits on exactly one node (D4).
  Record `node_of_rank` (from `MPI.Get_processor_name()`) in the JSON.

### 3.2 Model
`F -> H -> H -> 1`, ReLU, BCE-with-logits. Default H = 256. Option `--arch resmlp` adds a residual block `h + relu(Linear(h))` per hidden layer.

| Parameter | Full shape | Rank (r, c) holds |
|---|---|---|
| W1 | F x H | **rows `[c*F/C, (c+1)*F/C)` only: its feature block** (F/C x H) |
| b1, W2, b2, w3, b3 | H, H x H, H, H x 1, 1 | full copy (replicated within and across teams) |

- url: W1 is `nn.EmbeddingBag(F/C, H, mode='sum', sparse=True)` with `per_sample_weights` = feature values. The sparse gradient touches only the rows that were used.
- HIGGS / a9a: W1 is `nn.Linear(F/C, H, bias=False)`.
- Init: build the full W1 with seed `--seed` on every rank, then keep only your block. Replicated params use the same seed on every rank, so all ranks start identical.

### 3.3 One training step on rank (r, c)
1. Draw batch row ids from my shard with RNG seed `seed + 1000*r + step`. All C ranks of the row draw the **same** rows.
2. `u_c = X_batch[:, my block] @ W1_c`  (B x H partial pre-activation). **No message.**
3. **`u = Allreduce_sum(u_c, row_comm)`**: the only per-step message, `4*B*H` bytes, only if C > 1.
   Implemented as `torch.autograd.Function` with forward = Allreduce (in place on a contiguous numpy view) and backward = identity.
4. `h1 = relu(u + b1)`, `h2 = relu(h1 W2 + b2)`, `logit = h2 w3 + b3`, `loss = BCE(logit, y)`. Identical on all ranks of the row.
5. `loss.backward()`. dW1_c = X_c^T * du (local), and du is identical on all ranks of the row. **No message in backward.**
6. Optimizer step (SGD; sparse rows for the url W1).
7. Every `tau` steps (or when the drift rule fires): **column averaging** (3.4).

**Keeping the replicated params identical across the row team:** at each averaging round, after the column average,
`Bcast` b1, W2, b2, w3, b3 from row rank 0 over row_comm. The bytes are small and are counted as row bytes.
Test T4 checks how far they drift without this.

### 3.4 Column averaging (local SGD)
- All of a rank's parameters live in **one flat contiguous float32 tensor** (each `param.data` is a view into it).
- Averaging is one call: `col_comm.Allreduce(IN_PLACE, flat.numpy()); flat /= R`.
- Bytes per round: `4 * (F*H/C + H + H*H + H + H + 1)`.
- With `--fp16-avg`: send a float16 copy (custom MPI sum op on float16, or Allreduce of the fp16-rounded values), counted as 2 bytes per value. The report states exactly how this is done.
- **The averaging decision is global** (all columns average at the same step), so the row team never mixes states.

### 3.5 Averaging schedules (`--avg`)
| Name | Rule |
|---|---|
| `fixed` | average every `--tau` steps |
| `adacomm` | Wang & Joshi 2019 style: start at `--tau0` (default 64) and halve tau (min 1) whenever the eval loss has not improved by 1% since the last evaluation |
| `postlocal` | Lin et al. 2020: tau = 1 for the first `--warm` steps (default 500), then `--tau` |
| **`drift`** (ours) | every `--check` steps (default 4), each rank computes `d = ||flat - flat_at_last_avg||^2 / ||flat_at_last_avg||^2`, then one `Allreduce(MAX)` of that scalar over **COMM_WORLD** (8 bytes, counted). Average if `d > --drift` (default 1e-3) **or** `--tau-max` (default 256) steps have passed since the last average. |
Every averaging step number is logged (`avg_steps`) so the figures can mark them.

### 3.6 Baselines (all in salt.py, same data loading, same evaluation, same metrics)
| `--mode` | What it is | Grid |
|---|---|---|
| `serial` | one process | 1x1 (threads = `--threads`, so 1 thread or a multi-thread OpenMP baseline) |
| `ddp` | **our MPI DDP**: C = 1; after backward, the flat gradient is averaged over all P every step, then the step | P x 1 (W1 uses dense gradients here, so the cost equals real DDP) |
| `local` | local SGD only | P x 1, fixed tau |
| `fsplit` | feature split only | 1 x P |
| `2d` | **HybridSGD-NN** (ours) | R x C |
| `torchddp` | **PyTorch DDP** (`torch.nn.parallel.DistributedDataParallel`, gloo) | P x 1 |

For `torchddp`, launch with the same mpirun. Read rank/size from MPICH's `PMI_RANK`/`PMI_SIZE`, then
`init_process_group('gloo', init_method='tcp://<node0-private-ip>:29500', rank, world_size)`.
On EC2 set `GLOO_SOCKET_IFNAME=ens5`. Dense W1 (`sparse=False`), because DDP needs dense gradients.

### 3.7 Communication cost model (report section + figure 9)
Ring/tree allreduce of n bytes among q processes: `T(q,n) ~ a*log2(q) + 2*(q-1)/q * n * b` (a = latency, b = seconds per byte).

Per step for the 2D grid:
`T_comm(R,C) ~ T_row(C, 4BH) + (1/tau) * T_col(R, 4(FH/C + H^2 + 3H + 1))`
- `T_row` uses the intra-node (shared memory) a and b.
- `T_col` uses the inter-node (TCP) a and b.

`T_comp ~ c0 * B * (nnz_per_row*H/C + 2H^2)`, with c0 fitted from serial runs.

Prediction: wide F (url, large k) favours larger C (it shrinks the column message by C). Narrow F (HIGGS) favours C = 1.
a and b come from `bench_mpi.py` (laptop = shared memory; EC2 = both intra-node and inter-node).

======================================================================================================
## 4. Code layout (new files; old train.py / experiment.py / check.py / report.py now live in `_archive/old-small-version/`; do not build on them)
```
SaltSGD/
  .venv/              DONE: uv venv, Python 3.12; torch 2.15.0+cpu, mpi4py 4.1.2, MPICH 5.0.2 (pip wheel), numpy, scipy, scikit-learn, matplotlib
                      mpirun = .venv/bin/mpirun (tested: 4 ranks OK). pandas still needed for HIGGS (uv pip install pandas).
  PLAN-FINAL.md       this file
  prep_data.py        section 2.2
  salt.py             trainer, all modes (section 3); one JSON per run
  bench_mpi.py        allreduce latency/bandwidth for sizes 8 B .. 64 MB, q = 2..P, writes JSON (fits a, b)
  tests_salt.py       T1-T6 (section 5); run under mpirun
  run_local.sh        laptop matrix (L0-L3)
  aws/                launch.sh, setup_node.sh, make_hosts.sh, run_aws.sh, collect.sh, teardown.sh, README.md
  report_salt.py      results/**/*.json -> figures/*.png, tables/*.csv
  results/local/  results/aws/  figures/  tables/  report/report.md
```

### 4.1 salt.py command line
```
mpirun -n P [-f hosts -ppn PPN] .venv/bin/python salt.py
  --data url_k16|url_k14|url_k18|url_k20|higgs|a9a   --frac 1.0
  --mode serial|ddp|local|fsplit|2d|torchddp   --grid R,C
  --arch mlp|resmlp   --hidden 256   --batch 128   --lr 0.1   --opt sgd|adam
  --avg fixed|adacomm|postlocal|drift   --tau 8 --tau0 64 --warm 500 --check 4 --drift 1e-3 --tau-max 256   --fp16-avg
  --threads 1        (torch.set_num_threads; OMP_NUM_THREADS is also exported by the launcher)
  --target 0.0       (0 = read from results/targets.json)   --eval-every 200   --max-steps 50000   --max-time 300
  --seed 0   --price-per-node-hour 0   --out results/<where>/<name>.json
```

### 4.2 Metric rules (exact)
- Timer: `MPI.Wtime()`, with a Barrier before the start.
- Per step, accumulate: `compute` (everything except MPI calls), `row_comm` (row Allreduce + replicated Bcast), `col_comm` (averaging + drift scalar).
- **Evaluation is excluded from training time.** Every `--eval-every` steps:
  1. stop the clock;
  2. form the averaged model in a temporary copy (column Allreduce, not counted);
  3. each grid row scores 1/R of the eval subset (its feature team cooperates through the row Allreduce);
  4. Allreduce the correct counts and loss sums over WORLD;
  5. restart the clock.
- **Time to target** = max over ranks of the training time at the first evaluation with eval accuracy >= target.
  - `null` if not reached within `--max-steps` / `--max-time`.
  - **Targets:** `results/targets.json`, set once per dataset as 0.99 x the best eval accuracy of the serial run with a 15-minute budget (AWS A1). The laptop uses a provisional target from L1.
- Final: accuracy and loss on the full test split.
- Bytes = payload per rank per call x calls, per axis (row, col, drift); also the ring-equivalent value `2(q-1)/q * n`.
- Cost = nodes x price per node-hour x wall seconds / 3600.
- Peak memory = `resource.getrusage(RUSAGE_SELF).ru_maxrss`.

### 4.3 JSON per run
```
{ "config": {all args, "P", "R", "C", "nodes", "ppn", "threads", "host_type", "node_of_rank": [...]},
  "result": {"time_to_target_s", "steps_to_target", "final_test_acc", "final_test_loss", "train_time_s",
             "time_per_step_ms", "compute_s", "row_comm_s", "col_comm_s", "comm_fraction",
             "row_bytes", "col_bytes", "drift_bytes", "avg_rounds", "steps", "peak_rss_mb", "cost_usd"},
  "curve": [[step, train_time_s, eval_acc, eval_loss, avg_rounds], ...],
  "avg_steps": [...],
  "env": {"torch", "mpi_library", "python", "cpu_model", "hostname0", "utc_start"} }
```

======================================================================================================
## 5. Correctness tests (laptop, before any AWS money): `tests_salt.py`
| ID | Test | Pass if |
|---|---|---|
| T1 | **feature split = serial:** a9a (dense path) and url_k14 subset (sparse path), H=64; grids 1x1, 1x2, 1x4; 200 steps, same seed | losses match to 1e-5 relative each step; gathered W1 and replicated params match to 1e-5 |
| T2 | **weight averaging = gradient averaging:** SGD, momentum 0, tau=1: `local` 4x1 vs `ddp` 4x1 | parameters match to 1e-6 after 200 steps |
| T3 | **2D composes correctly:** `2d` 2x2 tau=1 vs `ddp` 4x1 | parameters match to 1e-5 |
| T4 | replicated params stay identical in the row team | max-min across the row = 0 with the Bcast; also report the drift without it |
| T5 | drift schedule bookkeeping: `--drift 0` means tau=1; `--drift 1e9` means tau = tau-max | exact |
| T6 | `torchddp` 4x1 vs our `ddp` 4x1 (dense W1), same seed | parameters match to 1e-5 |
Output: `results/local/tests.json` + `tests.log`.

======================================================================================================
## 6. Experiments

### 6.1 Defaults
- **url:** k=16, H=256, B=128, SGD, lr tuned once on serial (0.05 / 0.1 / 0.2 / 0.5; keep the best), tau=8, avg=fixed.
- **HIGGS:** H=512, B=256, `--frac 0.2` (2.1M rows) except in dataset scaling.
- Every run is capped at `--max-time 300`. 1 seed, except the headline A2 (3 seeds; report median + min/max).

### 6.2 Measured compute budget (laptop, 1 thread, 6 Dec 10:25)
| Measurement | Value |
|---|---|
| url step (k=18, H=256, B=128, sparse SGD) | 17.8 ms |
| HIGGS step (H=1024, B=256) | 46 ms |
| HIGGS step (H=4096, B=256) | 706 ms |
| Allreduce of 268 MB over 4 laptop ranks | 0.48 s |
| on EC2 TCP | several seconds (that is why k=16 is the default on AWS) |

### 6.3 Laptop (i7-1165G7: 4 physical cores / 8 threads, 14 GB): about 30 min in total
| ID | What | Configs |
|---|---|---|
| L0 | tests T1-T6 | section 5 |
| L1 | serial reference + provisional target + lr choice | url_k16 serial, 4 lrs, `--max-time 180` |
| L2 | MPI microbenchmark (shared memory) | bench_mpi.py, q = 2, 4 |
| L3 | single-machine baseline (figure 10) | url_k16: serial (1 thread), serial (4 OpenMP threads), ddp 4x1, local 4x1, fsplit 1x4, 2d 2x2, torchddp 4x1 |

### 6.4 AWS: the main body of results
**Run independent jobs at the same time on separate node groups** (each with its own hostfile) so everything fits the window.
| ID | Question | Configs | ~Runs | ~Time |
|---|---|---|---|---|
| A0 | does MPI work; how fast is the network? | 2 nodes: hostname test, bench_mpi.py intra- and inter-node | 2 | 10 min |
| A1 | serial references + final targets | 1 node: url_k16 and HIGGS serial, 15 min each (run in parallel on two nodes) | 2 | 15 min |
| A2 | **headline: which method reaches the target fastest?** | all nodes: serial, torchddp, ddp, local, fsplit, 2d (best shape), 2d + drift; url_k16; 3 seeds | ~21 | 45 min |
| A3 | **node scaling (strong)** | nodes 1, 2, 4, (8 / 16 if quota) x ppn 1, 2; for each P: ddp, torchddp, 2d best; url_k16 + HIGGS | ~30 | 60 min |
| A4 | **grid shape** at max P | every R x C with R*C = P (e.g. 8x1, 4x2, 2x4, 1x8) | ~5-8 | 20 min |
| A5 | **averaging schedules** (own contribution) | 2d best: fixed tau 1/4/16/64, adacomm, postlocal, drift (1e-4, 1e-3, 1e-2) | 10 | 25 min |
| A6 | **column scaling** (more features) | url k=14/16/18/20 on ddp vs 2d (C=2) vs 2d (C=ppn) | ~10 | 25 min |
| A7 | **dataset scaling** | HIGGS strong (frac 1.0, nodes 1 to max) and weak (frac proportional to nodes) | ~8 | 25 min |
| A8 | **MPI + OpenMP** | per node with fixed cores: processes x threads = 2x1 vs 1x2 (xlarge) or 4x1 / 2x2 / 1x4 (bigger nodes) | ~4 | 10 min |
| A9 | width | url H = 128/256/512, HIGGS H = 512/1024/2048 on ddp vs 2d best | ~10 | 20 min |
| A10 | placement | feature team inside a node vs split across nodes (rank order changed in the hostfile) | 2 | 5 min |
| A11 | fp16 averaging | 2d best, on/off | 2 | 5 min |
| A12 | batch size (cut first) | B = 32/128/512 | 3 | 10 min |
Total about 5 h of jobs. Run in pairs on split node groups (A5 alongside A6, A7 alongside A9, A8/A10/A11/A12 in pairs), so it takes about a 3 h 15 min window.

======================================================================================================
## 7. AWS runbook (compulsory). Ask the student before every billable step or account change.

### 7.1 Access (the student does this; never handle their secrets)
- The student has **IAM access to an AWS account from a friend** (a sign-in link).
  - The student signs in themselves (browser pane or own browser). Never type passwords or MFA codes for them.
  - For CLI/API access, the student runs `aws configure` / `aws configure sso` / `aws login` in their own terminal.
  - Access keys must never be pasted into the chat.
- **Re-check everything on that account** (facts measured earlier were on another login and may differ):
  - region **ap-southeast-2** unless the student says otherwise;
  - `aws sts get-caller-identity`;
  - On-Demand Standard vCPU quota (`service-quotas get-service-quota --service-code ec2 --quota-code L-1216C47A`);
  - free-plan vs paid plan;
  - credits and who pays (it is the friend's account: tell the student the estimated cost before launching);
  - IAM permissions needed: ec2 RunInstances/Describe*/TerminateInstances/CreateSecurityGroup/AuthorizeSecurityGroupIngress/CreateKeyPair/DeleteKeyPair/CreatePlacementGroup/CreateTags, plus service-quotas read.
- The AWS MCP tool in the Claude app failed authentication on 6 Dec ("Unable to verify your user identity"). If it still fails, use the AWS CLI configured by the student, or the console in the browser pane.

### 7.2 Instances
- Need **>= 2 physical cores per node**, so the feature team lives inside a node (D4). c7i-flex.large = 1 core (2 vCPU), too small.
- With a 16 vCPU quota: **4 x c7i-flex.xlarge** (4 vCPU = 2 physical cores, 8 GB): grid up to 4 x 2, ppn = 2.
  - Alternative: 2 x c7i-flex.2xlarge (8 vCPU = 4 cores): grid 2 x 4, which shows MPI x OpenMP 4x1/2x2/1x4 better.
- Use **both** if the quota allows, one after the other: 4 x xlarge for node scaling, then 2 x 2xlarge for A8.
- **Ask for a quota increase** (32-64 vCPU) to scale to 8-16 nodes. This is an account change: the student/friend decides.
- Check that the instance type is allowed on the account's plan (free plan: EC2 -> Instance types -> "Free tier eligible").
  If xlarge is not allowed: m7i-flex.large / c7i-flex.large with ppn 2 on hyper-threads, labelled honestly.
- Ubuntu 24.04 amd64 (SSM parameter `/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id`), gp3 30 GB, one AZ, default VPC.
- **Cluster placement group** if the type supports it (else none).
- Security group `saltsgd-sg`: SSH 22 from the student's IP /32 only; **all traffic from the same SG** (MPICH and gloo use random ports).
- Key pair `saltsgd-key`; the private key goes in `~/.ssh/saltsgd-key.pem`, chmod 600, never printed. Tag everything `Project=SaltSGD`.
- `_archive/old-small-version/deploy/stack.yaml` and `bootstrap.sh` are old (K3s, wrong region ap-south-1, m7i-flex.large x 2). Do not use them as-is.
  Write `aws/launch.sh` with `aws ec2 run-instances --count N ...`.

### 7.3 Node setup: `aws/setup_node.sh`, run on all nodes in parallel over SSH
1. Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh` (plus `build-essential` if needed).
2. `uv venv -p 3.12 ~/SaltSGD/.venv`, then:
   - `uv pip install torch --index-url https://download.pytorch.org/whl/cpu`
   - `uv pip install mpich mpi4py numpy scipy scikit-learn pandas matplotlib`
   - Same versions as the laptop.
3. `scp` the code: salt.py, prep_data.py, bench_mpi.py, tests_salt.py.
4. (Changed 6 Dec 12:30) No downloads or prep on AWS. The laptop uploads the prepared, zstd-packed folders from `data/packed/` to node 0
   (url_k16 first), checks sha256, extracts them, then node 0 rsyncs `data/` to the other nodes over private IPs.
5. SSH mesh: create a cluster key on node 0, append it to every node's `~/.ssh/authorized_keys`, and set `StrictHostKeyChecking accept-new`.
6. Hostfile from private IPs, `ip:ppn` per line (`make_hosts.sh`). Run `mpirun -f hosts -n N -ppn 1 hostname`, then a 2-node allreduce.
   If it hangs: `-iface ens5`; check the SG self-rule.
7. Same absolute paths on every node (`/home/ubuntu/SaltSGD`).
8. Save evidence: `lscpu`, `nproc`, the instance type (IMDSv2), the bench JSON, `aws ec2 describe-instances` (redacted), console screenshots of running instances.

### 7.4 Running
- `run_aws.sh <matrix-id> <hostfile>` loops over one experiment's configs and skips JSONs that already exist (resumable).
  It logs to `results/aws/logs/`.
- Two groups at once: `hosts_a` (nodes 0-1), `hosts_b` (nodes 2-3).
- `collect.sh`: every 20 min, rsync node0:results/aws -> laptop results/aws. **Everything must be on the laptop before teardown.**

### 7.5 Order
1. Launch 2 nodes, then A0. If OK, launch the rest (up to quota).
2. A1, then A2, then A3, then A4.
3. Then pairs: A5 alongside A6, A7 alongside A9, then A8, A10, A11, A12.

### 7.6 Cost (estimate; confirm in the console)
- c7i-flex.xlarge is about $0.2/h in Sydney. 4 nodes x 3.5 h is about $3. Plus 2 x 2xlarge for 1 h, about $1. EBS is cents.
- Total about $5. It is the friend's account: tell the student before launch.

### 7.7 Teardown: by 16:30 at the latest, then verify
- Terminate every instance tagged Project=SaltSGD.
- Delete the SG, key pair and placement group.
- Check that no volumes, EIPs, snapshots or NAT gateways are left.
- Write `results/aws/teardown-check.txt`. Tell the student exactly what was deleted.

======================================================================================================
## 8. Figures and tables: `report_salt.py`
1. **Time to target by method** (bars, A2; with min/max over seeds), torchddp included.
2. **Node scaling:** time to target and speed-up vs nodes (A3), url and HIGGS panels.
3. **Grid-shape heat map / bars** (A4).
4. **Time breakdown:** compute / row comm / col comm stacked bars per method (A2).
5. **Accuracy vs wall-clock** per averaging schedule with averaging ticks + **bytes vs accuracy** (A5).
6. **Column scaling:** time to target and speed-up of 2d over ddp vs number of columns (A6). *This is the "more features, more benefit" figure.*
7. **Dataset scaling:** strong and weak (A7).
8. **MPI x OpenMP:** time per step for processes x threads (A8).
9. **Cost model vs measured** time per step, all shapes (A4 + bench).
10. **Laptop vs cloud** at the same P (L3 vs A3).
11. (if time) width (A9), placement (A10), fp16 (A11).

Tables:
- T-main: method x dataset x platform (time to target, final acc, comm %, bytes, $).
- T-tests: correctness.
- T-hw: hardware/software versions.
- T-cost: the AWS bill.

======================================================================================================
## 9. Report: `report/report.md` (IEEE conference style; convert to PDF/DOCX at the end if time)
1. Abstract.
2. Introduction: the problem, the gap (HybridSGD shown only for linear models on a supercomputer), the contributions list.
3. Background and related work:
   - data parallel SGD / DDP and allreduce (Li et al. 2020, Thakur et al. 2005);
   - local SGD / FedAvg (Stich 2019, McMahan 2017);
   - adaptive communication (Wang & Joshi 2019, Lin et al. 2020);
   - s-step / CA-SGD (Devarakonda & Demmel 2020);
   - HybridSGD (Devarakonda & Kannan 2025);
   - model/tensor parallelism (Shoeybi et al. 2019);
   - tabular deep learning (Gorishniy et al. 2021).
4. Method: grid and communicators; the feature-split first layer (a figure); the step algorithm; column averaging; drift rule; cost model; why s-step does not apply to neural networks.
5. Implementation: PyTorch + mpi4py/MPICH; flat parameter buffer; timing rules; correctness tests (table).
6. Setup: datasets and preprocessing (hashing), laptop, AWS (types, counts, network, placement), hyper-parameters, targets.
7. Results: figures 1-10, each with "what we see" and "why" (tied back to the cost model).
8. Discussion and limitations:
   - small CPU cluster;
   - hyper-threads where used;
   - few seeds;
   - hashing changes the url problem;
   - no containers (D11);
   - no GPUs;
   - the friend's account and quota limits;
   - the 3D grid as future work.
9. Conclusion.
10. Appendix: exact commands, versions, AWS runbook, cost.
11. References.

======================================================================================================
## 10. Schedule (IST)
| Time | Main build chat | AWS side chat / student |
|---|---|---|
| 11:40-12:40 | prep_data.py (url parse + hashing), salt.py | student signs in to the friend's AWS account; side chat checks identity, quota, plan, prices; writes aws/ scripts |
| 12:40-13:10 | tests_salt.py T1-T6 on the laptop; L1-L3 | side chat dry-runs the scripts (no launch) |
| 13:10 | **student approves the launch** | launch 2 nodes, setup, A0 |
| 13:20-16:15 | A1-A12 in order (pairs on split node groups), collect every 20 min; draft figures from 14:30 | |
| **16:15-16:30** | **final collect, teardown, verification** | |
| 16:30-17:45 | figures + report draft | |
| 17:45-18:00 | buffer | |

### Cut lines (in this order)
1. A12 batch.
2. A11 fp16.
3. A10 placement.
4. A9 width.
5. adacomm/postlocal inside A5 (keep fixed vs drift).
6. A6 reduced to k=14/16/18.
7. the 8/16-node points (if no quota).

**Never cut:** T1-T6, L3, A0-A4, A5 (fixed vs drift), A6, A7, A8, teardown, figures 1-8, the report draft.

======================================================================================================
## 11. Risks and fallbacks
| Risk | Fallback |
|---|---|
| url parse uses too much laptop RAM (~3-4 GB peak) | parse once, save per k; close other programs; worst case parse on AWS node 0 only |
| W1 too big (k=20: 1M x 256 x 4 B = 1 GB per copy) | k=20 only with C >= 2; it shows why the feature split matters |
| Allreduce results differ in the last bits across the row team | the Bcast of replicated params at each averaging round (3.3); T4 measures it |
| MPICH hangs across nodes | `-iface ens5`, SG self-rule, `hostname` test first; fallback: Open MPI from apt |
| gloo picks the wrong interface | `GLOO_SOCKET_IFNAME=ens5` |
| AWS access / permissions problems on the friend's account | student fixes the IAM rights; console in the browser pane; the plan stays the same |
| Quota 16 vCPU | 4 x xlarge (2 cores each); state it in the report |
| Time slip | cut lines; the AWS window is fixed |

======================================================================================================
## 12. References (verify details before citing)
1. A. Devarakonda, R. Kannan. Communication-Efficient, 2D Parallel Stochastic Gradient Descent for Distributed-Memory Optimization. arXiv:2501.07526, 2025.
2. A. Devarakonda, J. Demmel. Avoiding Communication in Logistic Regression. HiPC 2020.
3. S. U. Stich. Local SGD Converges Fast and Communicates Little. ICLR 2019.
4. H. B. McMahan et al. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017.
5. T. Lin, S. U. Stich, K. K. Patel, M. Jaggi. Don't Use Large Mini-Batches, Use Local SGD. ICLR 2020.
6. J. Wang, G. Joshi. Adaptive Communication Strategies to Achieve the Best Error-Runtime Trade-off in Local-Update SGD. SysML 2019.
7. M. Shoeybi et al. Megatron-LM. arXiv:1909.08053, 2019.
8. S. Li et al. PyTorch Distributed: Experiences on Accelerating Data Parallel Training. VLDB 2020.
9. R. Thakur, R. Rabenseifner, W. Gropp. Optimization of Collective Communication Operations in MPICH. IJHPCA 2005.
10. J. Ma, L. K. Saul, S. Savage, G. M. Voelker. Identifying Suspicious URLs: An Application of Large-Scale Online Learning. ICML 2009.
11. P. Baldi, P. Sadowski, D. Whiteson. Searching for Exotic Particles in High-Energy Physics with Deep Learning. Nature Communications 5, 2014.
12. K. Weinberger et al. Feature Hashing for Large Scale Multitask Learning. ICML 2009.
13. Y. Gorishniy, I. Rubachev, V. Khrulkov, A. Babenko. Revisiting Deep Learning Models for Tabular Data. NeurIPS 2021.
14. L. Dalcin, Y.-L. L. Fang. mpi4py: Status Update After 12 Years of Development. Computing in Science & Engineering, 2021.

======================================================================================================
## 13. Prompts to paste into new chats
**Main build chat:**
> Read SaltSGD/PLAN-FINAL.md fully and follow it exactly; it is final.
> Do not re-open section 0. Build in section 10 order, starting with prep_data.py and salt.py.
> The url download may already be in data/url_raw/ (check that it finished: 715,296,163 bytes).
> Ask me before downloads and before anything billable on AWS. Deadline 18:00 IST.
> Keep each final reply short and self-contained.

**AWS side chat:**
> Read PLAN-FINAL.md sections 0, 6.4 and 7 in the SaltSGD folder.
> I have IAM access to a friend's AWS account; I will sign in myself. Never ask me to paste keys or passwords.
> Check identity, region ap-southeast-2, vCPU quota, plan/free-tier eligibility of c7i-flex.xlarge / 2xlarge, and prices.
> Write the aws/ scripts (launch, setup_node, make_hosts, run_aws, collect, teardown) and a dry run.
> Do NOT launch anything until I say yes. Do not edit salt.py; the main chat owns it.
> Teardown by 16:30 and verify.
