# SaltSGD, explained from the ground up

This document explains the whole project: the problem, the dataset, the model, every way we split the work, adaptive τ in detail, the MPI calls, the AWS cluster, every experiment and what its numbers mean. Read it top to bottom once; after that, use the section headings to look things up. Every number here comes from `results/aws/JOURNAL.md` or the code in `saltsgd/`.

---

## 1. The project in one paragraph

We train a neural network (a wide MLP) to tell malicious URLs from benign ones. One machine can do it, but we want to use many machines and finish sooner. The hard part is not the arithmetic: it is that the machines have to talk to each other, and on a cloud network talking is slow. The base paper, **HybridSGD**, arranges processes in a **2D grid**: along one direction the processes split the **features** (columns of the data), along the other they split the **samples** (rows), and the sample direction only talks every **τ steps** instead of every step. We took that grid from linear models to a neural network, ran it with PyTorch + MPI on 8 AWS machines, and added one idea of our own: **adaptive τ**, which decides by itself when the machines should talk, by measuring how far the weights have moved.

---

## 2. Background you need

### 2.1 SGD in one step

The model has weights `w`. Training repeats one step thousands of times:

1. Take a **mini-batch** of B = 128 rows of data.
2. Run the model on them and compute the **loss** (how wrong it is).
3. Compute the **gradient** `g` = which direction makes the loss go up, for every weight.
4. Move the weights a little the other way: `w ← w − lr · g` (lr = learning rate = 0.5 here).

One pass of steps 1–4 is a **step**. Going once through all training rows is an **epoch**.

### 2.2 Why not Adam?

Adam keeps two extra numbers per weight (running mean and variance of the gradient). That triples the memory per weight and, more important here, those extra numbers would also have to be averaged between machines, or the machines' optimisers drift apart. Plain SGD has no state besides the weights, so averaging the weights is the whole synchronisation. The base paper also uses SGD.

### 2.3 Why distributed training is a communication problem

Two costs make up every step on many machines:

- **compute**: the arithmetic, which shrinks when you add machines;
- **communication**: the bytes the machines exchange, which usually grows or stays the same.

The standard model of one message is **time = α + n/β**: α is the fixed latency per message, β the bandwidth. We measured both (A0 benchmark):

| link | α (latency) | β (bandwidth) |
|---|---|---|
| two processes inside one machine (shared memory) | 3.7 µs | 2.9 GB/s |
| two machines over the AWS network | 51 µs | 1.0 GB/s |

So a message between machines costs about 14× more just to start, and moves data about 3× slower. Every design decision below is about sending fewer or smaller messages across machines.

---

## 3. The dataset: url_k16

- **Source:** the URL reputation dataset (Ma et al., 2009). Each row is one URL; the label says malicious (1) or benign (0).
- **Rows:** 2,156,517 training rows and 239,613 test rows. A part of the training rows is held back as the **eval** set, which we check during training.
- **Raw features:** 3,231,961 columns (words in the URL, host info, and so on). Almost all are zero for any one URL: it is a **sparse** dataset, stored in CSR format (for each row: which columns are non-zero, and their values). About 116 non-zeros per row.
- **Feature hashing:** 3.2 million columns is too wide for our machines (8 GB RAM). We hash every column index into one of 2^k buckets. `k16` means 2^16 = **65,536** columns. Two raw features can land in the same bucket; with 65k buckets that loss is small (the serial model still reaches 98.6 %). We also built k14 (16,384), k18 (262,144) and k20 (1,048,576) for the feature-count test.
- **Why this dataset:** it is wide. Wide data makes the first layer of the network huge, and that is exactly the situation where splitting the features pays off.

### The target

We do not train to a fixed number of epochs. We train until the model is "good enough" and measure how long that took: **time to target**.

- Serial run (one process, 50,000 steps): best eval accuracy 98.60 %.
- Target = 0.99 × 98.60 % = **97.61 %** eval accuracy (`results/targets.json`).
- Every 200 steps we stop the clock, compute eval accuracy, and if it is ≥ 97.61 % we record the time. So time to target has a resolution of 200 steps; that is why the step counts in the tables are all multiples of 200 (3,400, 3,800, 4,200).

### Steps, not epochs

One epoch = 2.16 M rows ÷ 128 per batch ≈ 16,800 steps. The serial run reaches the target in about 4,200 steps, a quarter of one epoch. An epoch-based measure would hide everything interesting; the whole race is over before the first epoch ends. This is normal for large datasets: the model has seen enough examples long before it has seen all of them.

---

## 4. The model

A multilayer perceptron, **F → H → H → 1**, with F = 65,536 inputs and H = 256 hidden units (`saltsgd/model.py`):

```
x (65,536 sparse inputs)
  └─ W1: 65,536 × 256   ← 16.8 million weights = 67 MB in float32. 99.6 % of the model.
  u = x·W1 + b1, ReLU
  └─ W2: 256 × 256      ← 65 k weights
  ReLU
  └─ w3: 256 × 1
logit → sigmoid → probability of "malicious"
loss = binary cross-entropy
```

Everything that follows depends on one fact: **W1 is almost the whole model.** Whoever decides how W1 is split and synchronised decides the communication cost.

Because x is sparse, `x·W1` only touches the ~116 rows of W1 whose columns are non-zero in that URL. We compute it with `nn.EmbeddingBag` (a sum of the selected W1 rows, weighted by the values), which is fast on sparse data.

---

## 5. The ways to split the work

We have P processes. Picture the data as a big table (rows = samples, columns = features) and W1 as a tall matrix with one row per feature.

### 5.1 Serial

One process, all data, all weights. Reference: 4.18 ms/step, target in 17.5 s.

### 5.2 Data parallel (DDP), every step

Each process holds a **full copy** of the model and a different slice of the rows. Every step:

1. each computes its own gradient on its own batch;
2. **Allreduce** the gradients (sum across all processes), divide by P;
3. everyone applies the same averaged gradient, so all copies stay identical.

Cost: the full gradient, **67 MB, every step**. Even though a sparse batch only touches a few thousand W1 rows, the gradient buffer is dense, so all 67 MB move. At 1 GB/s that is at least ~67 ms of pure transfer per step, against 4 ms of compute. We ran two versions:

- `ddp`: our own MPI Allreduce of the gradient buffer;
- `torchddp`: PyTorch's built-in `DistributedDataParallel` over the gloo backend.

Neither reached the target within its time cap (197 ms/step and 350 ms/step on 4 processes). This is the baseline that shows the problem.

### 5.3 Local SGD (also called FedAvg), every τ steps

Same layout as DDP (full copy each, different rows), but the copies train **on their own** for τ steps and then **average their weights** (Allreduce of the weights, divide by P). Between averages the copies differ slightly.

Cost: 67 MB per process, but only every τ steps. With τ = 8 that is 8× fewer rounds than DDP.

FedAvg (McMahan et al., 2017) is the same algorithm in the federated setting; Local SGD (Stich, 2019) is the name in the data-centre setting. In our code this is `--mode local`, and it is the grid shape R × 1.

### 5.4 Feature split (model parallel on the first layer), every step

Now split the **columns** instead. Process c holds only its block of features (columns of x) and the matching block of rows of W1. All processes see the **same** batch of samples.

The first layer is a sum over features, so it splits exactly:

```
u = x · W1 = x[block 1] · W1[block 1] + x[block 2] · W1[block 2] + ... + x[block C] · W1[block C]
```

Each process computes its partial sum, then **Allreduce** adds the partials so everyone has the full u. The rest of the network (W2, w3: tiny) is copied on every process, and since everyone has the same u, everyone computes the same output, loss and gradient for the upper layers. The gradient for W1[block c] only needs x[block c] and the gradient of u, which everyone has. **So there is exactly one Allreduce per step, and no second one on the way back.**

Size of that message: B × H floats = 128 × 256 × 4 bytes = **131 KB**, versus 67 MB for DDP. 500× smaller.

This split is exact: it computes the same numbers as serial, only faster. Test T1 checks this (2-process feature split vs serial, same loss to float precision).

### 5.5 The 2D grid (HybridSGD), our main method

Combine both. Arrange P = R × C processes in a grid:

```
                 feature block 1   feature block 2       ← C columns  (feature split)
sample rows 1      rank 0            rank 1               ← one machine
sample rows 2      rank 2            rank 3               ← another machine
...
R rows (sample split, local SGD between them)
```

- A **grid row** (`row_comm`, the "feature team"): C processes, same samples, different feature blocks. They Allreduce the 131 KB partial u **every step**.
- A **grid column** (`col_comm`, the "sample team"): R processes, same feature block, different samples. They average their W1 block **every τ steps**. Each block is 67 MB / C.

We put each feature team **inside one machine** (C = processes per node = 2). The every-step message then goes through shared memory (3.7 µs, 2.9 GB/s), and only the every-τ-steps averaging crosses the network. A10 measured the difference: feature team inside one machine 103.4 s, scattered across machines 117.0 s (12 % slower).

Rank r·C + c sits at grid row r, column c (`saltsgd/grid.py`); MPICH places consecutive ranks on the same machine, so with C = 2 and 2 processes per machine each feature team lands on one machine automatically.

The two ends of the grid are the methods above: R × 1 is local SGD, 1 × P is feature split.

### 5.6 Why the grid helps: bytes per averaging round

| method | what crosses the network | how often |
|---|---|---|
| DDP | 67 MB gradient | every step |
| local SGD (R × 1) | 67 MB weights | every τ steps |
| 2D grid (R × C) | 67/C MB weights (W1 block) | every τ steps |
| feature split (1 × P) | 131 KB activations | every step |

---

## 6. The base paper: HybridSGD

HybridSGD (the paper our project follows) solves **linear models** (logistic regression, SVM) on a 2D grid. It has two knobs:

- **τ**: how many local steps between averages along the sample direction (as in 5.3).
- **s** (the "s-step" trick): along the feature direction, it unrolls s steps of the linear update so the feature team can do one big Allreduce instead of s small ones. This works because a linear model's update over s steps can be written as one matrix expression (a Gram matrix of the s batches).

**What we kept:** the 2D grid, the two communicators, τ.

**What we did not use:** s-step. An early version of this document said s-step cannot work with a ReLU network. That is wrong for our model, because only the first layer is split and the first layer is linear in W1:

```
u_k     = x_k · W1                       (batch k, B × H)
W1     ← W1 − lr · x_kᵀ · δ_k            (δ_k = dLoss/du_k, B × H, same on every rank)
u_{k+1} = x_{k+1} · W1_old − lr · (x_{k+1} · x_kᵀ) · δ_k
```

`x_{k+1}·x_kᵀ` is a B × B Gram matrix, and it is a sum over feature blocks, like u. So one Allreduce of [partial u for s batches + partial Gram matrices] gives every rank what it needs; the ReLU and upper layers run on the replicated part, so every rank can compute δ_k, then u_{k+1}, and so on for s steps, then update its own W1 block locally. Message: s·B·H + (sB)²/2 floats, once per s steps instead of B·H every step.

We did not build it, for a measured reason: our feature team sits inside one machine, where one message costs 3.7 µs to start and the 131 KB moves at 2.9 GB/s (≈ 45 µs). s-step saves message starts (latency) but sends more bytes (the Gram part grows with s²: at s = 4, B = 128 it is about 0.5 MB extra). Inside one machine latency is already tiny, so the gain is small. It would matter in the one-process-per-machine runs (S), where the feature team crosses the network (51 µs per message). This is the clearest future-work item.

**What we added:** the neural network itself (first layer split, rest replicated), and adaptive τ.

---

## 7. τ and adaptive τ, in depth

### 7.1 What averaging does

Between averages, each grid row trains its own copy of its W1 block on different samples. The copies slowly drift apart. Averaging pulls them back to one point. Two failure modes:

- **Average too often (small τ):** you pay the 67/C MB message again and again while the copies have barely moved. τ = 1 sent 60.9 GB and did not reach the target in 300 s.
- **Average too rarely (large τ):** the copies drift so far apart that their average is a worse model than either one, and training slows or fails. Early in training this risk is highest, because the weights change fastest when they start from random values.

The best fixed τ depends on the dataset, the learning rate, the batch size and the training phase. You only find it by running many trials, and each trial costs a full training run.

### 7.2 Other answers from the literature (we implemented both)

- **AdaComm** (Wang & Joshi, 2019): start with a large τ and halve it whenever the eval loss stops improving. It watches the loss, which we only compute every 200 steps.
- **Post-local SGD** (Lin et al., 2020): τ = 1 for a warm-up phase (we used 500 steps), then a fixed larger τ.

### 7.3 Our rule: average when the weights have moved enough

Code: `Drift` in `saltsgd/schedules.py`, `Averager.drift()` in `saltsgd/averaging.py`.

Right after every averaging round, each process remembers its weights, `w_last`. Every `check` = 4 steps it measures how far it has moved since then, as a fraction of the weights' size:

```
d = ||w − w_last||² / ||w_last||²
```

Then:

1. **Allreduce with MAX** over all processes: everyone gets the largest d in the cluster. The message is one 8-byte number. Everyone gets the same value, so everyone makes the same decision at the same step; nobody waits for a coordinator.
2. If **d > threshold** → average now.
3. If **τ_max = 256** steps have passed since the last average → average anyway (a safety cap).

Why this makes sense: d is small when the weights are barely changing, so averaging would buy little; d is large when they change fast, which is when copies drift apart. The rule averages often early in training and rarely later, without anyone choosing τ.

**Why MAX and not the average of d:** if any one copy has run away, the cluster should average. MAX catches the worst copy.

**Why the 4-step check is cheap:** we do not compare all ~8.4 M weights of a process. We compare a fixed random sample of 65,536 of them (`--drift-sample`), chosen once at start with a per-rank seed. The first version used all weights: about 75 ms per check on the shared core, which made adaptive τ *slower* than fixed τ (109.1 s vs 67.2 s on A2). With the sample, the same run took 27.3 s. The reference norm ||w_last||² is computed once per average and cached.

**Why "relative" (divided by ||w_last||²):** so the threshold means the same thing for any model size: 1e-4 means "the sampled weights moved by 1 % in norm" (√1e-4 = 0.01).

### 7.4 What it actually did (the honest version)

We logged the exact step of every averaging round (`avg_steps` in each result JSON). On the A5 runs (2D grid 4 × 2, 8 processes, 4 machines):

| rule | time to target | rounds | network data | when it averaged |
|---|---|---|---|---|
| fixed τ 8 | 89.7 s | 425 | 14.37 GB | every 8 steps |
| AdaComm | 94.6 s | 456 | 15.42 GB | τ halved down quickly |
| fixed τ 64 | 29.9 s | 59 | 2.00 GB | every 64 |
| **drift 1e-4** | **27.0 s** | **19** | **0.64 GB** | 60, 88, 132, 188, 268, 384, then every 256 |
| drift 1e-3 | 38.6 s | 15 | 0.51 GB | once at 188, then every 256 |
| drift 1e-2 | 26.5 s | 14 | 0.47 GB | never fired: every 256 (the cap) |
| fixed τ 256 (control, A5b) | 26.2 s | 14 | 0.47 GB | every 256 |
| drift 1e-5 (control, A5b) | 108.3 s | 57 | 1.93 GB | 16, 44, 56, … too often |

How to read this:

1. **The big win is averaging rarely.** Fixed τ 8 → τ 256 goes from 89.7 s to 26.2 s. On this dataset the copies can train alone for a long time without hurting the result.
2. **drift 1e-4 is the only threshold that behaved adaptively**: short gaps early (28, 44, 56 steps), growing until it hit the cap. It finished in 27.0 s, the same as the best fixed τ (26.2 s), and we did not have to know 256 in advance.
3. **drift 1e-2 never fired**, so it is simply fixed τ 256 with a different name. An earlier draft claimed "drift is 3.4× faster than τ 8"; that compared τ 256 with τ 8, not the drift rule. We corrected it in the journal (19:25) and ran the controls.
4. **Too low a threshold (1e-5) is as bad as a small τ**: it fires constantly in the first hundred steps.

**The claim we can defend:** adaptive τ matches the best fixed τ (27.0 s vs 26.2 s) without tuning τ, sends 22× less data than fixed τ 8, and its threshold is a relative distance, which carries over between models more easily than a step count. The threshold still has to be chosen (1e-4 worked; 1e-5 and 1e-2 did not adapt usefully), so it moves the tuning problem rather than removing it. It is one dataset and one seed.

---

## 8. MPI: what is actually sent

We use **MPICH** through **mpi4py**. `mpirun -f hostfile -n 16 -ppn 2 python salt.py ...` starts 16 copies of the program, 2 per machine; each gets a **rank** 0–15.

`make_grid` splits the world into two sub-communicators with `MPI.Comm.Split`:
- `row_comm = world.Split(color=r)`: all ranks with the same grid row;
- `col_comm = world.Split(color=c)`: all ranks with the same grid column.

Operations used:

| operation | communicator | what | size | how often |
|---|---|---|---|---|
| Allreduce SUM | row_comm | partial first-layer output u | 131 KB | every step |
| Allreduce SUM, then ÷R | col_comm | W1 block + upper weights | ~67/C MB | every averaging round |
| Bcast | row_comm | upper (replicated) weights from one member | ~0.3 MB | every averaging round |
| Allreduce MAX | world | drift d | 8 bytes | every 4 steps (drift rule) |
| Allreduce SUM | world | gradient (DDP only) | 67 MB | every step |
| Allreduce | world | eval counts, train time (MAX) | bytes | every 200 steps, not timed |

The Bcast keeps the small replicated layers bit-identical inside each feature team after averaging (otherwise float rounding could make them differ).

**Allreduce** = every process contributes a buffer, every process receives the element-wise sum (or max). With R processes in a ring, each sends about 2·(R−1)/R × the buffer size.

Every byte sent is counted per communicator (`stats.bytes["row"]`, `["col"]`), and every wait is timed, which gives the "time split" bars on the dashboard: compute / feature team / averaging.

---

## 9. The software

`salt.py` is the entry point; the package `saltsgd/` has one job per file:

| file | job |
|---|---|
| `cli.py` | all command-line options and their defaults |
| `grid.py` | R × C grid, row_comm and col_comm |
| `data.py` | loads only this rank's rows and feature block from the packed .npy files |
| `model.py` | first layer (sparse EmbeddingBag) + upper MLP |
| `flat.py` | packs all weights (and gradients) into one flat buffer, so one Allreduce moves everything |
| `comm.py` | Allreduce/Bcast wrappers that count bytes and time |
| `averaging.py` | the Averager: average(), drift() |
| `schedules.py` | when to average: Never, Fixed, PostLocal, AdaComm, Drift |
| `trainer.py` | the training loop, evaluation every 200 steps, stop at target |
| `evaluate.py` | accuracy and loss on eval/test with the averaged model |
| `torchddp.py` | the PyTorch DDP baseline |
| `livelog.py` | writes live progress files the dashboard reads |
| `results.py`, `summary.py` | the result JSON of each run |

One training step in the 2D grid, in order:

1. pick the batch (same 128 row ids for the whole feature team: same random seed per grid row);
2. each rank: partial u from its feature block;
3. Allreduce u in row_comm (inside the machine);
4. upper MLP, loss, backward; W1 block gets its gradient locally;
5. SGD update;
6. drift rule: every 4 steps, 8-byte MAX; maybe average (col_comm Allreduce, row_comm Bcast);
7. every 200 steps: evaluate the averaged model (not counted in training time).

**Dashboard** (`dashboard/server.py`, `index.html`): reads the live files of every rank, shows the loss/accuracy curve, the grid map, the machine boxes by AWS name, the time split and the averaging rounds. On AWS it runs on node 0 at port 8080. `./history.sh` replays all recorded runs on the laptop.

---

## 10. The AWS cluster

- **Region:** Sydney (ap-southeast-2).
- **Machines:** 8 × `m7i-flex.large`: 2 vCPU (one physical core with hyper-threading), 8 GiB RAM, 0.1197 USD per hour. 8 machines × 2 vCPU = 16 vCPU, our account's quota.
- **Network:** own VPC and subnet; a security group that lets the nodes talk to each other freely and allows SSH and port 8080 only from our IP. Private IPs 10.20.1.x are used for MPI; public IPs only for SSH from the laptop (they change every restart).
- **Image:** node 0 was set up by hand-scripts (Python 3.12, torch, MPICH, mpi4py, the code from GitHub), then saved as an **AMI**; nodes 2–7 were launched from that image, so they were identical in minutes.
- **Data:** packed datasets in **S3** with SHA-256 checksums; node 0 downloaded them and copied them to the others over the private network.
- **SSH mesh:** a cluster key on every node so `mpirun` on node 0 can start processes on all others.
- **Hostfiles:** `hosts_all` (8 machines × 2), `hosts_g1` (nodes 0–3), `hosts_g2` (nodes 4–7), so two 4-machine experiments could run at once.
- **Monitoring:** CloudWatch metrics (NetworkOut, NetworkPacketsOut), a read-only health script (`aws/watch.sh`), and a 5 USD AWS Budget.
- **Cost:** about 0.96 USD per hour with all 8 running; about 0.08 USD/hour for the disks while stopped.

### The network surprise: burst throttling

"flex" instances advertise up to 12.5 Gbit/s, but that is a **burst**. Each instance has a hidden allowance; once it is spent, the instance drops to its baseline, which we measured at about **0.39 Gbit/s**. Proof:

- the ENA network driver counter `bw_out_allowance_exceeded` (packets held back because the allowance was exceeded) jumped to millions on every node after the heavy runs;
- CloudWatch shows every node sending 1.5–4.3 Gbit/s until 18:30 and flat ~0.39 Gbit/s after 18:35 (`figures/network_throttling.png`);
- the same fixed-τ-8 run went from 26.4 ms/step to 205 ms/step.

The allowance refilled in about 4 minutes of idle, but a heavy run (fixed τ 8 sends ~14 GB) empties it again in 1–2 minutes. So: **every result after 18:38 that sends a lot is marked throttled** and not used as a method result (fp16, batch size, k18/k20, model width). Light runs (drift, τ 256) stayed under the allowance. This itself supports the project's point: on real cloud hardware, bandwidth is the scarce resource, and the method that sends the least is the one that keeps its speed.

---

## 11. Experiments and results

Each test has a short ID in the code (folder names under `results/aws/`). Here they are by what they test.

### Methods compared (A2: 2 machines × 2 processes = 4 processes; local SGD and 2D use τ = 8 where fixed)

| method | grid | time to target |
|---|---|---|
| serial | 1×1 | 17.5 s |
| feature split | 1×4 | 19.0 s |
| 2D grid + adaptive τ (threshold 10⁻³) | 2×2 | 27.3 s |
| 2D grid, fixed τ 8 | 2×2 | 67.2 s |
| local SGD, τ 8 | 4×1 | 152.1 s |
| PyTorch DDP | 4×1 | not reached (197 ms/step) |
| MPI DDP | 4×1 | not reached (350 ms/step) |

With 2 processes per machine, the two processes share **one physical core**, so 4 processes on 2 machines have only 2 real cores. Serial wins here; the parallel versions are compared against each other.

### One process per machine (S): 1 process, 1 thread on each machine

Setup for this table only: N machines × 1 process, 1 thread each; adaptive τ threshold 10⁻³. Compare against the serial run with the same setup (1 process, 1 thread): 17.5 s.

| run | machines | time to target |
|---|---|---|
| serial, 1 thread (same setup) | 1 | 17.5 s |
| feature split | 2 | 14.3 s |
| feature split | 4 | 13.2 s |
| feature split | 8 | 12.1 s |
| 2D + adaptive τ, 2×2 | 4 | 16.3 s |
| 2D + adaptive τ, 2×4 | 8 | 14.4 s |

These are the runs that beat one machine: feature split on 8 machines is 1.45× faster than serial with the same setup (17.5 s → 12.1 s). (A serial run with 2 threads took 19.8 s: the second hyper-thread does not help.) The speed-up is modest because a step is only ~4 ms of compute, so even 50 µs messages matter.

### Grid shape (A4: 16 processes on 8 machines, fixed τ 8)

| R × C | time to target |
|---|---|
| 16×1 (local SGD) | 247.3 s |
| 8×2 | 104.5 s |
| 4×4 | 57.4 s |
| 2×8 | 34.5 s |
| 1×16 (feature split) | 19.0 s |

More feature split = smaller blocks to average = faster, 13× between the two ends. With fixed τ 8, averaging dominates; that is the cost adaptive τ attacks.

### Placement (A10): feature team inside one machine 103.4 s vs spread over machines 117.0 s.

### Averaging rules (A5, A5b): see section 7.4.

### Feature count (A6: DDP vs 2D 4×2, ms per step)

| data | columns | DDP | 2D | 2D faster by |
|---|---|---|---|---|
| url_k14 | 16,384 | 84.7 | 9.94 | 8.5× |
| url_k16 | 65,536 | 407 | 23.0 | 17.7× |
| url_k18 | 262,144 | no step in 9 min (268 MB gradient) | throttled | |

The wider the data, the bigger the gap: DDP's message grows with the number of features, the 2D grid's per-step message (131 KB) does not.

### Machine scaling and dataset size (A3r, A7r)

Run at 21:04–21:14 on rested machines (light throttling only), 2D grid R × 2 with adaptive τ (threshold 1e-3), 2 processes per machine.

**Machine scaling (A3r), all rows:**

| machines | grid | time to target | steps | ms/step | talk | rows per second |
|---|---|---|---|---|---|---|
| 1 | 1×2 | 22.9 s | 4,200 | 5.45 | 9 % | 23 k |
| 2 | 2×2 | 23.8 s | 4,200 | 5.67 | 19 % | 45 k |
| 4 | 4×2 | 27.1 s | 3,800 | 7.14 | 27 % | 72 k |
| 8 | 8×2 | 29.5 s | 3,800 | 7.77 | 30 % | 132 k |

**Dataset size (A7r):** strong = every run sees all rows; weak = the rows grow with the machines (¼, ½, all).

| machines | strong | weak |
|---|---|---|
| 1 | 23.9 s | 24.3 s (¼ of the rows) |
| 2 | 27.6 s | 26.2 s (½) |
| 4 | 27.0 s | 26.7 s (all) |

How to read this, honestly:

1. **Throughput scales, time to target does not.** 8 machines process 5.7× more rows per second than 1 (132 k vs 23 k), but reach the target no sooner. Each grid row takes its own 128-row batch, so 8 rows work through 8× the data per step; yet the steps needed only fell from 4,200 to 3,800. Extra samples per step barely help a model that is "good enough" after a quarter of an epoch. Meanwhile each step gets slower (5.45 → 7.77 ms) as averaging crosses more machines.
2. **Dataset size does not matter here**, for the same reason: the target is reached long before any run has seen all its rows, so a quarter of the data is as good as all of it.
3. So on url_k16 the sample direction gives you **capacity** (more data per second, more memory for a bigger dataset), not a shorter time to this target. Faster time to target came from the feature direction (section S: feature split on 8 machines 12.1 s) and from averaging rarely (section 7). A dataset that needs many epochs would profit from the sample direction; ours does not.

Figures: `figures/fig2_node_scaling.png`, `figures/fig7_dataset_scaling.png`.

### Throttled, not used as method results

fp16 averaging (A11), batch size 32/128/512 (A12), model width (A9), k18/k20 2D. Under the same throttling fp16 still sent fewer bytes (4.23 vs 6.76 GB) and was faster (156 vs 205 ms/step), which is the expected direction.

---

## 12. Limitations

- Adaptive-τ threshold differs by experiment: 10⁻⁴ in the averaging-rule test (A5), the default 10⁻³ everywhere else (methods, S, machine scaling, dataset size). At 10⁻³ the rule fired about once and then mostly averaged at the 256-step cap.

- One seed per configuration; differences of a few seconds (27.0 vs 26.2 s) are within noise.
- One dataset (url_k16) has a target; the other widths are compared by ms/step.
- `m7i-flex.large` has one physical core per machine, so 2 processes per machine share it; and burst networking throttled the heavy runs.
- s-step on the feature side is possible for the first layer (section 6) but not implemented.
- The adaptive rule still has one knob (the threshold), and the 256-step cap did much of the work on this dataset.

---

## 13. Glossary

| term | meaning |
|---|---|
| rank | the number of one MPI process (0 … P−1) |
| P, R, C | total processes, grid rows (sample split), grid columns (feature split) |
| ppn | processes per node (machine) |
| feature team / row_comm | ranks with the same samples and different feature blocks |
| sample team / col_comm | ranks with the same feature block and different samples |
| τ (tau) | steps between averaging rounds |
| averaging round | one Allreduce of the weights across the sample team |
| drift d | relative squared distance the weights moved since the last average |
| τ_max | longest allowed gap between averages (256) |
| Allreduce | every process sends a buffer, every process gets the sum/max |
| Bcast | one process sends a buffer to all others |
| time to target | training time until eval accuracy ≥ 97.61 % |
| talk % | share of training time spent waiting on communication |
| throttled | run whose network fell to the ~0.39 Gbit/s baseline |
| AMI | saved disk image used to clone machines |
| hashing (k16) | mapping 3.2 M raw columns into 2^16 buckets |

---

## 14. Questions you will likely get, with answers

**Why not just use PyTorch DDP?** We did. It sends the full 67 MB gradient every step; on this network that took 197 ms per step against 4 ms of compute, and it never reached the target in its time limit.

**How can a process train if it only sees some of the features?** It does not train alone. Its partial first-layer output is summed with the partials of its teammates (one Allreduce) before anything else happens, so every member sees the full layer output. The result is mathematically identical to the full model.

**Then why not only feature split?** Feature split talks every step, so it only scales while that message is cheap (inside a machine, or few machines). The sample direction lets you add more machines with rare communication. The grid lets you choose the mix.

**What is τ?** The number of steps the sample-team copies train on their own before averaging their weights.

**What does adaptive τ add?** It picks the moment to average from how far the weights actually moved (an 8-byte message every 4 steps), so you do not have to search for τ. It matched the best fixed τ we found (27.0 s vs 26.2 s) with no τ search.

**Was it faster than the best fixed τ?** No, equal within noise. Its value is not needing the search, and averaging more often early on when it matters.

**Why steps and not epochs?** The target is reached after about a quarter of one epoch.

**Why did some runs get slow?** The flex instances' burst network allowance ran out; the ENA counter and CloudWatch show it. We marked those runs throttled.

**Why is serial so fast?** The step is tiny (4 ms) because the input is sparse. Any network message is large compared with that, so beating serial needs whole cores per process and very little communication.
