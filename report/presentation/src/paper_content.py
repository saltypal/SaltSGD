"""Text of the journal paper (IEEE Access), as a list of blocks; build_paper.py turns it into the .docx.

Numbers come from results/aws/**.json (see results/aws/JOURNAL.md); figures from plot_paper.py (figures/paper/)
and the method diagrams in report/presentation/fig/. Block kinds:
    ("h1", key, TITLE)  ("h2", key, Title)  ("p", text)  ("bullets", [text, ...])
    ("eq", key, text)   ("fig", key, png name, "col" | "page", caption)
    ("table", key, caption, rows, column widths, "col" | "page")   ("algo", key, title, [lines])
In the text: {fig:key} {tab:key} {sec:key} {eq:key} {alg:key} are labels, [@key, @key] are citations,
*text* is italic, _{x} is a subscript and ^{x} a superscript. Only use an asterisk for italics.
"""

TITLE = ("Two-Dimensional Parallel SGD with Adaptive Averaging for Wide Neural Networks on a CPU Cloud Cluster")
SHORT_TITLE = "2D Parallel SGD with Adaptive Averaging on a CPU Cloud Cluster"
AUTHORS = ["Satya Srinivas Paladugu", "Roydon Vilber Rodrigues", "Prithvi S"]
GUIDE = "Dr. K Dinesh Kumar"
RUNNING_AUTHORS = "Paladugu et al."
AFFILIATION = ("Department of Artificial Intelligence, Amrita School of Computing, Amrita Vishwa Vidyapeetham, "
               "Bengaluru 560035, India")
CORRESPONDING = "Corresponding author: K Dinesh Kumar."
FUNDING = ("The proposed work was carried out as the High Performance Computing course project of the Department of "
           f"Artificial Intelligence and Data Science, under the guidance of {GUIDE}.")
DATE_LINE = "Submitted December 2026."
FOOTER = "VOLUME XX, 2026"
KEYWORDS = ("Adaptive averaging, cloud computing, distributed training, local SGD, message passing interface (MPI), "
            "model parallelism, process grid, stochastic gradient descent")
ACKNOWLEDGMENT = (f"The authors thank {GUIDE} for guiding this project, and the Amrita School of Computing, "
                  "Bengaluru, for the course on high-performance and cloud computing in which it was carried out.")
BIOS = [  # (NAME IN CAPITALS, text): only facts the authors have given; extend before submission
    ("SATYA SRINIVAS PALADUGU", "is an undergraduate student in Artificial Intelligence and Data Science at the "
     "Amrita School of Computing, Amrita Vishwa Vidyapeetham, Bengaluru, India."),
    ("ROYDON VILBER RODRIGUES", "is an undergraduate student in Artificial Intelligence and Data Science at the "
     "Amrita School of Computing, Amrita Vishwa Vidyapeetham, Bengaluru, India."),
    ("PRITHVI S", "is an undergraduate student in Artificial Intelligence and Data Science at the Amrita School of "
     "Computing, Amrita Vishwa Vidyapeetham, Bengaluru, India."),
    ("K DINESH KUMAR", "is with the Department of Artificial Intelligence, Amrita School of Computing, Amrita Vishwa "
     "Vidyapeetham, Bengaluru, India, and guided the proposed work."),
]

ABSTRACT = (
    "Data-parallel training sends the full gradient over the network at every step, and on commodity cloud "
    "machines this transfer dominates the training time of wide models. The proposed work applies the "
    "two-dimensional process grid of HybridSGD, designed for logistic regression, to a wide multilayer perceptron "
    "with a sparse input layer. Processes in a grid row split the input features of the first layer and combine "
    "their partial outputs at every step, which reproduces the single-process model exactly. Each row is placed "
    "inside one machine, so this frequent exchange uses shared memory. Processes in a grid column split the "
    "samples and average their weights from time to time. For the column we propose adaptive averaging, a rule "
    "that averages only when the weights have drifted far enough since the last average. On an eight-node Amazon "
    "EC2 cluster, every method that reached the target ended within 0.1 percentage points of the same test "
    "accuracy. The 2D grid needed 51 times less time per step than data parallelism and reached the target 5.6 "
    "times sooner than local SGD. Splitting by features was the fastest grid shape on this wide dataset, and "
    "keeping each feature team inside one machine made training 12 % faster. Adaptive averaging matched the best "
    "hand-tuned averaging interval without any tuning and sent 22 times less data than averaging every 8 steps. "
    "Bandwidth throttling of the burstable instances under sustained traffic was the main limit to scaling.")

C = []


def h1(key, t): C.append(("h1", key, t))
def h2(key, t): C.append(("h2", key, t))
def p(t): C.append(("p", t))
def bl(*t): C.append(("bullets", list(t)))
def eq(key, t): C.append(("eq", key, t))
def fig(key, name, width, cap): C.append(("fig", key, name, width, cap))
def tab(key, cap, rows, widths, width="page"): C.append(("table", key, cap, rows, widths, width))
def algo(key, title, lines): C.append(("algo", key, title, lines))


# ================================================================================================== I
h1("intro", "INTRODUCTION")
p("Stochastic gradient descent (SGD) repeats one small update many thousands of times [@bottou], and when one "
  "machine is too slow, several machines share the work [@survey]. The usual way to share it is data "
  "parallelism [@distbelief, @goyal]: every machine holds the whole model, trains on its own part of each "
  "mini-batch, and joins an Allreduce that sums the gradients so that all copies stay equal [@ddp, @horovod]. "
  "That message is as large as the model. For a wide model on commodity cloud machines the transfer takes most "
  "of each step; in our two-machine runs it took 72 % of the step time.")
p("Wide models with sparse inputs, such as classifiers of malicious web addresses [@url], make the problem "
  "sharper. After feature hashing [@hashing], the input layer holds almost all of the weights, while each "
  "mini-batch touches only a small part of it. Most of the gradient therefore belongs to one sparse layer.")
p("Where the data travel matters as much as how much of it travels. Processes on one machine exchange data "
  "through shared memory, while machines share Ethernet links. On our cluster a message between machines cost "
  "about 14 times more to start and moved data about 3 times more slowly than a message inside a machine "
  "({tab:link}). A training method for such clusters should keep its frequent messages inside a machine.")
tab("link", "Measured cost of one MPI Allreduce message on the cluster (α-β fit to 24 message sizes from 8 B "
    "to 64 MB)",
    [["Link", "Start-up latency α", "Bandwidth 1/β"],
     ["Two processes inside one machine (shared memory)", "3.7 µs", "2.9 GB/s"],
     ["Two machines over the cloud network", "51 µs", "1.0 GB/s"]],
    [2.0, 0.75, 0.7], "col")
p("HybridSGD [@hybridsgd, @hybridsgd-code] arranges processes in a two-dimensional grid. Processes in a grid row split the "
  "features of the data and combine partial results at every step; processes in a grid column split the samples "
  "and average their models every τ steps. It was designed for logistic regression on a Cray supercomputer. We "
  "ask four questions about the same grid on a small CPU cloud cluster with a neural network:")
bl("RQ1: Does the 2D grid reach a fixed accuracy sooner than data parallelism and local SGD, and at the same "
   "final accuracy?",
   "RQ2: Which grid shape and which placement of the processes on machines are fastest, and does a simple "
   "communication model predict the ranking?",
   "RQ3: Can a rule that decides during training when to average match a hand-tuned averaging interval?",
   "RQ4: What limits scaling on small, burstable cloud instances?")
p("The proposed work makes the following contributions:")
bl("A mapping of the 2D grid onto an MLP. Only the wide first layer is split by features, which keeps training "
   "exact, and each feature team sits inside one machine, so the every-step message never crosses the network.",
   "Adaptive averaging, a drift-triggered rule that decides during training when a sample team averages, "
   "compared with fixed intervals, AdaComm [@adacomm] and post-local SGD [@postlocal].",
   "An MPI and PyTorch implementation, verified by exactness tests, and a measurement study on eight Amazon "
   "EC2 instances.",
   "A communication cost model of data parallelism, local SGD and the 2D grid, checked against measured times.",
   "Measurements of how burstable instances throttle under sustained MPI traffic, and a way to detect it.")
p("At the same final accuracy, the 2D grid needed 51 times less time per step than data parallelism and reached "
  "the target 5.6 times sooner than local SGD. Adaptive averaging matched the best hand-tuned interval while "
  "averaging 22 times less often than a fixed interval of 8 steps.")
p("{sec:related} reviews related work and {sec:model} states the problem and the cost model. {sec:method} "
  "describes the method and its implementation, {sec:setup} the experimental setup and {sec:results} the "
  "results. {sec:discussion} discusses the limits of the evidence, and {sec:conclusion} answers the research "
  "questions.")

# ================================================================================================== II
h1("related", "RELATED WORK")
h2("rw-dp", "Data parallelism and gradient compression")
p("Data-parallel training averages gradients after every step, first through parameter servers "
  "[@distbelief, @paramserver] and today mostly through Allreduce [@horovod, @ddp]. PyTorch "
  "DistributedDataParallel (DDP) [@ddp] groups the gradient into buckets and overlaps their Allreduce with the "
  "backward pass. Large mini-batches cut the number of steps [@goyal], and asynchronous updates remove the wait "
  "for the slowest worker [@hogwild], yet each step still moves as many bytes as the model has weights. "
  "Compression reduces those bytes: 1-bit SGD [@onebit] and QSGD [@qsgd] quantise the gradient, deep gradient "
  "compression [@dgc] sparsifies it and PowerSGD [@powersgd] factorises it. Compression can be combined with the "
  "proposed method; our half-precision averaging is its simplest form [@mixed].")
h2("rw-mp", "Model, hybrid and multi-dimensional parallelism")
p("Model parallelism splits the weights instead of the data. Krizhevsky [@krizhevsky] used data parallelism for "
  "convolutional layers and model parallelism for the fully connected layers, which hold most of the weights "
  "but little of the computation; our first layer has the same profile. Megatron-LM [@megatron] splits each "
  "transformer layer across GPUs and sums the partial results with one Allreduce. Mesh-TensorFlow [@meshtf] maps "
  "tensor dimensions onto a mesh of processors, and Gholami et al. [@gholami] analyse grids that combine model, "
  "batch and domain parallelism, showing that the best split depends on the layer shapes and the batch size. "
  "Recommendation models such as DLRM [@dlrm] shard large sparse embedding tables by rows and copy the small "
  "dense layers. Our first layer is such a table. We split it by features inside a machine and combine that "
  "split with occasional averaging across machines, a pairing these systems do not use.")
h2("rw-local", "Local SGD and model averaging")
p("Federated averaging [@fedavg] lets each worker take several local steps before the models are averaged. "
  "Stich [@stich] analysed the scheme in the data centre under the name local SGD and proved that it converges "
  "with far fewer averages. Yu et al. [@yu] and Wang and Joshi [@coopsgd] extend the analysis, and Woodworth et "
  "al. [@woodworth] compare local SGD with mini-batch SGD. The interval τ between averages trades traffic "
  "against divergence: a small τ sends often, and a large τ lets the replicas drift apart.")
h2("rw-adaptive", "Adaptive and dynamic averaging")
p("AdaComm [@adacomm] starts with a large τ and halves it whenever the training loss stops improving. Post-local "
  "SGD [@postlocal] averages after every step during a warm-up and then switches to local SGD. Both rules decide "
  "from the loss or the step count. Kamp et al. [@kamp] synchronise a worker only when its model has moved "
  "further than a threshold from a shared reference, and LAG [@lag] skips a gradient upload that has changed "
  "little. Our adaptive rule also measures the model. It differs from dynamic averaging [@kamp] in three ways. "
  "The distance is relative to the norm of the last average, so a threshold carries over between models of "
  "different scale. It is computed on a fixed random sample of the weights, which makes the check cheap. And one "
  "Allreduce of the maximum gives every process of the grid the same decision at the same step, without a "
  "coordinator.")
h2("rw-ca", "Communication-avoiding and feature-partitioned methods")
p("Devarakonda and Demmel [@casgd] rewrote *s* consecutive SGD steps of logistic regression so that one message "
  "carries the data for all *s* steps, which helps when latency dominates. CoCoA [@cocoa] and distributed "
  "coordinate descent [@hydra] partition the features of linear models across machines. For the collectives "
  "themselves, MPICH chooses among ring, recursive-doubling and tree algorithms [@thakur]; the ring Allreduce is "
  "bandwidth-optimal [@ring], and the α-β (Hockney) model [@hockney, @chan] predicts the cost of all of them.")
h2("rw-base", "HybridSGD")
p("Devarakonda and Kannan [@hybridsgd] combine these ideas. A grid of P = R × C processes splits the data matrix "
  "into R parts by samples and C parts by features. Processes in a grid row share samples, split features and "
  "run *s*-step SGD on the sum of their partial dot products; processes in a grid column share features, split "
  "samples and average their models every τ steps. On a Cray supercomputer with LIBSVM data [@libsvm], the "
  "method gave large gains on sparse, high-dimensional sets such as url and news20 and was slower than plain "
  "federated averaging on the dense epsilon set. Their study does not treat neural networks or cloud machines, "
  "whose networks are slower and more variable than those of supercomputers [@jackson]. {tab:related} compares "
  "the closest works.")
tab("related", "Closest related work",
    [["Work", "Model", "How the work is split", "Communication", "Platform"],
     ["DDP [@ddp], Horovod [@horovod]", "any", "samples", "gradient Allreduce every step", "GPU or CPU cluster"],
     ["Local SGD [@stich], FedAvg [@fedavg]", "any", "samples", "weight average every τ steps", "data centre, devices"],
     ["AdaComm [@adacomm], post-local [@postlocal]", "neural nets", "samples", "τ from loss or step count",
      "GPU cluster"],
     ["Dynamic averaging [@kamp]", "neural nets", "samples", "average when a model drifts from a reference",
      "simulated devices"],
     ["Megatron-LM [@megatron], DLRM [@dlrm]", "transformers, recommenders", "layers or embedding rows",
      "Allreduce or all-to-all every step", "GPU cluster"],
     ["HybridSGD [@hybridsgd]", "logistic regression", "2D: features × samples", "s-step rows, averaged columns",
      "Cray supercomputer"],
     ["Proposed work", "MLP, sparse input", "2D: features (in a machine) × samples",
      "row Allreduce every step, adaptive column averages", "8 CPU cloud instances"]],
    [1.55, 0.95, 1.25, 1.75, 1.05])

# ================================================================================================== III
h1("model", "PROBLEM FORMULATION AND COST MODEL")
h2("m-problem", "Model and training")
p("{tab:notation} lists the symbols. A sample is a sparse vector x with F = 65,536 entries, about 116 of them "
  "non-zero, and a label y ∈ {0, 1}. The network computes")
eq("mlp", "ŷ = w₃ᵀ ReLU(W₂ ReLU(W₁ᵀx + b₁) + b₂) + b₃")
p("with W₁ of size F × H, W₂ of size H × H and H = 256. Training uses plain SGD on the binary cross-entropy loss "
  "with learning rate η = 0.5 and mini-batches of B = 128 rows. The first layer has F·H = 16,777,216 weights; the "
  "layers above it, which we call the upper layers, have N_{up} = H² + 3H + 1 = 66,305.")
tab("notation", "Notation",
    [["Symbol", "Meaning", "Value in the proposed work"],
     ["P = R × C", "processes = grid rows × grid columns", "up to 16"],
     ["R", "grid rows = processes in one sample team", "1 to 16"],
     ["C", "grid columns = processes in one feature team", "1 to 16; 2 by default"],
     ["F, H", "input features; hidden units", "65,536; 256"],
     ["B, η", "mini-batch rows; learning rate", "128; 0.5"],
     ["τ", "steps between two averages", "1 to 256"],
     ["d, θ", "measured drift; drift threshold", "θ = 10⁻⁵ to 10⁻²"],
     ["α, β", "message latency; seconds per byte", "{tab:link}"]],
    [0.75, 1.65, 1.05], "col")
h2("m-cost", "Communication cost of the three methods")
p("We model an Allreduce of n bytes over q processes with the α-β model [@hockney, @chan], which matches the "
  "bandwidth-optimal ring algorithm for large messages [@ring, @thakur]:")
eq("ar", "T_{AR}(q, n) = α ⌈log₂ q⌉ + 2 (q − 1)/q · n β")
p("With 4-byte numbers and N = F·H + N_{up} weights, data parallelism (DP) sends the whole gradient at every step, "
  "and local SGD on an R × 1 grid sends the whole model every τ steps:")
eq("dp", "T_{DP} = T_{AR}(P, 4N),  T_{local} = T_{AR}(P, 4N) / τ")
p("On an R × C grid, a feature team adds its partial first-layer outputs (B × H numbers) at every step, and a "
  "sample team averages its share of the first layer plus the upper layers every τ steps:")
eq("2d", "T_{2D} = T_{AR}(C, 4BH) + T_{AR}(R, 4(FH/C + N_{up})) / τ")
p("The first term of {eq:2d} does not depend on F. For our model it is 128 KB per step, against 67 MB for the DP "
  "gradient. The second term shrinks with C and, per step, with τ; at C = 2 one average moves 33.8 MB. The two "
  "terms also run over different links. When C equals the number of processes per machine, the first term uses "
  "the shared-memory values of α and β and only the second crosses the network. {sec:r-cost} compares {eq:2d} "
  "with measured times.")

# ================================================================================================== IV
h1("method", "PROPOSED METHOD")
h2("me-split", "Exact feature split of the first layer")
p("Inside a machine, PyTorch runs one matrix product on several OpenMP threads that share the parameter memory, "
  "so nothing has to be copied between them. Across machines the work has to be divided explicitly. {fig:two} "
  "shows the two basic options for our model on two machines. Under data parallelism each machine holds a full "
  "replica and sends 67 MB of gradient at every step. Under the feature split each machine holds half of the "
  "first-layer weights; both machines process the same samples and add their half results, a 128 KB message for "
  "B = 128 and H = 256.")
fig("two", "m_two_machines", "page", "Data parallelism (top) and the feature split (bottom) on two machines. Data "
    "parallelism sends the 67 MB gradient at every step; the feature split sends 128 KB of partial first-layer "
    "outputs.")
p("The feature split is exact because the first layer is a sum over features. Let x_{c} and W₁,c be the c-th "
  "block of the input and of the first-layer rows. The full pre-activation is the sum of the partial ones:")
eq("split", "u = W₁ᵀx = W₁,₁ᵀx₁ + W₁,₂ᵀx₂ + … + W₁,Cᵀx_{C}")
p("After one Allreduce every member of the feature team holds the same u and computes the same upper layers, "
  "loss and gradient ∂L/∂u. The gradient of its own block, ∂L/∂W₁,c = x_{c} (∂L/∂u)ᵀ, needs only local inputs, "
  "so the backward pass sends nothing. The first layer is an nn.EmbeddingBag that reads only the non-zero inputs "
  "of a row and returns a sparse gradient; a step therefore updates only the rows of W₁,c that the batch touches. "
  "Test T1 ({tab:tests}) found the same losses and weights as one process to within 6 × 10⁻⁷.")
h2("me-grid", "The 2D process grid and its placement")
p("As in HybridSGD, the data are cut into R × C blocks and process (r, c) owns block (r, c) ({fig:grid}). "
  "The processes of a grid row form a feature team and add their partial outputs at every step. The processes "
  "of a grid column form a sample team: each trains on its own rows, and the team averages its weights every τ "
  "steps. An R × 1 grid is local SGD and a 1 × P grid is the pure feature split. The process of rank k sits in "
  "grid row r = ⌊k/C⌋ and column c = k mod C. MPICH places consecutive ranks on the same machine, so with C equal "
  "to the processes per machine every feature team is one machine ({fig:rank}) and only the averages cross the "
  "network.")
fig("rank", "m_rank_grid", "col", "Rank-to-grid mapping for 4 machines × 2 processes (grid 4 × 2): every grid row "
    "is one machine.")
fig("grid", "m_grid2d", "page", "The R × C process grid. A grid row (feature team) shares samples, splits "
    "features and sits inside one machine; a grid column (sample team) shares features, splits samples and averages "
    "across machines.")
p("The members of a feature team must use the same mini-batch. Each process seeds its sampler with "
  "(seed + 1000 r + step), which depends on the grid row and not on the column, so the team agrees on the rows "
  "without a message. Training data are never sent: each process memory-maps its own block of the prepared data "
  "from its local disk. {fig:timeline} shows the messages of each team over the first 96 steps. Data parallelism "
  "sends 6.4 GB in that time, the feature team 12.6 MB inside the machine, and the sample team 33.8 MB per "
  "average.")
fig("timeline", "p_timeline", "page", "Messages over the first 96 training steps for the url model with C = 2. "
    "Data parallelism sends 67 MB at every step, the feature team 128 KB at every step inside a machine, and the "
    "sample team 33.8 MB per average: twelve times with τ = 8 and twice with adaptive averaging.")
h2("me-nn", "From logistic regression to a neural network")
p("{fig:paper} contrasts HybridSGD with our model. In logistic regression each process computes one partial "
  "dot product per sample; in our network it computes a partial first-layer output of H = 256 numbers per "
  "sample. The upper layers (66,305 weights, 0.27 MB) are copied on every process. Floating-point sums can differ "
  "in the last bits between members of a team, so after each average the first process of the row broadcasts "
  "its copy and the copies become bit-identical again (test T4).")
fig("paper", "m_paper_vs_ours", "page", "HybridSGD for logistic regression (left) and our grid for an MLP (right). "
    "Only the first layer is split; the upper layers are replicated in each feature team.")
h2("me-drift", "Adaptive averaging")
p("A fixed τ has to be found by trial. On our 4 × 2 grid, averaging every 8 steps needed 425 averages and sent "
  "14.4 GB between machines, while averaging too rarely lets the replicas diverge; the best interval also moves "
  "with the data, the model and the number of machines. Adaptive averaging lets the weights decide. Right after "
  "an average, each process stores a fixed random sample S of its local weights (|S| = 65,536, about 0.8 % of "
  "the 8.4 million local weights at C = 2) together with their squared norm. Every k = 4 steps it computes the "
  "relative squared distance moved since then,")
eq("drift", "d_{p} = ‖w_{S} − w_{S,last}‖² / ‖w_{S,last}‖²")
p("and one Allreduce with the MAX operation (8 bytes) gives all processes the same d = max_{p} d_{p}. The sample "
  "teams average when d exceeds a threshold θ, or when τ_{max} = 256 steps have passed since the last average "
  "({alg:train}). We take the maximum because the replica that has drifted furthest limits the quality of the "
  "average, and because MPI requires every process to enter the same collectives in the same order: a global "
  "decision keeps all teams in step without a coordinator. Early in training the weights move quickly and the "
  "rule averages often; later the moves shrink and the intervals grow ({fig:avgmethod}).")
algo("train", "2D SGD with adaptive averaging, on process (r, c)", [
    "Input: data block (r, c); grid R × C; threshold θ; check interval k; cap τ_{max}",
    "build feature team (grid row r) and sample team (grid column c) with Comm.Split",
    "initialise W₁,c from a seeded generator; upper layers identical on all processes",
    "w_{last} ← sample S of local weights; last ← 0",
    "for t = 1, 2, … do",
    "  draw B row indices with seed (s₀ + 1000 r + t)",
    "  u_{c} ← W₁,cᵀ x_{c}  (sparse EmbeddingBag)",
    "  u ← Allreduce_{SUM}(u_{c}) over the feature team   (B·H numbers)",
    "  loss, ∂L/∂u, upper-layer gradients ← local forward and backward",
    "  SGD update of W₁,c (sparse rows) and of the upper layers",
    "  if t − last ≥ τ_{max} then avg ← true",
    "  else if t mod k = 0 then",
    "    d ← Allreduce_{MAX}(‖w_{S} − w_{last}‖² / ‖w_{last}‖²) over all processes   (8 bytes)",
    "    avg ← (d > θ)",
    "  if avg then",
    "    w ← Allreduce_{SUM}(w) / R over the sample team   (W₁,c and upper layers)",
    "    Bcast upper layers from column 0 within the feature team",
    "    w_{last} ← w_{S};  last ← t",
])
fig("avgmethod", "m_averaging_method", "page", "What averaging does (left) and the adaptive averaging loop "
    "(right).")
p("Our first version computed d over all 8.4 million local weights. On the shared core each check took about "
  "75 ms, and the run needed 109.1 s instead of the 27.3 s it needs with the sample. The message stays at 8 bytes, "
  "but every check is a synchronisation point: a process that reaches it early waits for the slowest one. "
  "{sec:r-adaptive} measures that wait.")
h2("me-sstep", "Why the feature team does not use s-step SGD")
p("HybridSGD bundles *s* steps of a feature team into one message with *s*-step SGD [@casgd]. Because our "
  "first layer is linear in W₁, the same algebra applies to it: the partial outputs of the next *s* batches can be "
  "corrected for the pending updates using the products of those batches, and one larger message could replace "
  "*s* small ones. We did not build it. Inside a machine the feature-team message costs about 3.7 µs of latency, "
  "and the feature team took 2 to 7 % of the training time in our configurations with C = 2 ({fig:grid_shape}), "
  "so there is little to save. *s*-step SGD would matter for a feature team that spans machines, where the "
  "latency is 51 µs; we estimate a 10 to 15 % gain for the 1 × 8 split of {sec:r-scaling} and leave it to future "
  "work.")
h2("me-mpi", "MPI operations")
p("All messages use MPICH 5.0.2 through mpi4py 4.1.2 [@mpi4py, @mpistd]. {tab:mpi} lists every MPI call in the "
  "training code. Comm.Split by grid row creates the feature teams and by grid column the sample teams. Allreduce "
  "is used in place of Reduce because every member of a team needs the result before it can continue.")
tab("mpi", "MPI operations used by the training code",
    [["MPI call", "Between", "When", "Size"],
     ["Comm.Split", "all processes", "once", "-"],
     ["Allreduce (SUM)", "feature team", "every step", "128 KB"],
     ["Allreduce (SUM), then ÷ R", "sample team", "every average", "33.8 MB (C = 2)"],
     ["Bcast", "feature team", "after each average", "0.27 MB"],
     ["Allreduce (MAX)", "all processes", "every 4 steps (adaptive)", "8 bytes"],
     ["Allreduce (SUM)", "all processes", "every step (DP baseline)", "67 MB"],
     ["Barrier, Wtime, gather", "all processes", "start, end, timing", "small"]],
    [1.25, 0.85, 0.95, 0.7], "col")
h2("me-impl", "Implementation and measurement")
p("The implementation is about 1,100 lines of Python, split into modules for the grid, data loading, the model, "
  "a flat parameter buffer, averaging, the averaging schedules and the training loop, plus a live dashboard. The "
  "weights of a process are views into one flat buffer, so an average is a single Allreduce. Separate MPI.Wtime "
  "timers record computation, the feature-team Allreduce, averaging and the drift check. Every 200 steps the "
  "clock stops and the model is evaluated on the average of the sample-team replicas, which is computed for the "
  "evaluation and then discarded. The time to target is the training time, maximised over processes, at the "
  "first evaluation that reaches the target accuracy. The baselines share data loading, evaluation and timers. "
  "They are an MPI data-parallel version that averages a dense flat gradient with one Allreduce per step, and "
  "PyTorch DDP with the gloo backend.")

# ================================================================================================== V
h1("setup", "EXPERIMENTAL SETUP")
h2("s-cluster", "Cluster")
p("{fig:arch} shows the system. A laptop prepares the data once (parsing, feature hashing, shuffling, train and "
  "test split) and uploads it to Amazon S3. Eight instances share one public subnet in one availability zone of "
  "our virtual private cloud. A security group admits SSH from our address and all traffic between the "
  "instances, since MPICH opens random ports. Node 0 starts every job with mpirun and a hostfile of private "
  "addresses, serves a live dashboard and collects the results. We configured two nodes with a script, took a "
  "machine image of node 0 and launched six more nodes from it; each node copied the 2.1 GB dataset from S3 or "
  "from node 0 over the private network in about one minute. We chose a machine image over containers because "
  "MPI needs SSH and the host network between nodes, and a container layer would have added set-up time on "
  "8 GiB machines without making anything faster. {tab:platform} lists the hardware and software.")
fig("arch", "m_architecture", "page", "System architecture: data preparation and storage, the eight-node cluster "
    "in one subnet, and the dashboard on node 0.")
tab("platform", "Hardware and software",
    [["Item", "Value"],
     ["Instances", "8 × m7i-flex.large, ap-southeast-2 (Sydney)"],
     ["CPU", "2 vCPU = 1 physical core with hyper-threading, Intel Xeon Platinum 8488C"],
     ["Memory, disk", "8 GiB; 30 GB gp3"],
     ["Network", "up to 12.5 Gbit/s burst (advertised [@awsbw]); 0.39 Gbit/s baseline (measured)"],
     ["Processes", "2 MPI processes per instance (16 in total), 1 thread each, unless stated"],
     ["Software", "Ubuntu 24.04, Python 3.12.3, PyTorch 2.15.0 (CPU) [@pytorch], MPICH 5.0.2 (ch4), mpi4py 4.1.2"],
     ["Cost", "about 2.5 USD of instance time (0.1197 USD per instance-hour)"]],
    [0.8, 2.65], "col")
p("The account's quota of 16 vCPUs and its free plan, which allows only the .large size of this instance type, "
  "fixed the cluster at eight machines with one physical core each. With two processes per machine the two "
  "processes share that core, so we also ran one process per machine ({sec:r-scaling}).")
tab("experiments", "Experiments",
    [["Experiment", "Question", "Setting"],
     ["Method comparison", "which method reaches the target first (RQ1)", "2 machines × 2 processes"],
     ["Grid shape", "which R × C is fastest (RQ2)", "8 machines × 2 processes, τ = 8"],
     ["Placement", "feature team inside or across machines (RQ2)", "grid 8 × 2"],
     ["Averaging rules", "how often to average (RQ3)", "4 machines × 2, grid 4 × 2: fixed τ 1/8/64/256, AdaComm, "
      "post-local, adaptive θ 10⁻⁵ to 10⁻²"],
     ["One process per machine", "does the split beat one process (RQ4)", "1, 2, 4, 8 machines × 1 process"],
     ["Sample-direction scaling", "more machines or more rows (RQ4)", "grid N × 2, N = 1 to 8; ¼, ½ or all rows"],
     ["Input width, fp16", "cost per step as F grows; half-precision averages", "F = 2^{14} to 2^{20}; grid 4 × 2"],
     ["Network check", "is the network stable (RQ4)", "CloudWatch, ENA driver counters, probe"],
     ["Repeatability", "how much does wall time vary", "identical configurations run at different times"]],
    [1.25, 1.95, 2.8])
h2("s-data", "Data, model and protocol")
p("We use url [@url, @libsvm] with 2,156,517 training and 239,613 test rows, hashed to F = 2^{16} features "
  "(2^{14}, 2^{18} and 2^{20} in {sec:r-features}). The learning rate was chosen once, on one process, from "
  "{0.05, 0.1, 0.2, 0.5}; 0.5 gave the best accuracy. All runs use the same seed. Within 50,000 steps the "
  "single-process reference reached a best evaluation accuracy of 98.60 % and a final test accuracy of 98.44 %. "
  "We set the target to 99 % of the best value, 97.61 % on 20,000 held-out evaluation rows. A run stops at the "
  "target or at a time cap and then scores the full test set. AdaComm starts at τ = 64 and halves τ whenever the "
  "evaluation loss improves by less than 1 %; post-local SGD averages every step for 500 steps and every 8 steps "
  "afterwards. Adaptive averaging checks every k = 4 steps with τ_{max} = 256.")
h2("s-tests", "Correctness tests")
p("Before any cloud run, six tests on a laptop checked that the parallel versions compute the same model as one "
  "process ({tab:tests}). All six passed.")
tab("tests", "Correctness tests (relative differences after 50 steps unless stated)",
    [["Test", "Check", "Result"],
     ["T1", "feature split equals one process (url and a9a, 2 and 4 processes)", "≤ 5.9 × 10⁻⁷"],
     ["T2", "local SGD with τ = 1 equals data parallelism", "8.4 × 10⁻⁷"],
     ["T3", "2D grid with τ = 1 equals data parallelism", "2.0 × 10⁻⁶"],
     ["T4", "upper layers stay identical within a feature team", "spread 0"],
     ["T5", "θ = 0 gives τ = 1; θ = 10⁹ gives τ = τ_{max}", "exact"],
     ["T6", "PyTorch DDP equals our MPI data parallelism", "1.8 × 10⁻⁷"]],
    [0.35, 2.25, 0.85], "col")
h2("s-exp", "Experiments")
p("{tab:experiments} lists the experiments, which logged 62 runs plus a 300-second run on all eight machines. "
  "Runs that sent large volumes late in the session were slowed by the network cap described in "
  "{sec:r-network}. We identify them by a driver counter and do not use them as method results.")

# ================================================================================================== VI
h1("results", "RESULTS")
h2("r-methods", "Comparison of methods")
p("{fig:methods} compares the methods on two machines with two processes each. Both data-parallel baselines "
  "send the full 67 MB gradient at every step. At 197 ms (PyTorch DDP) and 350 ms (MPI data parallelism) per step "
  "they would need about 14 and 24 minutes for the 4,200 steps the other methods needed, so we stopped them after "
  "120 s and 60 s, at 96.6 % and 95.2 % test accuracy. Local SGD took 152 s, the 2D grid with fixed τ = 8 took "
  "67 s, the 2D grid with adaptive averaging 27.3 s and the pure feature split 19.0 s. Every method that reached "
  "the target ended at 97.4 to 97.5 % test accuracy.")
fig("methods", "p_methods", "page", "Method comparison, 2 machines × 2 processes. (a) Seconds to 97.61 % "
    "accuracy; hatched bars marked with an asterisk did not reach the target and show the time per step × 4,200 "
    "steps. (b) Milliseconds per step by part. Bars cut at 50 ms are labelled with their total. PyTorch DDP "
    "overlaps computing and communication, so its step is shown as one hatched part.")
p("The breakdown in {fig:methods}(b) explains the gap. MPI data parallelism spends 253 of its 350 ms per step "
  "sending data. Its computation is also 23 times slower than that of one process (96 ms against 4.2 ms), "
  "because averaging a flat gradient requires a dense 67 MB buffer that is zeroed, filled and applied to all "
  "16.8 million weights at every step; the other methods update only the rows of W₁ that a batch touches, at "
  "most about 14,800 of 65,536. The 2D grid with adaptive averaging needs 6.9 ms per step. On these two machines one process "
  "(17.5 s) remains the fastest, because the four processes share two physical cores; {sec:r-scaling} gives "
  "each process its own core.")
h2("r-conv", "Accuracy per step")
p("{fig:conv} plots evaluation accuracy against training step for the methods of {fig:methods}. The curves of "
  "the single process and the feature split coincide, as the exactness of {eq:split} predicts. The 2D grid and "
  "local SGD follow them closely and reach the target between step 3,600 and step 4,200, and the data-parallel "
  "curves match the others for as long as those runs lasted. Since the methods need nearly the same number of "
  "steps, the differences in time to target reported here come from the time per step.")
fig("conv", "p_convergence", "col", "Evaluation accuracy against training step, 2 machines × 2 processes. The "
    "dashed line is the target.")
p("With longer training the parallel model stays as accurate as one process. The single process reached "
  "98.44 % test accuracy after 50,000 steps (209 s). A 300-second run of the 8 × 2 grid with θ = 10⁻⁴ on all eight "
  "machines completed 34,800 steps with 170 averages, crossed the target after 32.5 s and ended at 98.57 % test "
  "accuracy (best evaluation 98.62 %). About one million of its packets exceeded the network allowance, so we "
  "report its accuracy and not its speed.")
h2("r-grid", "Effect of grid shape")
p("{fig:grid_shape} keeps 16 processes on 8 machines and τ = 8 and changes only the shape of the grid. Splitting "
  "only the samples (16 × 1, local SGD) took 247 s, with 86 % of each step spent communicating. Splitting only "
  "the features (1 × 16) took 19 s, 13 times less, and each step towards more feature split roughly halved the "
  "time. The feature-team message has B × H numbers whatever the number of features, while the averaged message "
  "is the model size divided by C; on wide data, more feature split is better, which matches the HybridSGD "
  "finding for linear models. The 1 × 16 run still spends 49 % of its 4.5 ms step in the feature team, because "
  "each process computes only one sixteenth of the first layer and the team now spans all eight machines. All "
  "five shapes average every 8 steps here, which penalises the sample-heavy shapes; {sec:r-avg} shows that "
  "averaging less often removes most of that cost.")
fig("grid_shape", "p_grid_shape", "page", "Grid shape with 16 processes on 8 machines and fixed τ = 8. (a) Seconds "
    "to 97.61 % accuracy. (b) Milliseconds per step by part. The feature team is inside one machine only for "
    "C ≤ 2.")
p("Placement changes the time as well. On the 8 × 2 grid, putting both members of each feature team on the same "
  "machine took 103.4 s, and spreading them over two machines took 117.0 s. The extra 13 % comes from the "
  "feature-team time, which rose from 4.5 s to 15.6 s while the other parts stayed the same.")
h2("r-cost", "Cost model against measurement")
p("{fig:cost} compares the measured communication per step of the five shapes with {eq:2d}. With the bandwidth "
  "of the two-machine benchmark, the model ranks the shapes correctly but predicts 3.3 to 5.0 times less time "
  "than measured. Two effects explain most of the difference. The two processes of a machine send through one "
  "network card and each sees half of its bandwidth; with that correction the model is low by a factor of 1.6 to "
  "2.0 for the four shapes that average. The remainder is waiting. A collective finishes only when its slowest "
  "member arrives, and the reduction of a 34 to 67 MB message runs on the same single core as the training. For "
  "the 1 × 16 shape the model gives 0.7 ms against 2.2 ms measured, and almost all of that time is spent waiting "
  "inside the every-step Allreduce. On shared small instances the model is reliable for ranking configurations "
  "and for the effect of C and τ, and needs a calibrated bandwidth for absolute times.")
fig("cost", "p_cost_model", "col", "Communication per step for each grid shape (16 processes, 8 machines, τ = 8): "
    "measured, and predicted by {eq:2d} with the benchmark bandwidth and with two processes sharing one network "
    "card.")
h2("r-avg", "Averaging rules")
p("{fig:avg}(a) marks every average of each rule on the 4 × 2 grid with 4 machines, and {tab:rules} gives the "
  "totals. Averaging at every step did not reach the target within 300 s and sent 61 GB. Averaging every 8 steps "
  "took 89.7 s and sent 14.4 GB, every 64 steps 29.9 s and 2.0 GB, and every 256 steps 26.2 s and 0.47 GB. "
  "AdaComm halved its interval each time the evaluation loss stalled, ended up averaging every few steps and "
  "took 94.6 s. Post-local SGD spent its warm-up averaging at every step and did not reach the target within "
  "300 s. In {fig:avg}(b) all rules climb the same curve of accuracy against bytes sent, and the rules that "
  "average rarely reach the target with 10 to 100 times less traffic.")
fig("avg", "p_averaging", "page", "Averaging rules on the 4 × 2 grid (4 machines × 2 processes). (a) Each tick "
    "is one average across machines, first 2,000 steps. (b) Evaluation accuracy against gigabytes sent by the "
    "sample teams; the dashed line is the target.")
p("† Steps completed before the 300 s cap. ‡ Three repeats of this configuration took 26.7 to 27.1 s "
  "({tab:repeat}).")
h2("r-adaptive", "Adaptive averaging in practice")
p("The logs give the step of every average ({fig:adaptive}(a)). With θ = 10⁻⁴ the rule averaged at steps 60, 88, "
  "132, 188, 268 and 384 and then every 256 steps at the cap, so the intervals grew as the weights settled. With "
  "θ = 10⁻³ the drift crossed the threshold once, at step 188, and the cap decided after that. With θ = 10⁻² it "
  "never crossed, and the run averaged at exactly the steps of fixed τ = 256. With θ = 10⁻⁵ it averaged from "
  "step 16 on, with intervals that grew slowly, and took 108 s.")
tab("rules", "Averaging rules on the 4 × 2 grid (4 machines × 2 processes)",
    [["Rule", "Seconds to target", "Steps", "Averages", "Sent between machines", "Time communicating"],
     ["fixed τ = 1", "not reached (300 s)", "1,800†", "1,800", "60.88 GB", "94 %"],
     ["post-local SGD", "not reached (300 s)", "800†", "537", "18.16 GB", "98 %"],
     ["AdaComm", "94.6", "3,600", "456", "15.42 GB", "79 %"],
     ["fixed τ = 8", "89.7", "3,400", "425", "14.37 GB", "79 %"],
     ["fixed τ = 64", "29.9", "3,800", "59", "2.00 GB", "40 %"],
     ["fixed τ = 256", "26.2", "3,800", "14", "0.47 GB", "29 %"],
     ["adaptive, θ = 10⁻⁵", "108.3", "3,800", "57", "1.93 GB", "80 %"],
     ["adaptive, θ = 10⁻⁴", "27.0", "3,800", "19", "0.64 GB", "23 %"],
     ["adaptive, θ = 10⁻³", "38.6‡", "3,800", "15", "0.51 GB", "47 %"],
     ["adaptive, θ = 10⁻²", "26.5", "3,800", "14", "0.47 GB", "23 %"]],
    [1.2, 1.15, 0.6, 0.7, 1.15, 1.05])
fig("adaptive", "p_adaptive", "page", "Adaptive averaging on the 4 × 2 grid. (a) Steps since the previous "
    "average, at each average, for four thresholds; the dotted line is the cap τ_{max} = 256. (b) Evaluation "
    "accuracy over training time against fixed intervals.")
p("In {fig:adaptive}(b) the rule with θ = 10⁻⁴ reaches the target as fast as the best fixed interval (27.0 s "
  "against 26.2 s); we found that interval only by running every τ separately. The rule replaces a step count "
  "that depends on the run with a threshold on a relative distance. On this dataset, however, most of the gain "
  "comes from averaging rarely. After the first few hundred steps the cap decides, and a fixed τ of 256 is as "
  "good for anyone who knows that value in advance. The 0.8 s gap to fixed τ = 256 is the cost of the checks: "
  "the drift Allreduce accumulated 2.9 s over the 950 checks of the run, about 3 ms each. Almost all of it is "
  "waiting for the slowest process, and part of that wait would otherwise appear at the next average. A "
  "threshold that is too small, such as 10⁻⁵, averages far too often early in training.")
h2("r-scaling", "Scaling")
p("With one process per machine, each process has a physical core to itself. In {fig:scaling}(a) the feature "
  "split reaches the target in 14.3 s on 2 machines, 13.2 s on 4 and 12.1 s on 8, against 17.5 s for one process "
  "with one thread, which are speed-ups of 1.22, 1.33 and 1.44. One process with two threads on the two "
  "hyper-threads of a core took 19.8 s, so the second thread did not help. The gain flattens because the "
  "every-step Allreduce now crosses the network: it took 15 % of the time on 2 machines and 40 % on 8. The 2D "
  "grid with adaptive averaging reached speed-ups of 1.07 on 4 machines (2 × 2) and 1.21 on 8 (2 × 4).")
fig("scaling", "p_scaling", "page", "Scaling. (a) Speed-up in time to target over one process, with one process "
    "per machine. (b) Sample direction: training rows per second and seconds to target for the N × 2 grid with "
    "θ = 10⁻³, relative to one machine. (c) Seconds to target when every team sees all rows, and when the dataset "
    "grows with the number of machines.")
p("{fig:scaling}(b) adds machines in the sample direction of the N × 2 grid. Eight machines processed 5.6 times "
  "more training rows per second than one but reached the target later (29.5 s against 22.9 s). The target is "
  "reached after about a quarter of one pass over the data, roughly 4,000 of the 16,848 steps in an epoch, so "
  "more rows per step barely reduce the number of steps (from 4,200 to 3,800) while each step slows as the "
  "averages cross more machines. In {fig:scaling}(c), a quarter, half or all of the rows gave about the same time "
  "(24 to 28 s). On this dataset the sample direction adds capacity; the shorter times came from the feature "
  "direction and from averaging rarely.")
h2("r-features", "Input width and half-precision averaging")
p("The number of input features F is the hashed width of each row. {fig:fp16}(a) compares the time per step of "
  "data parallelism and the 2D grid on four machines: the 2D grid was 8.5 times faster per step with 16,384 "
  "features and 17.7 times faster with 65,536. With 262,144 features data parallelism did not complete a single "
  "step in 9 minutes, because its gradient grows to 268 MB. {fig:fp16}(b) gives the reason from {eq:dp} and "
  "{eq:2d}: data parallelism sends the whole gradient at every step, while the 2D grid sends 128 KB per step plus "
  "half of W₁ every 8 steps, about 16 times less. The 2D runs with 2^{18} and 2^{20} features fell into the capped "
  "period of {sec:r-network}, so their times cannot be compared. This test measured cost per step; the runs "
  "stopped at different step counts, so their final accuracies are not comparable either.")
fig("fp16", "p_features_fp16", "page", "(a) Milliseconds per step against input features, data parallelism (8 × 1) "
    "and the 2D grid (4 × 2, τ = 8), 4 machines. (b) Megabytes sent per step from {eq:dp} and {eq:2d}. "
    "(c) Evaluation accuracy per step with fp32 and fp16 averaging (grid 4 × 2, τ = 8). (d) Megabytes per "
    "average, per process.")
p("For half-precision averaging, each process converts its share of the weights to 16-bit floats before the "
  "sample-team Allreduce, a custom MPI operation adds the 16-bit values, and the result is converted back; "
  "training itself stays in 32 bits. Accuracy per step is the same as with 32-bit averages ({fig:fp16}(c)), and "
  "each average sends half the bytes, 16.9 MB instead of 33.8 MB ({fig:fp16}(d)). Both fp16 runs fell into the "
  "capped period, so the only fair comparison is a pair measured on the same capped network: 205 ms per step "
  "with fp32 against 156 ms with fp16, 24 % faster. We could not measure a clean time to target for fp16.")
h2("r-network", "Network limit of burstable instances")
p("The m7i-flex instances are advertised with up to 12.5 Gbit/s [@awsbw], a burst rate. {fig:net} shows the "
  "outgoing traffic of all eight nodes from CloudWatch. Until 18:30 they sent 1.5 to 4.3 Gbit/s; from 18:35 every "
  "node stayed at about 0.39 Gbit/s. The ENA driver counter bw_out_allowance_exceeded, which counts packets "
  "delayed or dropped because the instance exceeded its allowance, reached 4.6 to 19.2 million on seven of the "
  "eight nodes, and the same fixed-τ-8 configuration slowed from 26.4 to 205 ms per step. The allowance refilled "
  "after about four minutes idle, when a probe measured 5.1 to 5.3 Gbit/s again, but a run that sends 14 GB "
  "empties it within one to two minutes. From then on we read the counter before and after every run and "
  "treated a rise of more than about 10⁵ packets as throttled. Runs with light traffic, such as adaptive "
  "averaging, stayed under the allowance and kept their speed.")
fig("net", "p_network", "col", "Outgoing traffic per node from CloudWatch (5-minute averages) on the day of the "
    "experiments. After sustained traffic every node falls to the 0.39 Gbit/s baseline.")
h2("r-repeat", "Repeatability")
p("Every configuration used one seed, so repeats take the same number of steps to the target and differ only in "
  "wall time. Several configurations ran more than once, at different times and as parts of different "
  "experiments ({tab:repeat}). Their repeats agreed within 1 to 16 %, with one exception: the adaptive run with "
  "θ = 10⁻³ in {tab:rules} took 38.6 s, with three times the averaging time of its three repeats (26.7 to "
  "27.1 s), while the other half of the cluster ran the heavy input-width experiments. Differences of a few "
  "percent between single runs should therefore be read with care. The factors of 2 to 13 between methods and "
  "between grid shapes lie far outside this spread.")
tab("repeat", "Repeated runs of identical configurations (same seed, so identical steps to target)",
    [["Configuration", "Steps", "Seconds to target, each run", "Spread"],
     ["grid 4 × 2, 4 machines, adaptive θ = 10⁻³", "3,800", "38.6, 27.1, 27.0, 26.7", "1.7 % without the outlier"],
     ["grid 2 × 2, 2 machines, adaptive θ = 10⁻³", "4,200", "27.3, 23.8, 27.6", "16 %"],
     ["grid 1 × 2, 1 machine, adaptive θ = 10⁻³", "4,200", "22.9, 24.0", "4.6 %"],
     ["grid 4 × 2, 4 machines, fixed τ = 8", "3,400", "89.7, 78.2, 77.9", "15 %"],
     ["identical schedules: fixed τ = 256 and θ = 10⁻² (never fired)", "3,800", "26.2, 26.5", "1.3 %"]],
    [2.35, 0.5, 1.6, 1.45])

# ================================================================================================== VII
h1("discussion", "DISCUSSION")
h2("d-when", "When the 2D grid helps")
p("For wide, sparse models on CPU clusters, the measurements support four recommendations. Split the wide layer "
  "by features before splitting by samples: the feature-team message depends on B × H and not on F, so its "
  "advantage grows with the input width ({fig:fp16}). Keep the team that communicates at every step inside one "
  "machine by setting C to the number of processes per machine, which was 12 % faster here and should matter "
  "more on slower networks. Average rarely and let the run decide when; a relative drift threshold of 10⁻⁴ with "
  "a cap matched the best fixed interval, and a wrong threshold shows up plainly in the log of averaging steps. "
  "Add machines in the sample direction only when the target needs many passes over the data. Here it was "
  "reached within a quarter of an epoch, so more samples per step raised throughput without shortening the time "
  "to target.")
p("Two assumptions limit these recommendations. Only the first layer is split, which suits models whose weights "
  "sit in one wide input layer, such as URL or click-through models with sparse inputs and the embedding tables "
  "of recommenders [@dlrm]. A deep model with many layers of similar size would need the feature split in every "
  "layer, as in tensor parallelism [@megatron], and its every-step messages would multiply. The batch is also "
  "small: the feature-team message grows with B, so very large batches shift the balance back towards the "
  "sample direction [@gholami].")
h2("d-threats", "Threats to validity")
p("Following the reporting advice of Hoefler and Belli [@hoefler], we state the limits of the evidence. *Seeds.* "
  "Every configuration used one seed. The runs are deterministic, so repeats differ only in wall time "
  "({tab:repeat}); the spread of steps to target across seeds was not measured. With an evaluation every 200 "
  "steps, the time to target is resolved to about 1 to 1.5 s. *Hardware.* Each instance has one physical core, so "
  "two processes per machine compete for it, and small instances magnify synchronisation waits. *Network.* The "
  "burstable network capped heavy runs. Excluding runs with a rising driver counter removes the fp16, batch-size "
  "and model-width comparisons from the clean evidence, and the eight-machine long run was slightly affected. "
  "*Data.* We used one dataset. HybridSGD found the 2D grid slower than federated averaging on dense data, "
  "which we did not test. *Baselines.* The data-parallel baselines were stopped at a time cap, and their times to "
  "target are extrapolated from the measured time per step; their accuracy per step matched the other methods "
  "while they ran ({fig:conv}). *Timing.* Evaluation is excluded from the training clock for every method.")

# ================================================================================================== VIII
h1("conclusion", "CONCLUSION")
p("We applied the two-dimensional process grid of HybridSGD to a wide MLP and ran it with PyTorch and MPI on an "
  "eight-node CPU cluster on Amazon EC2. Splitting only the wide first layer by features and adding the partial "
  "outputs with one Allreduce per step gives exactly the model of a single process, with 128 KB of traffic per "
  "step instead of the 67 MB of a data-parallel step.")
p("For RQ1, on two machines the 2D grid with adaptive averaging reached the target 5.6 times sooner than local "
  "SGD (27.3 s against 152 s) and the feature split 8 times sooner (19.0 s), while data parallelism would have "
  "needed about 14 to 24 minutes; all methods that finished ended at the same test accuracy, and a long run on eight machines ended at 98.57 % "
  "against 98.44 % for one process. For RQ2, each move from 16 × 1 towards 1 × 16 was faster, "
  "with a factor of 13 between the ends; keeping each feature team inside a machine saved 12 %; and the α-β "
  "model ranked the shapes correctly while under-predicting absolute times on shared instances. For RQ3, "
  "adaptive averaging with θ = 10⁻⁴ matched the best fixed interval (27.0 s against 26.2 s) with 19 averages and "
  "0.64 GB, against 425 averages and 14.4 GB at τ = 8, without a search over τ. For RQ4, the feature split "
  "with one process per machine beat one process by 1.44 times on eight machines; scaling stopped at the "
  "network cost of the every-step Allreduce, the sample direction added throughput without shortening the time "
  "to target, and the burstable network capped sustained traffic at 0.39 Gbit/s.")
p("Future work should repeat the runs with several seeds on instances with more cores and a steady network, test "
  "datasets that need many passes as well as dense data, add *s*-step SGD for feature teams that span machines, "
  "split the hidden units as a third grid dimension, and combine the grid with gradient compression.")

# ================================================================================================== references
REFS = {
    "bottou": 'L. Bottou, F. E. Curtis, and J. Nocedal, "Optimization methods for large-scale machine learning," '
              '*SIAM Rev.*, vol. 60, no. 2, pp. 223–311, 2018.',
    "survey": 'T. Ben-Nun and T. Hoefler, "Demystifying parallel and distributed deep learning: An in-depth '
              'concurrency analysis," *ACM Comput. Surv.*, vol. 52, no. 4, pp. 65:1–65:43, 2019.',
    "distbelief": 'J. Dean et al., "Large scale distributed deep networks," in *Proc. Adv. Neural Inf. Process. '
                  'Syst. (NeurIPS)*, 2012, pp. 1223–1231.',
    "goyal": 'P. Goyal et al., "Accurate, large minibatch SGD: Training ImageNet in 1 hour," arXiv:1706.02677, 2017.',
    "ddp": 'S. Li et al., "PyTorch distributed: Experiences on accelerating data parallel training," *Proc. VLDB '
           'Endowment*, vol. 13, no. 12, pp. 3005–3018, 2020.',
    "horovod": 'A. Sergeev and M. Del Balso, "Horovod: Fast and easy distributed deep learning in TensorFlow," '
               'arXiv:1802.05799, 2018.',
    "url": 'J. Ma, L. K. Saul, S. Savage, and G. M. Voelker, "Identifying suspicious URLs: An application of '
           'large-scale online learning," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2009, pp. 681–688.',
    "hashing": 'K. Weinberger, A. Dasgupta, J. Langford, A. Smola, and J. Attenberg, "Feature hashing for large '
               'scale multitask learning," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2009, pp. 1113–1120.',
    "hybridsgd": 'A. Devarakonda and R. Kannan, "Communication-efficient, 2D parallel stochastic gradient descent for '
                 'distributed-memory optimization," arXiv:2501.07526, 2025.',
    "hybridsgd-code": 'A. Devarakonda, "HybridSGD," Zenodo, May 28, 2026. doi: 10.5281/zenodo.20431330.',
    "adacomm": 'J. Wang and G. Joshi, "Adaptive communication strategies to achieve the best error-runtime '
               'trade-off in local-update SGD," in *Proc. SysML Conf.*, 2019.',
    "postlocal": 'T. Lin, S. U. Stich, K. K. Patel, and M. Jaggi, "Don\'t use large mini-batches, use local SGD," '
                 'in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2020.',
    "paramserver": 'M. Li et al., "Scaling distributed machine learning with the parameter server," in *Proc. '
                   'USENIX Symp. Operating Syst. Design Implement. (OSDI)*, 2014, pp. 583–598.',
    "hogwild": 'B. Recht, C. Ré, S. Wright, and F. Niu, "Hogwild!: A lock-free approach to parallelizing stochastic '
               'gradient descent," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2011, pp. 693–701.',
    "onebit": 'F. Seide, H. Fu, J. Droppo, G. Li, and D. Yu, "1-bit stochastic gradient descent and its application '
              'to data-parallel distributed training of speech DNNs," in *Proc. Interspeech*, 2014, pp. 1058–1062.',
    "qsgd": 'D. Alistarh, D. Grubic, J. Li, R. Tomioka, and M. Vojnovic, "QSGD: Communication-efficient SGD via '
            'gradient quantization and encoding," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, '
            'pp. 1709–1720.',
    "dgc": 'Y. Lin, S. Han, H. Mao, Y. Wang, and W. J. Dally, "Deep gradient compression: Reducing the communication '
           'bandwidth for distributed training," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2018.',
    "powersgd": 'T. Vogels, S. P. Karimireddy, and M. Jaggi, "PowerSGD: Practical low-rank gradient compression for '
                'distributed optimization," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019.',
    "mixed": 'P. Micikevicius et al., "Mixed precision training," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, '
             '2018.',
    "krizhevsky": 'A. Krizhevsky, "One weird trick for parallelizing convolutional neural networks," '
                  'arXiv:1404.5997, 2014.',
    "megatron": 'M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, and B. Catanzaro, "Megatron-LM: '
                'Training multi-billion parameter language models using model parallelism," arXiv:1909.08053, 2019.',
    "meshtf": 'N. Shazeer et al., "Mesh-TensorFlow: Deep learning for supercomputers," in *Proc. Adv. Neural Inf. '
              'Process. Syst. (NeurIPS)*, 2018.',
    "gholami": 'A. Gholami, A. Azad, P. Jin, K. Keutzer, and A. Buluç, "Integrated model, batch, and domain '
               'parallelism in training neural networks," in *Proc. ACM Symp. Parallelism Algorithms Archit. '
               '(SPAA)*, 2018, pp. 77–86.',
    "dlrm": 'M. Naumov et al., "Deep learning recommendation model for personalization and recommendation systems," '
            'arXiv:1906.00091, 2019.',
    "fedavg": 'H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, "Communication-efficient learning '
              'of deep networks from decentralized data," in *Proc. Int. Conf. Artif. Intell. Statist. (AISTATS)*, '
              '2017, pp. 1273–1282.',
    "stich": 'S. U. Stich, "Local SGD converges fast and communicates little," in *Proc. Int. Conf. Learn. '
             'Represent. (ICLR)*, 2019.',
    "yu": 'H. Yu, S. Yang, and S. Zhu, "Parallel restarted SGD with faster convergence and less communication: '
          'Demystifying why model averaging works for deep learning," in *Proc. AAAI Conf. Artif. Intell.*, 2019, '
          'pp. 5693–5700.',
    "coopsgd": 'J. Wang and G. Joshi, "Cooperative SGD: A unified framework for the design and analysis of '
               'local-update SGD algorithms," *J. Mach. Learn. Res.*, vol. 22, no. 213, pp. 1–50, 2021.',
    "woodworth": 'B. Woodworth et al., "Is local SGD better than minibatch SGD?" in *Proc. Int. Conf. Mach. Learn. '
                 '(ICML)*, 2020, pp. 10334–10343.',
    "kamp": 'M. Kamp et al., "Efficient decentralized deep learning by dynamic model averaging," in *Proc. Eur. '
            'Conf. Mach. Learn. Knowl. Discovery Databases (ECML PKDD)*, 2018, pp. 393–409.',
    "lag": 'T. Chen, G. B. Giannakis, T. Sun, and W. Yin, "LAG: Lazily aggregated gradient for '
           'communication-efficient distributed learning," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, '
           '2018.',
    "casgd": 'A. Devarakonda and J. Demmel, "Avoiding communication in logistic regression," in *Proc. IEEE Int. '
             'Conf. High Perform. Comput., Data, Analytics (HiPC)*, 2020.',
    "cocoa": 'M. Jaggi et al., "Communication-efficient distributed dual coordinate ascent," in *Proc. Adv. Neural '
             'Inf. Process. Syst. (NeurIPS)*, 2014, pp. 3068–3076.',
    "hydra": 'P. Richtárik and M. Takáč, "Distributed coordinate descent method for learning with big data," '
             '*J. Mach. Learn. Res.*, vol. 17, no. 75, pp. 1–25, 2016.',
    "thakur": 'R. Thakur, R. Rabenseifner, and W. Gropp, "Optimization of collective communication operations in '
              'MPICH," *Int. J. High Perform. Comput. Appl.*, vol. 19, no. 1, pp. 49–66, 2005.',
    "ring": 'P. Patarasuk and X. Yuan, "Bandwidth optimal all-reduce algorithms for clusters of workstations," '
            '*J. Parallel Distrib. Comput.*, vol. 69, no. 2, pp. 117–124, 2009.',
    "hockney": 'R. W. Hockney, "The communication challenge for MPP: Intel Paragon and Meiko CS-2," *Parallel '
               'Comput.*, vol. 20, no. 3, pp. 389–398, 1994.',
    "chan": 'E. Chan, M. Heimlich, A. Purkayastha, and R. van de Geijn, "Collective communication: Theory, practice, '
            'and experience," *Concurrency Comput., Pract. Exper.*, vol. 19, no. 13, pp. 1749–1783, 2007.',
    "libsvm": 'C.-C. Chang and C.-J. Lin, "LIBSVM: A library for support vector machines," *ACM Trans. Intell. '
              'Syst. Technol.*, vol. 2, no. 3, pp. 27:1–27:27, 2011.',
    "jackson": 'K. R. Jackson et al., "Performance analysis of high performance computing applications on the Amazon '
               'Web Services cloud," in *Proc. IEEE Int. Conf. Cloud Comput. Technol. Sci. (CloudCom)*, 2010, '
               'pp. 159–168.',
    "mpi4py": 'L. Dalcin and Y.-L. L. Fang, "mpi4py: Status update after 12 years of development," *Comput. Sci. '
              'Eng.*, vol. 23, no. 4, pp. 47–54, 2021.',
    "mpistd": 'Message Passing Interface Forum, "MPI: A message-passing interface standard, version 4.0," 2021.',
    "awsbw": 'Amazon Web Services, "Amazon EC2 instance network bandwidth," AWS documentation. [Online]. Available: '
             'https://docs.aws.amazon.com/ec2/latest/userguide/ec2-instance-network-bandwidth.html',
    "pytorch": 'A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Proc. '
               'Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019, pp. 8024–8035.',
    "hoefler": 'T. Hoefler and R. Belli, "Scientific benchmarking of parallel computing systems: Twelve ways to tell '
               'the masses when reporting performance results," in *Proc. Int. Conf. High Perform. Comput., Netw., '
               'Storage Anal. (SC)*, 2015, pp. 73:1–73:12.',
}
