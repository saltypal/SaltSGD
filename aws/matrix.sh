#!/usr/bin/env bash
# The A0..A12 experiment matrices from PLAN-FINAL.md section 6.4. Sourced by run_aws.sh.
#
# Grid convention (plan 3.1): P = R x C. The feature team (row_comm, C ranks) must sit inside one node,
# so the default 2D shape is R = nodes, C = ppn. ddp/local/torchddp use R = P, C = 1; fsplit uses R = 1, C = P.
#
# run_aws.sh sets before calling a matrix:  NODES (hosts in the hostfile)  CORES (ranks per node in it)
#                                           HOST_TYPE  PRICE  and the arrays below are filled by add_job.

J_NAME=(); J_OUT=(); J_P=(); J_PPN=(); J_THREADS=(); J_MAXT=(); J_CMD=()
STOP_FLAG="--stop-at-target"
PPN_FLAG_OVERRIDE=""        # A10 sets this to 1 to scatter ranks round-robin over the nodes

# ---- building blocks --------------------------------------------------------------------
# add_job NAME P PPN THREADS MAXTIME "<script.py and its args, without --out>"
# Output path: results/aws/<MATRIX>/<name without the ID prefix>.json ; bench runs: results/aws/bench_<tag>.json
out_path() {
  case "$1" in
    bench_*) echo "results/aws/$1.json" ;;
    *)       echo "results/aws/$MATRIX/${1#"${MATRIX}"_}.json" ;;
  esac
}

add_job() {
  J_NAME+=("$1"); J_OUT+=("$(out_path "$1")"); J_P+=("$2"); J_PPN+=("${PPN_FLAG_OVERRIDE:-$3}"); J_THREADS+=("$4"); J_MAXT+=("$5"); J_CMD+=("$6")
}

data_flags() {
  case "$1" in
    url_k*) echo "--hidden 256 --batch 128 --lr $LR_URL --tau 8" ;;
    higgs)  echo "--hidden 512 --batch 256 --frac 0.2 --lr $LR_HIGGS --tau 8" ;;
    *) die "unknown dataset $1" ;;
  esac
}

# salt_job NAME NODES PPN THREADS DATA MODE R C [extra salt.py flags; later flags win]
salt_job() {
  local name=$1 nodes=$2 ppn=$3 thr=$4 data=$5 mode=$6 R=$7 C=$8; shift 8
  local P=$((nodes * ppn))
  ((R * C == P)) || die "$name: grid ${R}x${C} does not match P=$P"
  add_job "$name" "$P" "$ppn" "$thr" "$MAX_TIME" \
    "salt.py --data $data --mode $mode --grid $R,$C $(data_flags "$data") --threads $thr $STOP_FLAG \
--max-time $MAX_TIME --host-type $HOST_TYPE --price-per-node-hour $PRICE \
--live-dir results/live --run-name $name $*"
}

# One job per method, on NODES x PPN ranks. Names: <prefix>_<method>
job_serial()   { salt_job "$1_serial"   1 1 1 "$2" serial 1 1 "${@:3}"; }
job_ddp()      { local P=$((NODES * $3)); salt_job "$1_ddp"      "$NODES" "$3" "$4" "$2" ddp      "$P" 1 "${@:5}" --max-time "${DDP_TIME:-120}"; }   # DDP sends the full gradient every step: shorter cap
job_torchddp() { local P=$((NODES * $3)); salt_job "$1_torchddp" "$NODES" "$3" "$4" "$2" torchddp "$P" 1 "${@:5}" --max-time "${DDP_TIME:-120}"; }
job_local()    { local P=$((NODES * $3)); salt_job "$1_local"    "$NODES" "$3" "$4" "$2" local    "$P" 1 "${@:5}"; }
job_fsplit()   { local P=$((NODES * $3)); salt_job "$1_fsplit"   "$NODES" "$3" "$4" "$2" fsplit   1 "$P" "${@:5}"; }
job_2d()       { salt_job "$1_2d" "$NODES" "$3" "$4" "$2" 2d "$NODES" "$3" "${@:5}"; }
# (arguments of job_*: PREFIX DATA PPN THREADS [extra flags])  -> all use the FULL node count NODES

# smaller node counts: nodes N, ppn PPN
salt_at() { # NAME NODES PPN DATA MODE [extra]   (R,C chosen by mode)
  local name=$1 n=$2 ppn=$3 data=$4 mode=$5; shift 5
  local P=$((n * ppn)) R C
  case "$mode" in
    2d)            R=$n; C=$ppn ;;
    ddp|torchddp|local) R=$P; C=1 ;;
    fsplit)        R=1; C=$P ;;
    *) die "salt_at: mode $mode" ;;
  esac
  salt_job "$name" "$n" "$ppn" 1 "$data" "$mode" "$R" "$C" "$@"
}

# ---- helpers over the available nodes ------------------------------------------------------
node_counts()  { local n=1; while ((n <= NODES)); do echo "$n"; n=$((n * 2)); done; }
ppn_list()     { ((CORES > 1)) && echo "1 $CORES" || echo 1; }
divisors_of()  { local p=$1 d; for ((d = 1; d <= p; d++)); do ((p % d == 0)) && echo "$d"; done; }

# =============================================================================================
# A0  does MPI work; how fast is the network?   (needs >= 2 nodes)
matrix_A0() {
  add_job bench_intra "$CORES" "$CORES" 1 600 "bench_mpi.py --tag intra"      # one node: shared memory
  add_job bench_inter 2        1        1 600 "bench_mpi.py --tag inter"      # two nodes: TCP
  add_job bench_2node "$((2 * CORES))" "$CORES" 1 900 "bench_mpi.py --tag 2node"   # spans 2 nodes: intra + inter fits (fig 9)
  ((NODES > 2)) && add_job bench_all "$((NODES * CORES))" "$CORES" 1 900 "bench_mpi.py --tag all"
  return 0
}

# A1  serial references + final targets (15 min each). Run url and higgs on two node groups:
#     ./run_aws.sh A1 state/hosts_a --only url      and      ./run_aws.sh A1 state/hosts_b --only higgs
matrix_A1() {
  local MAX_TIME=${A1_TIME:-300} STOP_FLAG=""          # laptop L1 plateaued well inside 300 s
  salt_job A1_serial_url_k16 1 1 1 url_k16 serial 1 1
  salt_job A1_serial_higgs   1 1 1 higgs   serial 1 1
}

# A2  headline: which method reaches the target fastest? url_k16, all nodes, 3 seeds
matrix_A2() {
  local seed p
  for seed in 0 1 2; do
    p="A2_s$seed"; local s="--seed $seed"
    job_serial   "$p" url_k16 $s
    job_torchddp "$p" url_k16 "$CORES" 1 $s
    job_ddp      "$p" url_k16 "$CORES" 1 $s
    job_local    "$p" url_k16 "$CORES" 1 $s
    job_fsplit   "$p" url_k16 "$CORES" 1 $s
    job_2d       "$p" url_k16 "$CORES" 1 $s
    salt_job "${p}_2d_drift" "$NODES" "$CORES" 1 url_k16 2d "$NODES" "$CORES" $s --avg drift --drift 1e-3
  done
}

# A3  strong node scaling: nodes 1,2,4,.. x ppn 1,CORES; ddp, torchddp, 2d; url_k16 + higgs
matrix_A3() {
  local data n ppn
  for data in url_k16 higgs; do
    for n in $(node_counts); do
      for ppn in $(ppn_list); do
        ((n * ppn == 1)) && continue                               # P=1 is the serial run (A1/A2)
        salt_at "A3_${data}_ddp_n${n}p${ppn}"      "$n" "$ppn" "$data" ddp
        salt_at "A3_${data}_torchddp_n${n}p${ppn}" "$n" "$ppn" "$data" torchddp
        ((ppn > 1)) && salt_at "A3_${data}_2d_n${n}p${ppn}" "$n" "$ppn" "$data" 2d
      done
    done
  done
}

# A4  grid shape at the largest P: every R x C with R*C = P
matrix_A4() {
  local P=$((NODES * CORES)) C R
  for C in $(divisors_of "$P"); do
    R=$((P / C))
    salt_job "A4_url_k16_2d_${R}x${C}" "$NODES" "$CORES" 1 url_k16 2d "$R" "$C"
  done
}

# A5  averaging schedules on the best 2D shape (own contribution: drift)
matrix_A5() {
  local t d
  for t in ${A5_TAUS:-1 4 8 16 64}; do job_2d "A5_fixed_tau$t" url_k16 "$CORES" 1 --avg fixed --tau "$t"; done
  job_2d A5_adacomm   url_k16 "$CORES" 1 --avg adacomm
  job_2d A5_postlocal url_k16 "$CORES" 1 --avg postlocal
  for d in 1e-4 1e-3 1e-2; do job_2d "A5_drift_$d" url_k16 "$CORES" 1 --avg drift --drift "$d"; done
}

# A6  column scaling: url k = 14,16,18,20 on ddp vs 2d (C=2) vs 2d (C=ppn).  k=20 skips ddp (1 GB W1 per copy).
matrix_A6() {
  local k c P=$((NODES * CORES)) seen
  for k in 14 16 18 20; do
    ((k < 20)) && job_ddp "A6_k$k" "url_k$k" "$CORES" 1
    seen=" "
    for c in 2 "$CORES"; do
      [[ "$seen" == *" $c "* ]] && continue; seen+="$c "
      ((P % c == 0)) || continue
      salt_job "A6_k${k}_2d_C$c" "$NODES" "$CORES" 1 "url_k$k" 2d "$((P / c))" "$c"
    done
  done
}

# A7  dataset scaling on HIGGS: strong (frac 1.0) and weak (frac proportional to nodes)
matrix_A7() {
  local n frac
  for n in $(node_counts); do
    frac=$(awk -v n="$n" -v N="$NODES" 'BEGIN{printf "%.4g", n/N}')
    salt_at "A7_strong_ddp_n$n" "$n" "$CORES" higgs ddp --frac 1.0
    salt_at "A7_weak_ddp_n$n"   "$n" "$CORES" higgs ddp --frac "$frac"
  done
  salt_at "A7_strong_2d_n$NODES" "$NODES" "$CORES" higgs 2d --frac 1.0
}

# A8  MPI + OpenMP: processes x threads per node with the cores fixed
matrix_A8() {
  local ppn data
  for data in url_k16 higgs; do
    for ppn in $(divisors_of "$CORES"); do
      salt_job "A8_${data}_ppn${ppn}_thr$((CORES / ppn))" "$NODES" "$ppn" "$((CORES / ppn))" "$data" 2d "$NODES" "$ppn"
    done
  done
}

# A9  width: url H=128/256/512, higgs H=512/1024/2048, ddp vs 2d
matrix_A9() {
  local h
  for h in 128 256 512;   do job_ddp "A9_url_h$h" url_k16 "$CORES" 1 --hidden "$h"; job_2d "A9_url_h$h" url_k16 "$CORES" 1 --hidden "$h"; done
  for h in 512 1024 2048; do job_ddp "A9_higgs_h$h" higgs "$CORES" 1 --hidden "$h"; job_2d "A9_higgs_h$h" higgs "$CORES" 1 --hidden "$h"; done
}

# A10 placement: feature team inside one node (block ranks) vs split across nodes (round-robin ranks)
matrix_A10() {
  salt_job A10_inside_node "$NODES" "$CORES" 1 url_k16 2d "$NODES" "$CORES"
  local PPN_FLAG_OVERRIDE=1                                          # mpirun -ppn 1 wraps ranks around the hosts
  salt_job A10_scattered   "$NODES" "$CORES" 1 url_k16 2d "$NODES" "$CORES"
}

# A11 fp16 averaging on/off
matrix_A11() {
  job_2d A11_fp32 url_k16 "$CORES" 1
  job_2d A11_fp16 url_k16 "$CORES" 1 --fp16-avg
}

# A12 batch size (cut first)
matrix_A12() {
  local b
  for b in 32 128 512; do job_2d "A12_batch$b" url_k16 "$CORES" 1 --batch "$b"; done
}

# S   speed: one process per machine, so every process has a whole physical core
#     (an m7i-flex.large has 1 core + its hyper-thread; two processes on one node share that core).
#     serial with 2 threads = the fair one-machine baseline; feature split and 2D + adaptive tau across machines.
matrix_S() {
  local n
  salt_job S_serial_thr2 1 1 2 url_k16 serial 1 1
  for n in $(node_counts); do
    ((n == 1)) && continue
    salt_job "S_fsplit_n$n" "$n" 1 1 url_k16 fsplit 1 "$n"
    ((n >= 4)) && salt_job "S_2d_drift_n${n}" "$n" 1 1 url_k16 2d 2 "$((n / 2))" --avg drift --drift 1e-3
  done
  return 0
}

# ---- re-runs after the 18:35 network throttling (new names, so the throttled JSONs stay for the report) ----
# Heavy runs get a short cap: on these datasets there is no target, the measure is time per step.
matrix_A11r() {
  job_2d A11r_fp32 url_k16 "$CORES" 1
  job_2d A11r_fp16 url_k16 "$CORES" 1 --fp16-avg
}
matrix_A12r() {
  local b
  for b in 32 128 512; do job_2d "A12r_batch$b" url_k16 "$CORES" 1 --batch "$b"; done
}
matrix_A6r() {
  local MAX_TIME=${A6R_TIME:-60}
  job_2d  A6r_k18 url_k18 "$CORES" 1
  job_2d  A6r_k20 url_k20 "$CORES" 1
  job_ddp A6r_k18 url_k18 "$CORES" 1
}
# A9r model width on url (hidden 128/256/512): DDP vs 2D
matrix_A9r() {
  local h
  for h in 128 256 512; do job_2d "A9r_h$h" url_k16 "$CORES" 1 --hidden "$h"; done
  for h in 128 256 512; do job_ddp "A9r_h$h" url_k16 "$CORES" 1 --hidden "$h"; done
}
# A7r dataset size on url with our method (2D + drift): strong = all rows, weak = rows grow with the nodes
matrix_A7r() {
  local n frac
  for n in $(node_counts); do
    frac=$(awk -v n="$n" -v N="$NODES" 'BEGIN{printf "%.4g", n/N}')
    salt_at "A7r_strong_n$n" "$n" "$CORES" url_k16 2d --avg drift --frac 1.0
    salt_at "A7r_weak_n$n"   "$n" "$CORES" url_k16 2d --avg drift --frac "$frac"
  done
}
# A5b control for the drift rule: drift 1e-2 never fired (it averaged only at the 256-step cap), so compare with
#     fixed tau 256 (the cap alone) and a lower threshold 1e-5 (fires more often early on)
matrix_A5b() {
  job_2d A5b_fixed_tau256 url_k16 "$CORES" 1 --avg fixed --tau 256
  job_2d A5b_drift_1e-5   url_k16 "$CORES" 1 --avg drift --drift 1e-5
}

# A3r machine scaling on url: 2D + drift vs DDP, 1..NODES machines, ppn = CORES (up to 16 processes)
matrix_A3r() {
  local n
  for n in $(node_counts); do salt_at "A3r_2d_drift_n$n" "$n" "$CORES" url_k16 2d --avg drift; done
  for n in $(node_counts); do ((n > 1)) && salt_at "A3r_ddp_n$n" "$n" "$CORES" url_k16 ddp --max-time "${DDP_TIME:-45}"; done
  return 0
}

# DEMO  one live 2D run on every node (for the presentation; a new name each time, so it always runs)
matrix_DEMO() {
  local MAX_TIME=${DEMO_TIME:-120}      # stops at the 97.61 % target (about 30 s), or at this cap
  local STOP_FLAG=$STOP_FLAG
  [[ ${DEMO_FULL:-0} == 1 ]] && STOP_FLAG=""    # DEMO_FULL=1: keep training until the cap (a long, big run)
  salt_job "DEMO_2d_$(date +%H%M%S)" "$NODES" "$CORES" 1 url_k16 2d "$NODES" "$CORES" --avg drift --drift "${DEMO_DRIFT:-1e-4}"
}
