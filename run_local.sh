#!/usr/bin/env bash
# run_local.sh: the laptop matrix (PLAN-FINAL.md section 6.3). Resumable: runs whose JSON exists are skipped.
#
#   ./run_local.sh            # L1, L2, L3
#   ./run_local.sh L1         # one part
#
# L0 (tests) is separate: .venv/bin/python tests_salt.py
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
MPIRUN=.venv/bin/mpirun
OUT=results/local
TARGETS=$OUT/targets.json            # provisional laptop target (AWS uses results/targets.json)
L1_TIME=180
L3_TIME=120
URL=(--data url_k16 --hidden 256 --batch 128)

log() { echo "[run_local $(date +%H:%M:%S)] $*"; }

# run_one <json path> <processes> <threads> <salt.py flags...>
run_one() {
  local out=$1 np=$2 threads=$3; shift 3
  if [[ -f $out ]]; then log "skip $out"; return; fi
  mkdir -p "$(dirname "$out")" $OUT/logs
  log "run  $out  (np=$np threads=$threads)"
  OMP_NUM_THREADS=$threads $MPIRUN -n "$np" $PY salt.py "$@" --threads "$threads" --out "$out" \
    > "$OUT/logs/$(basename "$out" .json).log" 2>&1
}

best_lr() {   # the lr of the L1 run with the best final eval accuracy
  $PY - <<'EOF'
import json, glob
runs = [json.load(open(p)) for p in glob.glob("results/local/L1/*.json")]
best = max(runs, key=lambda r: max(pt[2] for pt in r["curve"]))
print(best["config"]["lr"])
EOF
}

L1() {   # serial reference, lr choice, provisional target
  for lr in 0.05 0.1 0.2 0.5; do
    run_one $OUT/L1/serial_lr$lr.json 1 1 "${URL[@]}" --mode serial --lr $lr --max-time $L1_TIME --target 1.0
  done
  $PY make_targets.py --runs $OUT/L1 --data url_k16 --out $TARGETS
}

L2() {   # shared-memory MPI microbenchmark
  [[ -f $OUT/bench_laptop.json ]] || $MPIRUN -n 4 $PY bench_mpi.py --out $OUT/bench_laptop.json --tag laptop
}

L3() {   # single-machine baseline, 4 cores
  local lr; lr=$(best_lr)
  local common=("${URL[@]}" --lr "$lr" --max-time $L3_TIME --targets-file $TARGETS)
  run_one $OUT/L3/serial_t1.json    1 1 "${common[@]}" --mode serial
  run_one $OUT/L3/serial_t4.json    1 4 "${common[@]}" --mode serial
  run_one $OUT/L3/ddp_4x1.json      4 1 "${common[@]}" --mode ddp
  run_one $OUT/L3/local_4x1.json    4 1 "${common[@]}" --mode local
  run_one $OUT/L3/fsplit_1x4.json   4 1 "${common[@]}" --mode fsplit
  run_one $OUT/L3/2d_2x2.json       4 1 "${common[@]}" --mode 2d --grid 2,2
  run_one $OUT/L3/torchddp_4x1.json 4 1 "${common[@]}" --mode torchddp
}

parts=("$@"); [[ ${#parts[@]} -eq 0 ]] && parts=(L1 L2 L3)
for p in "${parts[@]}"; do log "== $p"; "$p"; done
log "done"
