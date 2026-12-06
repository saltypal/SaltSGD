#!/usr/bin/env bash
# Run one experiment matrix (A0..A12) on a node group. Resumable: a run whose JSON already exists is skipped.
# Usage:  ./run_aws.sh <matrix-id> <hostfile> [--only substring] [--list]
#   ./run_aws.sh A2 state/hosts_all
#   ./run_aws.sh A1 state/hosts_a --only url        # two groups at once: split a matrix with --only
#   DRY_RUN=1 ./run_aws.sh A3 state/hosts_all       # print every mpirun command, run nothing
# Runs mpirun from the first node of the hostfile; JSON -> results/aws/<ID>/<name>.json (bench: results/aws/bench_<tag>.json) and log -> results/aws/logs/NAME.log
# ON THAT NODE (collect.sh brings them to the laptop). Keep this terminal (or tmux) open; re-run to resume.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
source "$AWS_DIR/matrix.sh"

MATRIX="${1:-}"; HOSTFILE="${2:-}"; ONLY=""; LIST=0
[[ -n "$MATRIX" && -n "$HOSTFILE" ]] || { sed -n '2,8p' "$0"; exit 1; }
shift 2
while [[ $# -gt 0 ]]; do
  case "$1" in
    --only) ONLY=$2; shift 2 ;;
    --list) LIST=1; shift ;;
    *) die "unknown option $1" ;;
  esac
done

# ---- hostfile -> NODES, CORES, launcher ---------------------------------------------------
read_hostfile() {
  [[ -s "$HOSTFILE" ]] || die "hostfile $HOSTFILE not found (make it with ./make_hosts.sh)"
  HOSTFILE_NAME="$(basename "$HOSTFILE")"
  NODES=$(grep -c . "$HOSTFILE")
  CORES=$(head -1 "$HOSTFILE" | awk -F: '{print $2}')
  local first_ip; first_ip=$(head -1 "$HOSTFILE" | awk -F: '{print $1}')
  LAUNCHER=$(node_of_private_ip "$first_ip") || die "first host $first_ip is not one of our nodes"
  HOST_TYPE="${NODE_TYPE_OF[LAUNCHER]}"
  PRICE=$(price_per_node_hour "$HOST_TYPE")
  log "matrix $MATRIX | hostfile $HOSTFILE_NAME: $NODES node(s) x $CORES ranks | launcher node$LAUNCHER | $HOST_TYPE | $PRICE USD/node-h"
}

# ---- one job --------------------------------------------------------------------------------
remote_json_exists() { is_dry && return 1; ssh_node "$LAUNCHER" "test -s $REMOTE_DIR/$1" 2>/dev/null; }

# Full shell command run on the launcher node for job index $1.
remote_command() {
  local i=$1 name="${J_NAME[$1]}" iface; iface="$(mpi_iface_flag)"
  local port=$((29500 + i % 50))
  cat <<CMD
cd $REMOTE_DIR && mkdir -p results/aws/logs $(dirname ${J_OUT[i]}) && \
OMP_NUM_THREADS=${J_THREADS[i]} MKL_NUM_THREADS=${J_THREADS[i]} GLOO_SOCKET_IFNAME=\$(ip -o -4 route show to default | awk '{print \$5}') \\
SALT_HOST_TYPE=$HOST_TYPE MASTER_ADDR=${NODE_PRIV[LAUNCHER]} MASTER_PORT=$port \
timeout $((J_MAXT[i] + 600)) .venv/bin/mpirun -f hostfiles/$HOSTFILE_NAME $iface -n ${J_P[i]} -ppn ${J_PPN[i]} \
.venv/bin/python ${J_CMD[i]} --out ${J_OUT[i]} > results/aws/logs/$name.log 2>&1
CMD
}

# Packets the launcher's network card held back because the instance's bandwidth allowance was exceeded
# (ENA counter). A big rise during a run = that run was throttled (m7i-flex burst network ran out).
net_exceeded() {
  is_dry && { echo 0; return; }
  ssh_node "$LAUNCHER" 'i=$(ip -o -4 route show to default | awk "{print \$5}"); ethtool -S $i | awk "/bw_out_allowance_exceeded/{print \$2}"' 2>/dev/null || echo 0
}

run_job() {
  local i=$1 name="${J_NAME[$1]}" t0=$SECONDS before
  if remote_json_exists "${J_OUT[i]}"; then log "skip $name (JSON exists)"; return 0; fi
  before=$(net_exceeded)
  log "RUN  $name  (P=${J_P[i]}, ppn=${J_PPN[i]}, threads=${J_THREADS[i]}, cap ${J_MAXT[i]}s)"
  if ssh_node "$LAUNCHER" "$(remote_command "$i")"; then
    log "DONE $name in $((SECONDS - t0))s  (launcher packets over bandwidth allowance: +$(( $(net_exceeded) - before )))"
  else
    log "FAIL $name after $((SECONDS - t0))s: see results/aws/logs/$name.log on node$LAUNCHER"
    FAILED+=("$name")
  fi
}

# ---- main -----------------------------------------------------------------------------------
main() {
  load_nodes
  read_hostfile
  declare -F "matrix_$MATRIX" >/dev/null || die "unknown matrix $MATRIX (A0..A12)"
  "matrix_$MATRIX" || true
  FAILED=()
  mutate rsync_to_node "$LAUNCHER" "$HOSTFILE" "$REMOTE_DIR/hostfiles/"
  local i ran=0
  for i in "${!J_NAME[@]}"; do
    [[ -n "$ONLY" && "${J_NAME[i]}" != *"$ONLY"* ]] && continue
    if ((LIST)); then echo "${J_NAME[i]}  P=${J_P[i]} ppn=${J_PPN[i]} thr=${J_THREADS[i]}  ${J_CMD[i]}"; continue; fi
    run_job "$i"; ran=$((ran + 1))
  done
  ((LIST)) && return 0
  log "$MATRIX finished: $ran job(s) considered, ${#FAILED[@]} failed ${FAILED[*]:-}"
  ((${#FAILED[@]} == 0))
}
main
