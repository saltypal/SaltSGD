#!/usr/bin/env bash
# Set up every node: code, Python env, ssh mesh, data, MPI check, evidence.
# Usage:  ./setup_node.sh <step> [args]       (DRY_RUN=1 = print only)
#   all                       code -> install -> mesh -> verify -> evidence   (data is separate: it takes minutes)
#   code                      rsync the project (minus .venv data _archive results ...) to every node
#   install                   apt + uv + venv + torch/mpich/mpi4py on every node (parallel)
#   mesh                      cluster ssh key so mpirun works between nodes
#   code                      (with REPO_URL) git clone / pull on every node
#   data [name...]            every node downloads DATA_PUSH_DEFAULT (+ names) from S3, checks sha256, extracts
#   sync <name>...            same, only the given datasets (e.g. higgs)
#   targets                   push results/targets.json (made after A1) to every node
#   verify                    hostname + 2-rank allreduce through mpirun; finds out if -iface is needed
#   evidence                  lscpu/nproc/instance type/versions -> results/aws/evidence/
#   dashboard                 start the live dashboard (port 8080) + live-file sync on node 0
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
REMOTE_SCRIPTS="$AWS_DIR/remote"

# ---- code ---------------------------------------------------------------------------
sync_code_to() {
  local n=$1 ex=() e
  for e in "${CODE_EXCLUDES[@]}"; do ex+=(--exclude "$e"); done
  ssh_node "$n" "mkdir -p $REMOTE_DIR/results/aws/logs $REMOTE_DIR/data $REMOTE_DIR/hostfiles"
  rsync_to_node "$n" "${ex[@]}" "$PROJECT_DIR/" "$REMOTE_DIR/"   # options may precede the source
  log "node$n: code synced"
}

git_code_on() {   # first time: clone; later: pull (the repo holds no data, keys or results)
  local n=$1
  ssh_node "$n" "set -e; command -v git >/dev/null || sudo apt-get install -y -q git >/dev/null
    if [ -d $REMOTE_DIR/.git ]; then git -C $REMOTE_DIR pull -q --ff-only
    elif [ -d $REMOTE_DIR ]; then cd $REMOTE_DIR && git init -q && git remote add origin $REPO_URL && git fetch -q origin $REPO_BRANCH && git checkout -q -f -B $REPO_BRANCH origin/$REPO_BRANCH
    else git clone -q -b $REPO_BRANCH $REPO_URL $REMOTE_DIR; fi
    mkdir -p $REMOTE_DIR/results/aws/logs $REMOTE_DIR/results/live $REMOTE_DIR/data $REMOTE_DIR/hostfiles"
  log "node$n: code at $(ssh_node "$n" "git -C $REMOTE_DIR rev-parse --short HEAD" 2>/dev/null || echo '?')"
}

step_code() {
  if [[ -n $REPO_URL ]]; then for_each_node git_code_on; else for_each_node sync_code_to; fi
}

# ---- python environment -------------------------------------------------------------
install_on() {
  local n=$1
  ssh_node "$n" "REMOTE_DIR=$REMOTE_DIR TORCH_VER=$TORCH_VER MPICH_VER=$MPICH_VER MPI4PY_VER=$MPI4PY_VER bash -s" \
    < "$REMOTE_SCRIPTS/node_install.sh" 2>&1 | sed "s/^/node$n: /"
}
step_install() { for_each_node install_on; }

# ---- ssh mesh -----------------------------------------------------------------------
make_cluster_key_on_node0() {
  ssh_node 0 '[ -f ~/.ssh/cluster_key ] || ssh-keygen -q -t ed25519 -N "" -f ~/.ssh/cluster_key'
}
copy_cluster_key_to() {   # key travels node0 -> laptop pipe -> node n; it is never written on the laptop
  local n=$1
  is_dry && { log "[dry-run] copy cluster key node0 -> node$n"; return 0; }
  ssh_node 0 'tar -C ~/.ssh -cf - cluster_key cluster_key.pub' \
    | ssh_node "$n" 'umask 077; mkdir -p ~/.ssh; tar -C ~/.ssh -xf -'
}
mesh_on() { ssh_node "$1" "bash -s -- ${NODE_PRIV[*]}" < "$REMOTE_SCRIPTS/node_mesh.sh" 2>&1 | sed "s/^/node$1: /"; }
step_mesh() {
  make_cluster_key_on_node0
  local n; for n in "${!NODE_PUB[@]}"; do [[ $n != 0 ]] && copy_cluster_key_to "$n"; done
  for_each_node mesh_on
}

# ---- data: the laptop prepares and packs everything; push_data.sh uploads it ---------------------
s3_data_on() {   # $1 = node, rest = dataset names; every node downloads from S3 itself (instance profile)
  local n=$1; shift
  local pairs="" d; for d in "$@"; do pairs+=" $d:$(bucket_of "$d")"; done
  ssh_node "$n" "REMOTE_DIR=$REMOTE_DIR AWS_DEFAULT_REGION=$AWS_REGION bash -s --$pairs" \
    < "$REMOTE_SCRIPTS/node_s3_data.sh" 2>&1 | sed "s/^/node$n: /"
}
step_data() { local names=(${DATA_PUSH_DEFAULT} "$@"); for_each_node s3_data_on "${names[@]}"; }
step_sync() { (($# > 0)) || die "usage: setup_node.sh sync <name>..."; for_each_node s3_data_on "$@"; }
push_targets_to() { rsync_to_node "$1" "$PROJECT_DIR/results/targets.json" "$REMOTE_DIR/results/"; }
step_targets() { [[ -s "$PROJECT_DIR/results/targets.json" ]] || die "results/targets.json missing (made after A1)"; for_each_node push_targets_to; }

# ---- live dashboard on node 0 (port 8080; security group: 8080 from your IP) ------------
step_dashboard() {
  ssh_node 0 "cd $REMOTE_DIR && mkdir -p results/live results/aws/logs
    pkill -f dashboard/server.py; pkill -f dashboard/sync_live.sh; true
    nohup .venv/bin/python dashboard/server.py --live-dir results/live --port 8080 > results/aws/logs/dashboard.log 2>&1 &
    nohup dashboard/sync_live.sh hostfiles/hosts_all 3 > /dev/null 2>&1 &"
  log "dashboard: http://${NODE_PUB[0]}:8080  (or: ssh -L 8080:localhost:8080 ubuntu@${NODE_PUB[0]})"
}

# ---- MPI check ----------------------------------------------------------------------
mpirun_smoke() {   # $1 = iface flag (may be empty)
  ssh_node 0 "cd $REMOTE_DIR && timeout 90 .venv/bin/mpirun -f hostfiles/hosts_all $1 -n ${#NODE_PUB[@]} -ppn 1 hostname \
     && timeout 90 .venv/bin/mpirun -f hostfiles/hosts_all $1 -n ${#NODE_PUB[@]} -ppn 1 .venv/bin/python aws/remote/mpi_smoke.py"
}
step_verify() {
  "$AWS_DIR/make_hosts.sh" all
  rsync_to_node 0 "$STATE_DIR/hosts_all" "$REMOTE_DIR/hostfiles/"
  rm -f "$STATE_DIR/mpi_iface"
  if mpirun_smoke ""; then log "MPI across nodes works with default network settings"
  elif mpirun_smoke "-iface ens5"; then echo ens5 > "$STATE_DIR/mpi_iface"; log "MPI needs -iface ens5 (saved in state/mpi_iface)"
  else die "MPI across nodes hangs/fails. Check the security group self-rule, then Open MPI fallback (see README)"; fi
}

# ---- evidence for the report ----------------------------------------------------------
evidence_of() {
  local n=$1 dir="$RESULTS_DIR/evidence"; mkdir -p "$dir"
  is_dry && { log "[dry-run] evidence for node$n"; return 0; }
  ssh_node "$n" 'TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60");
    echo "instance-type: $(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-type)";
    echo "az: $(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/availability-zone)";
    echo "nproc: $(nproc)"; lscpu; free -h; uname -a' > "$dir/node$n.txt"
}
step_evidence() {
  for_each_node evidence_of
  is_dry && return 0
  aws ec2 describe-instances --filters "Name=tag:Project,Values=$PROJECT_TAG" \
    --query 'Reservations[].Instances[].{id:InstanceId,type:InstanceType,az:Placement.AvailabilityZone,state:State.Name,launch:LaunchTime,name:Tags[?Key==`Name`]|[0].Value}' \
    --output json > "$RESULTS_DIR/evidence/describe-instances.json"
  log "evidence in $RESULTS_DIR/evidence (add console screenshots by hand)"
}

# ---- driver -------------------------------------------------------------------------
main() {
  need_cmd rsync; need_cmd ssh
  local step="${1:-}"; shift || true
  load_nodes
  case "$step" in
    all)      step_code; step_install; step_mesh; step_verify; step_dashboard; step_evidence ;;
    code)     step_code ;;
    install)  step_install ;;
    mesh)     step_mesh ;;
    data)     step_data ;;
    sync)     step_sync "$@" ;;
    targets)  step_targets ;;
    verify)   step_verify ;;
    evidence) step_evidence ;;
    dashboard) step_dashboard ;;
    *) sed -n '2,15p' "$0"; exit 1 ;;
  esac
}
main "$@"
