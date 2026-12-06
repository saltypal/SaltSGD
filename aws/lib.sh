#!/usr/bin/env bash
# Small helpers shared by every aws/*.sh script. Source it:  source "$(dirname "$0")/lib.sh"
# DRY_RUN=1 makes every state-changing step print what it WOULD do and change nothing.

source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
DRY_RUN="${DRY_RUN:-0}"
mkdir -p "$STATE_DIR"

# ---- logging / errors ---------------------------------------------------------
log()      { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()      { log "ERROR: $*"; exit 1; }
is_dry()   { [[ "$DRY_RUN" == 1 ]]; }
need_cmd() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }

# Run a command (or shell function) for real, or only print it under DRY_RUN=1.
mutate() {
  if is_dry; then log "[dry-run] $*"; return 0; fi
  "$@"
}

# Refuse to change anything billable unless the student's yes was passed as --yes.
require_yes() {
  is_dry && return 0
  [[ "${YES:-0}" == 1 ]] || die "this step is billable/destructive. Run again with --yes ONLY after the student said yes."
}

# ---- AWS identity -------------------------------------------------------------
show_identity() {
  aws sts get-caller-identity --query '[Account,Arn]' --output text >&2 \
    || die "AWS CLI not signed in. In your own terminal run:  aws login --profile $AWS_PROFILE --region $AWS_REGION"
}

# ---- our own VPC (made by vpc.sh); empty output when it does not exist ----------
find_by_name() {   # find_by_name <describe-subcommand> <query> : resource id tagged Name=$VPC_NAME-ish
  aws ec2 "$1" --filters "Name=tag:Project,Values=$PROJECT_TAG" "Name=tag:Name,Values=$2" "${@:4}" \
    --query "$3" --output text 2>/dev/null | grep -v '^None$' || true
}
network_value() { [[ -f $NETWORK_FILE ]] && sed -n "s/^$1=//p" "$NETWORK_FILE" | head -1 || true; }
saltsgd_vpc_id() {     # the hand-made VPC from state/network.txt, else the one named $VPC_NAME
  local v; v=$(network_value vpc)
  if [[ -n $v ]]; then echo "$v"; else find_by_name describe-vpcs "$VPC_NAME" 'Vpcs[0].VpcId'; fi
}
saltsgd_subnet_id() {
  local v; v=$(network_value subnet)
  if [[ -n $v ]]; then echo "$v"; else find_by_name describe-subnets "$VPC_NAME-subnet" 'Subnets[0].SubnetId'; fi
}
saltsgd_igw_id()    { find_by_name describe-internet-gateways "$VPC_NAME-igw" 'InternetGateways[0].InternetGatewayId'; }

# ---- node table ---------------------------------------------------------------
# Fills NODE_ID[], NODE_PUB[], NODE_PRIV[], NODE_TYPE_OF[] (index = node number, 0-based).
load_nodes() {
  NODE_ID=(); NODE_PUB=(); NODE_PRIV=(); NODE_TYPE_OF=()
  if [[ -s "$NODES_FILE" ]]; then
    local i id pub priv type
    while IFS=$'\t' read -r i id pub priv type; do
      NODE_ID[i]="$id"; NODE_PUB[i]="$pub"; NODE_PRIV[i]="$priv"; NODE_TYPE_OF[i]="$type"
    done < "$NODES_FILE"
  elif is_dry; then
    log "[dry-run] no $NODES_FILE yet: pretending there are $NODE_COUNT nodes"
    local i
    for ((i = 0; i < NODE_COUNT; i++)); do
      NODE_ID[i]="i-dryrun$i"; NODE_PUB[i]="203.0.113.$((i + 10))"; NODE_PRIV[i]="10.0.0.$((i + 10))"; NODE_TYPE_OF[i]="$NODE_TYPE"
    done
  else
    die "no $NODES_FILE: launch first (./launch.sh --yes)"
  fi
}
node_count() { echo "${#NODE_PUB[@]}"; }

# Node number that owns a private IP (used to find the launcher of a hostfile).
node_of_private_ip() {
  local ip=$1 n
  for n in "${!NODE_PRIV[@]}"; do [[ "${NODE_PRIV[n]}" == "$ip" ]] && { echo "$n"; return 0; }; done
  return 1
}

# ---- talking to nodes ---------------------------------------------------------
# ssh_node <n> <command...>   (stdin is forwarded, so  ssh_node 0 bash -s < script.sh  works)
ssh_node() {
  local n=$1; shift
  if is_dry; then log "[dry-run] ssh node$n: $*"; return 0; fi
  ssh "${SSH_OPTS[@]}" "$SSH_USER@${NODE_PUB[n]}" "$@"
}

# rsync_to_node <n> <src...> <dest-on-node>  (extra rsync flags via RSYNC_FLAGS)
rsync_to_node() {
  local n=$1; shift
  local dest="${!#}"; local srcs=("${@:1:$#-1}")
  if is_dry; then log "[dry-run] rsync ${srcs[*]} -> node$n:$dest"; return 0; fi
  rsync -az ${RSYNC_FLAGS:-} -e "$RSYNC_SSH" "${srcs[@]}" "$SSH_USER@${NODE_PUB[n]}:$dest"
}

# rsync_from_node <n> <src-on-node> <local-dest>
rsync_from_node() {
  local n=$1 src=$2 dest=$3
  if is_dry; then log "[dry-run] rsync node$n:$src -> $dest"; return 0; fi
  rsync -az --update -e "$RSYNC_SSH" "$SSH_USER@${NODE_PUB[n]}:$src" "$dest"
}

# for_each_node <function> [args...]: run  function <node> args...  on every node in parallel.
for_each_node() {
  local fn=$1; shift
  local pids=() failed=0 n p
  for n in "${!NODE_PUB[@]}"; do "$fn" "$n" "$@" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || failed=1; done
  return $failed
}

# Wait until every node answers ssh (used after launch).
wait_for_ssh() {
  is_dry && { log "[dry-run] would wait for ssh on every node"; return 0; }
  local n tries
  for n in "${!NODE_PUB[@]}"; do
    for ((tries = 0; tries < 60; tries++)); do
      ssh "${SSH_OPTS[@]}" "$SSH_USER@${NODE_PUB[n]}" true 2>/dev/null && break
      sleep 5
    done
    ((tries < 60)) || die "node$n (${NODE_PUB[n]}) never answered ssh"
  done
}

# MPICH network interface flag. Empty unless setup_node.sh verify found it is needed.
mpi_iface_flag() {
  [[ -s "$STATE_DIR/mpi_iface" ]] && echo "-iface $(<"$STATE_DIR/mpi_iface")" || true
}
