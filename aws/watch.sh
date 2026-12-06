#!/usr/bin/env bash
# aws/watch.sh: health check of the whole AWS setup, read-only (changes nothing).
#   ./aws/watch.sh            one check
#   ./aws/watch.sh --loop 120 one check every 120 s
# Every check prints one block; problems are lines starting with "ALERT".
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

EVERY=0
[[ "${1:-}" == "--loop" ]] && EVERY="${2:-120}"

alert() { echo "ALERT $(date +%H:%M:%S) $*"; }

check_instances() {          # every SaltSGD instance AWS knows about, in any state
  local rows
  rows=$(aws ec2 describe-instances --filters "Name=tag:Project,Values=$PROJECT_TAG" \
         --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value,InstanceId,State.Name,InstanceType,PublicIpAddress]' \
         --output text 2>&1) || { alert "AWS CLI failed: ${rows:0:120}"; return; }
  echo "$rows" | sed 's/^/  ec2  /'
  echo "  running: $(grep -c running <<<"$rows") instance(s)"
}

check_node() {               # one node over SSH: load, memory, disk, training, dashboard
  local n=$1 out
  out=$(ssh_node "$n" -o ConnectTimeout=6 '
    echo "load $(cut -d" " -f1 /proc/loadavg)  mem_used_mb $(free -m | awk "/Mem/{print \$3}")  disk $(df --output=pcent / | tail -1 | tr -d " ")"
    echo "salt_procs $(pgrep -fc "[s]alt.py")  dashboard $(pgrep -fc "[d]ashboard/server.py")  sync $(pgrep -fc "[s]ync_live")"
    sudo shutdown --show 2>&1 | head -1' 2>&1) || { alert "node$n ${NODE_PUB[n]} not reachable over SSH"; return; }
  echo "$out" | sed "s/^/  node$n  /"
  local disk; disk=$(grep -o 'disk [0-9]*' <<<"$out" | grep -o '[0-9]*')
  ((disk > 85)) && alert "node$n disk ${disk}% full"
}

check_dashboard() {
  local code; code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://${NODE_PUB[0]}:8080/api/runs")
  [[ $code == 200 ]] && echo "  dashboard http://${NODE_PUB[0]}:8080 OK" || alert "dashboard on node0 answered $code"
}

check_once() {
  echo "=== $(date '+%H:%M:%S')"
  load_nodes
  check_instances
  local n; for n in "${!NODE_PUB[@]}"; do check_node "$n"; done
  check_dashboard
}

check_once
while ((EVERY > 0)); do sleep "$EVERY"; check_once; done
