#!/usr/bin/env bash
# dashboard/sync_live.sh: on the main node, pull every other node's live files every few seconds.
#
#   dashboard/sync_live.sh hostfiles/hosts_all [seconds]
#
# The hostfile has one "private-ip:ppn" line per node (the first line is this node, skipped).
# Uses the cluster SSH key that setup_node.sh installs; traffic stays on the private network.
set -uo pipefail
cd "$(dirname "$0")/.."
HOSTS=${1:?usage: sync_live.sh <hostfile> [seconds]}
EVERY=${2:-3}
mkdir -p results/live

while true; do
  tail -n +2 "$HOSTS" | cut -d: -f1 | while read -r ip; do
    [[ -n $ip ]] && rsync -a -q -e "ssh -o BatchMode=yes" "$ip:SaltSGD/results/live/" results/live/ 2>/dev/null
  done
  sleep "$EVERY"
done
