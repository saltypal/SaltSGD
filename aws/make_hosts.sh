#!/usr/bin/env bash
# Write an MPICH hostfile (private IPs, "ip:ppn" per line) to aws/state/hosts_<name>.
# Usage:  ./make_hosts.sh <name> [--first N] [--nodes K] [--ppn P]
#   ./make_hosts.sh all                    every node, ppn = CORES_PER_NODE
#   ./make_hosts.sh a --first 0 --nodes 2  nodes 0-1   (group A)
#   ./make_hosts.sh b --first 2 --nodes 2  nodes 2-3   (group B)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

NAME="${1:-}"; [[ -n "$NAME" ]] || die "usage: make_hosts.sh <name> [--first N] [--nodes K] [--ppn P]"
shift
FIRST=0; NODES=""; PPN="$CORES_PER_NODE"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --first) FIRST=$2; shift 2 ;;
    --nodes) NODES=$2; shift 2 ;;
    --ppn)   PPN=$2;   shift 2 ;;
    *) die "unknown option $1" ;;
  esac
done

main() {
  load_nodes
  local total; total=$(node_count)
  NODES="${NODES:-$((total - FIRST))}"
  ((FIRST + NODES <= total)) || die "asked for nodes $FIRST..$((FIRST + NODES - 1)) but only $total exist"
  local out="$STATE_DIR/hosts_$NAME" n
  if is_dry && [[ ! -s "$NODES_FILE" ]]; then out=/dev/null; log "[dry-run] fake nodes: not writing a hostfile"; fi
  : > "$out"
  for ((n = FIRST; n < FIRST + NODES; n++)); do echo "${NODE_PRIV[n]}:$PPN" >> "$out"; done
  log "wrote $out ($NODES nodes, ppn $PPN, launcher = node$FIRST)"
  cat "$out" >&2
}
main
