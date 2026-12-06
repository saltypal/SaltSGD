#!/usr/bin/env bash
# Copy results/aws and results/live (JSON + logs + bench + evidence) from every node to the laptop. Never deletes anything.
# Usage:  ./collect.sh            one pass
#         ./collect.sh --loop 20  repeat every 20 minutes until Ctrl+C
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

LOOP_MIN=0
[[ "${1:-}" == "--loop" ]] && LOOP_MIN="${2:-20}"

collect_from() {
  local n=$1
  mkdir -p "$RESULTS_DIR/live"
  rsync_from_node "$n" "$REMOTE_DIR/results/aws/" "$RESULTS_DIR/" \
    && rsync_from_node "$n" "$REMOTE_DIR/results/live/" "$RESULTS_DIR/live/" \
    && log "node$n: collected" || { log "node$n: collect FAILED"; return 1; }
}

collect_all() {
  local n failed=0
  for n in "${!NODE_PUB[@]}"; do collect_from "$n" || failed=1; done
  log "now on laptop: $(ls "$RESULTS_DIR"/*.json 2>/dev/null | wc -l) JSON file(s) in $RESULTS_DIR"
  return $failed
}

main() {
  load_nodes
  collect_all
  while ((LOOP_MIN > 0)); do
    log "next collect in $LOOP_MIN min (Ctrl+C to stop)"; sleep $((LOOP_MIN * 60)); collect_all || true
  done
}
main
