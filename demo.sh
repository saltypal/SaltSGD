#!/usr/bin/env bash
# demo.sh: one command for the live demonstration.
#
#   ./demo.sh          AWS: update code on every node, start the dashboard, run one live 2D job on all nodes
#   ./demo.sh local    laptop: the same 2D job on 4 local ranks, dashboard at http://localhost:8080
#
# Nodes must be running and listed in aws/state/nodes.tsv (see aws/README.md).
set -euo pipefail
cd "$(dirname "$0")"

demo_aws() {
  ./aws/setup_node.sh code                     # git pull the latest commit on every node
  ./aws/make_hosts.sh all                      # hostfile from the node list (2 ranks per node)
  ./aws/setup_node.sh dashboard                # dashboard + live sync on node 0 (prints the URL)
  ./aws/run_aws.sh DEMO aws/state/hosts_all    # the live run: watch it on the dashboard
  ./aws/collect.sh                             # copy the result JSON to the laptop
}

demo_local() {
  pkill -f '[d]ashboard/server.py' || true
  .venv/bin/python dashboard/server.py --live-dir results/live --port 8080 > /dev/null 2>&1 &
  echo "dashboard: http://localhost:8080"
  .venv/bin/mpirun -n 4 .venv/bin/python salt.py --data url_k16 --mode 2d --grid 2,2 --avg drift \
    --max-time "${DEMO_TIME:-120}" --live-dir results/live --run-name "DEMO_local_$(date +%H%M%S)" \
    --out "results/local/demo/$(date +%H%M%S).json"
}

case "${1:-aws}" in
  aws)   demo_aws ;;
  local) demo_local ;;
  *)     sed -n '2,8p' "$0"; exit 1 ;;
esac
