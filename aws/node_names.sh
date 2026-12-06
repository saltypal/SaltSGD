#!/usr/bin/env bash
# aws/node_names.sh: write results/live/_nodes.json ({"ip-10-20-1-15": "SaltSGD_Node", ...}, node order)
# so the dashboard shows each machine's AWS Name tag. Copies it to node 0 and to the laptop's history folder.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_nodes
OUT="$RESULTS_DIR/live/_nodes.json"; mkdir -p "$(dirname "$OUT")"
aws ec2 describe-instances --instance-ids "${NODE_ID[@]}" \
  --query 'Reservations[].Instances[].[PrivateIpAddress,Tags[?Key==`Name`]|[0].Value]' --output text |
python3 -c '
import json, sys
names = dict(line.split("\t") for line in sys.stdin.read().strip().splitlines())
order = [l.split("\t")[3] for l in open(sys.argv[1]).read().strip().splitlines()]   # nodes.tsv order
print(json.dumps({"ip-" + ip.replace(".", "-"): names.get(ip, ip) for ip in order}, indent=1))
' "$NODES_FILE" > "$OUT"
rsync_to_node 0 "$OUT" "$REMOTE_DIR/results/live/_nodes.json"
log "node names: $(tr -d '\n ' < "$OUT")"
