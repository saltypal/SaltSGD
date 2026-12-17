#!/usr/bin/env bash
# aws/demo.sh: live demo on the stopped cluster. The dashboard is reached only through an SSH tunnel.
#   ./aws/demo.sh up       start the first DEMO_NODES nodes (default 2; DEMO_NODES=8 for all), allow SSH from this network, start the dashboard on node 0
#                          (bound to node 0's localhost), open the tunnel -> http://localhost:8090
#   ./aws/demo.sh run      one live run on the started nodes: 2D grid N x 2, adaptive averaging (threshold 1e-4),
#                          stops at the 97.61 % target (about 30 s) or after 120 s; watch it in the tunnel
#   ./aws/demo.sh tunnel   reopen the tunnel only (if it dropped)
#   ./aws/demo.sh ip       after changing network (college Wi-Fi, hotspot): allow SSH from the new IP, refresh
#                          the nodes' public IPs, and print the ready-to-type ssh / tunnel commands
#   ./aws/demo.sh down     close the tunnel and stop the 8 nodes (disks, AMI and S3 stay; nothing is deleted)
# TUNNEL_PORT (default 8090) is the laptop port; 8080 stays free for ./history.sh.
# A restart gives new public IPs and does not re-arm the old self-shutdown: always finish with "down".
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

DEMO_NODES="${DEMO_NODES:-2}"          # how many nodes the demo uses (the first N); the rest stay stopped
TUNNEL_PORT="${TUNNEL_PORT:-8090}"
DASH_PORT=8080

my_public_ip() { curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]'; }

security_group_id() {
  aws ec2 describe-instances --instance-ids "${NODE_ID[0]}" \
    --query 'Reservations[0].Instances[0].SecurityGroups[0].GroupId' --output text
}

allow_ssh_from_here() {        # the SSH rule holds one /32 per network we worked from; add this one
  local sg ip out; sg=$(security_group_id); ip=$(my_public_ip)
  out=$(aws ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr "$ip/32" 2>&1) \
    || [[ "$out" == *Duplicate* ]] || die "$out"
  log "SSH allowed from this network"
}

refresh_public_ips() {         # rewrite nodes.tsv with the new public IPs (private IPs never change)
  local i pub tmp="$NODES_FILE.new"
  for i in "${!NODE_ID[@]}"; do
    pub=$(aws ec2 describe-instances --instance-ids "${NODE_ID[i]}" \
          --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
    printf '%s\t%s\t%s\t%s\t%s\n' "$i" "${NODE_ID[i]}" "$pub" "${NODE_PRIV[i]}" "${NODE_TYPE_OF[i]}"
  done > "$tmp"
  mv "$tmp" "$NODES_FILE"
  load_nodes
}

start_private_dashboard() {    # node 0 serves the dashboard on its own localhost only
  rsync_to_node 0 "$PROJECT_DIR/dashboard/start.sh" "$REMOTE_DIR/dashboard/"
  ssh_node 0 "cd $REMOTE_DIR && bash dashboard/start.sh hostfiles/hosts_demo $DASH_PORT 127.0.0.1"
}

close_tunnel() { pkill -f "[s]sh .*-L $TUNNEL_PORT:localhost:$DASH_PORT" 2>/dev/null || true; }

open_tunnel() {                # laptop:TUNNEL_PORT -> node 0:localhost:8080, in the background
  close_tunnel
  ssh "${SSH_OPTS[@]}" -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
      -L "$TUNNEL_PORT:localhost:$DASH_PORT" "$SSH_USER@${NODE_PUB[0]}"
  log "tunnel open: http://localhost:$TUNNEL_PORT  (node 0 dashboard over SSH)"
}

print_commands() {             # the exact commands with today's IPs, to type live during the demo
  log "node 0 public IP: ${NODE_PUB[0]}"
  echo "  ssh into node 0:  ssh -i $KEY_FILE $SSH_USER@${NODE_PUB[0]}"
  echo "  tunnel by hand:   ssh -i $KEY_FILE -N -L $TUNNEL_PORT:localhost:$DASH_PORT $SSH_USER@${NODE_PUB[0]}"
  echo "  then open:        http://localhost:$TUNNEL_PORT"
}

cmd_ip() {
  refresh_public_ips
  allow_ssh_from_here
  print_commands
}

cmd_up() {
  local ids=("${NODE_ID[@]:0:$DEMO_NODES}")
  log "starting $DEMO_NODES of ${#NODE_ID[@]} nodes (DEMO_NODES=$DEMO_NODES)"
  aws ec2 start-instances --instance-ids "${ids[@]}" >/dev/null
  aws ec2 wait instance-running --instance-ids "${ids[@]}"
  refresh_public_ips
  allow_ssh_from_here
  NODE_PUB=("${NODE_PUB[@]:0:$DEMO_NODES}")      # only the nodes we started
  wait_for_ssh
  "$AWS_DIR/make_hosts.sh" demo --first 0 --nodes "$DEMO_NODES"
  rsync_to_node 0 "$STATE_DIR/hosts_demo" "$REMOTE_DIR/hostfiles/"
  "$AWS_DIR/node_names.sh"
  start_private_dashboard
  open_tunnel
  print_commands
  log "ready. Live run: ./aws/demo.sh run    Finish: ./aws/demo.sh down"
}

cmd_run()  { "$AWS_DIR/run_aws.sh" DEMO "$STATE_DIR/hosts_demo"; }

cmd_down() {
  close_tunnel
  aws ec2 stop-instances --instance-ids "${NODE_ID[@]}" >/dev/null
  aws ec2 wait instance-stopped --instance-ids "${NODE_ID[@]}"
  log "tunnel closed; all ${#NODE_ID[@]} nodes stopped (nothing deleted)"
}

load_nodes
case "${1:-}" in
  up) cmd_up ;;
  run) cmd_run ;;
  tunnel) open_tunnel ;;
  ip) cmd_ip ;;
  down) cmd_down ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
