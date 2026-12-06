#!/usr/bin/env bash
# Runs ON a node. Usage: node_mesh.sh <private-ip> [<private-ip>...]
# Makes passwordless ssh between all nodes work (needed by mpirun) and pre-accepts their host keys.
set -euo pipefail
mkdir -p ~/.ssh; chmod 700 ~/.ssh
touch ~/.ssh/authorized_keys

authorize_cluster_key() {
  grep -qF "$(cat ~/.ssh/cluster_key.pub)" ~/.ssh/authorized_keys || cat ~/.ssh/cluster_key.pub >> ~/.ssh/authorized_keys
  chmod 600 ~/.ssh/authorized_keys ~/.ssh/cluster_key
}

write_ssh_config() {
  grep -q 'saltsgd-cluster' ~/.ssh/config 2>/dev/null && return 0
  cat >> ~/.ssh/config <<CFG
# saltsgd-cluster
Host *
  IdentityFile ~/.ssh/cluster_key
  StrictHostKeyChecking accept-new
CFG
  chmod 600 ~/.ssh/config
}

scan_hosts() {
  for ip in "$@"; do ssh-keyscan -T 5 "$ip" 2>/dev/null >> ~/.ssh/known_hosts || true; done
  sort -u ~/.ssh/known_hosts -o ~/.ssh/known_hosts
}

authorize_cluster_key; write_ssh_config; scan_hosts "$@"
echo "mesh OK on $(hostname)"
