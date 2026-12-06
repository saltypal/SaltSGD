#!/usr/bin/env bash
# Open a shell (or run a command) on node N:  ./ssh.sh 0   |   ./ssh.sh 2 'tail -f SaltSGD/results/aws/logs/*.log'
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
N="${1:?usage: ssh.sh <node-number> [command]}"; shift || true
load_nodes
exec ssh "${SSH_OPTS[@]}" "$SSH_USER@${NODE_PUB[N]}" "$@"
