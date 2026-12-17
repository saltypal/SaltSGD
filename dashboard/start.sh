#!/usr/bin/env bash
# dashboard/start.sh: (re)start the dashboard server and the live-file sync on the main node.
#   dashboard/start.sh [hostfile] [port] [host]   host 127.0.0.1 = reachable only through an SSH tunnel
cd "$(dirname "$0")/.."
HOSTS=${1:-hostfiles/hosts_all}
PORT=${2:-8080}
HOST=${3:-0.0.0.0}
mkdir -p results/live results/aws/logs
pkill -f '[d]ashboard/server.py'
pkill -f '[d]ashboard/sync_live.sh'
setsid -f nohup .venv/bin/python dashboard/server.py --live-dir results/live --port "$PORT" --host "$HOST" \
  < /dev/null > results/aws/logs/dashboard.log 2>&1 &
setsid -f nohup bash dashboard/sync_live.sh "$HOSTS" 3 < /dev/null > /dev/null 2>&1 &
sleep 1
pgrep -f '[d]ashboard/server.py' > /dev/null && echo "dashboard running on $HOST:$PORT" \
  || { echo "dashboard did not start"; cat results/aws/logs/dashboard.log; exit 1; }
