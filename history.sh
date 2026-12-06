#!/usr/bin/env bash
# history.sh: replay every collected AWS run on the laptop (no AWS needed).
#   ./history.sh [port]     then open http://localhost:8080
cd "$(dirname "$0")"
exec .venv/bin/python dashboard/server.py --live-dir results/aws/live --port "${1:-8080}" --host 127.0.0.1
