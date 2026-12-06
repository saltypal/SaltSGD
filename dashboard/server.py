"""dashboard/server.py: live training dashboard (Python standard library only).

Runs on the main node (node 0). Reads the per-rank live files that salt.py writes with --live-dir
(collected from the other nodes by dashboard/sync_live.sh) and serves:
    /                  the page (dashboard/index.html)
    /api/runs          [name, processes, machines, rank-0 meta] per run, newest first
    /api/run/<name>    every rank's meta, step, eval and averaging-round lines
    /api/nodes         hostname -> AWS node name, from <live-dir>/_nodes.json (written by aws/node_names.sh)

    python dashboard/server.py --live-dir results/live --port 8080
Open http://<node-0-public-ip>:8080 (security group: TCP 8080 from your IP only),
or through an SSH tunnel: ssh -L 8080:localhost:8080 ubuntu@<node-0-public-ip>, then http://localhost:8080
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

PAGE = Path(__file__).with_name("index.html")


def read_rank_file(path):
    """meta + step lines + eval lines of one rank (a half-written last line is skipped)."""
    meta, steps, evals, avgs = {}, [], [], []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = row.pop("type", "")
        if kind == "meta":
            meta = row
        elif kind == "step":
            steps.append(row)
        elif kind == "eval":
            evals.append(row)
        elif kind == "avg":
            avgs.append(row)
    return {"meta": meta, "steps": steps, "evals": evals, "avgs": avgs}


def list_runs(live_dir):
    runs = [p for p in Path(live_dir).glob("*") if p.is_dir()]
    runs.sort(key=lambda p: max((f.stat().st_mtime for f in p.glob("*.jsonl")), default=0), reverse=True)
    return [p.name for p in runs]


def run_shape(folder):
    """(processes, machines, rank-0 meta) of one run, from the first line of each rank file."""
    nodes, procs, meta0 = set(), 0, {}
    for f in folder.glob("rank*.jsonl"):
        with f.open() as fh:
            try:
                meta = json.loads(fh.readline())
            except json.JSONDecodeError:
                continue
            nodes.add(meta.get("node")); procs += 1
            if meta.get("rank") == 0:
                meta0 = {k: meta.get(k) for k in ("R", "C", "data", "avg", "tau", "batch", "mode")}
    return procs, len(nodes), meta0


def list_runs_with_shape(live_dir):
    return [[n, *run_shape(Path(live_dir) / n)] for n in list_runs(live_dir)]


def read_run(live_dir, name):
    folder = Path(live_dir) / name
    if folder.parent != Path(live_dir) or not folder.is_dir():
        return None
    return {"name": name, "ranks": [read_rank_file(f) for f in sorted(folder.glob("rank*.jsonl"))]}


def make_handler(live_dir):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, kind):
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/runs":
                self.send(200, json.dumps(list_runs_with_shape(live_dir)), "application/json")
            elif self.path == "/api/nodes":
                f = Path(live_dir) / "_nodes.json"
                self.send(200, f.read_bytes() if f.is_file() else b"{}", "application/json")
            elif self.path.startswith("/api/run/"):
                run = read_run(live_dir, unquote(self.path[len("/api/run/"):]))
                if run is None:
                    self.send(404, "{}", "application/json")
                else:
                    self.send(200, json.dumps(run), "application/json")
            else:
                self.send(404, "not found", "text/plain")

        def log_message(self, *args):     # keep the console quiet
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-dir", default="results/live")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    Path(args.live_dir).mkdir(parents=True, exist_ok=True)
    print(f"dashboard on http://{args.host}:{args.port}  (reading {args.live_dir})", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(args.live_dir)).serve_forever()


if __name__ == "__main__":
    main()
