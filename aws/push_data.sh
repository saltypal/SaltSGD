#!/usr/bin/env bash
# Upload laptop-packed datasets (data/packed/<name>.tar.zst) to node 0, verify sha256, extract, then copy the
# tarballs to the other nodes over the private network and extract there. No downloads or parsing on AWS.
# Usage:  ./push_data.sh [--speedtest] [--no-fanout] <name>...      names: url_k16 url_k14 url_k18 url_k20 a9a_np higgs
#   ./push_data.sh --speedtest        measure laptop -> node 0 upload speed and print the time per tarball
#   ./push_data.sh url_k16            first (A0-A2 need it); run `higgs` later in a second terminal while A1-A3 run
# Safe to repeat: a tarball already uploaded and extracted (same sha256) is skipped on every node.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

FANOUT=1; SPEEDTEST=0; NAMES=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --speedtest) SPEEDTEST=1 ;;
    --no-fanout) FANOUT=0 ;;
    -*) die "unknown option $1" ;;
    *) NAMES+=("$1") ;;
  esac; shift
done

tarball()    { echo "$PACKED_DIR/$1.tar.zst"; }
expected_sha() { awk -v f="$1.tar.zst" '$2 == f {print $1}' "$PACKED_DIR/SHA256SUMS"; }
size_mb()    { echo $(( $(stat -c %s "$1") / 1000000 )); }

# ---- upload speed ------------------------------------------------------------------------------
speedtest() {
  local mb=24 t0 t1 rate
  if is_dry; then log "[dry-run] would send $mb MB of random data to node0 and time it"; return 0; fi
  t0=$EPOCHREALTIME
  head -c $((mb * 1000000)) /dev/urandom | ssh "${SSH_OPTS[@]}" "$SSH_USER@${NODE_PUB[0]}" 'cat > /dev/null'
  t1=$EPOCHREALTIME
  rate=$(awk -v mb=$mb -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", mb/(b-a)}')
  log "laptop -> node0 upload: $rate MB/s ($(awk -v r="$rate" 'BEGIN{printf "%.0f", r*8}') Mbit/s)"
  local f
  for f in "$PACKED_DIR"/*.tar.zst; do
    awk -v n="$(basename "$f" .tar.zst)" -v s="$(size_mb "$f")" -v r="$rate" \
      'BEGIN{printf "  %-10s %5d MB  ->  about %.1f min\n", n, s, s/r/60}' >&2
  done
}

# ---- on a node: verify + extract (idempotent) -------------------------------------------------
extract_on_node() {
  local n=$1 name=$2 sha=$3
  ssh_node "$n" "cd $REMOTE_DIR && mkdir -p packed data && \
    if [ \"\$(cat packed/$name.ok 2>/dev/null)\" = '$sha' ]; then echo 'node$n: $name already extracted'; exit 0; fi && \
    echo '$sha  packed/$name.tar.zst' | sha256sum -c --quiet - && \
    tar -I zstd -xf packed/$name.tar.zst -C data && echo '$sha' > packed/$name.ok && echo 'node$n: $name verified + extracted'"
}

# ---- one dataset ------------------------------------------------------------------------------------
upload_to_node0() {
  local name=$1
  ssh_node 0 "mkdir -p $REMOTE_DIR/packed"
  log "uploading $name ($(size_mb "$(tarball "$name")") MB) laptop -> node0"
  RSYNC_FLAGS="--partial --info=progress2" rsync_to_node 0 "$(tarball "$name")" "$REMOTE_DIR/packed/"
}

fanout_tarball_to() {   # from node 0 over the private network, then verify + extract there
  local n=$1 name=$2 sha=$3
  ssh_node 0 "rsync -a --partial -e 'ssh -o StrictHostKeyChecking=accept-new' $REMOTE_DIR/packed/$name.tar.zst ${NODE_PRIV[n]}:$REMOTE_DIR/packed/"
  extract_on_node "$n" "$name" "$sha"
}

push_one() {
  local name=$1 sha n pids=() p failed=0
  [[ -f "$(tarball "$name")" ]] || die "$(tarball "$name") not found (the main chat packs it on the laptop)"
  sha=$(expected_sha "$name"); [[ -n "$sha" ]] || die "no checksum for $name in $PACKED_DIR/SHA256SUMS"
  upload_to_node0 "$name"
  extract_on_node 0 "$name" "$sha"
  ((FANOUT)) || return 0
  for n in "${!NODE_PUB[@]}"; do
    [[ $n == 0 ]] && continue
    ssh_node "$n" "mkdir -p $REMOTE_DIR/packed" ; fanout_tarball_to "$n" "$name" "$sha" & pids+=($!)
  done
  for p in "${pids[@]:-}"; do [[ -n "$p" ]] && { wait "$p" || failed=1; }; done
  return $failed
}

main() {
  need_cmd rsync; need_cmd ssh
  load_nodes
  ((SPEEDTEST)) && speedtest
  local name
  for name in "${NAMES[@]:-}"; do [[ -n "$name" ]] && push_one "$name"; done
  ((SPEEDTEST || ${#NAMES[@]})) || { sed -n '2,8p' "$0"; exit 1; }
  return 0
}
main
