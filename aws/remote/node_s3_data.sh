#!/usr/bin/env bash
# Runs ON a node (piped by setup_node.sh). Downloads packed datasets from S3, checks sha256, extracts.
#   bash -s -- url_k16:saltsgd-url-... higgs:saltsgd-higgs-...
# Needs: the node's IAM instance profile (read-only S3), REMOTE_DIR, AWS_DEFAULT_REGION. Idempotent.
set -euo pipefail
DATA="$REMOTE_DIR/data"
PACKED="$DATA/packed"
mkdir -p "$PACKED"

ensure_awscli() {   # Ubuntu 24.04 has no awscli package: install it into the project venv
  [[ -x "$REMOTE_DIR/.venv/bin/aws" ]] && return
  "$HOME/.local/bin/uv" pip install -q --python "$REMOTE_DIR/.venv/bin/python" awscli
}

fetch() {   # $1 = dataset name, $2 = bucket
  local name=$1 bucket=$2 file="$1.tar.zst"
  if [[ -f "$DATA/$name/meta.json" ]]; then echo "$name: already there"; return; fi
  "$REMOTE_DIR/.venv/bin/aws" s3 cp --only-show-errors "s3://$bucket/SHA256SUMS" "$PACKED/SHA256SUMS.$bucket"
  "$REMOTE_DIR/.venv/bin/aws" s3 cp --only-show-errors "s3://$bucket/$file" "$PACKED/$file"
  (cd "$PACKED" && grep " $file\$" "SHA256SUMS.$bucket" | sha256sum -c --quiet -)
  command -v zstd >/dev/null || sudo apt-get install -y -q zstd >/dev/null
  tar -I zstd -xf "$PACKED/$file" -C "$DATA"
  rm -f "$PACKED/$file"
  echo "$name: downloaded, checked, extracted ($(du -sh "$DATA/$name" | cut -f1))"
}

ensure_awscli
for pair in "$@"; do fetch "${pair%%:*}" "${pair#*:}"; done
