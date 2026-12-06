#!/usr/bin/env bash
# Runs ON a node (piped over ssh by setup_node.sh install). Installs build tools, uv and the Python env.
# Needs env: REMOTE_DIR TORCH_VER MPICH_VER MPI4PY_VER
set -euo pipefail
: "${REMOTE_DIR:?}" "${TORCH_VER:?}" "${MPICH_VER:?}" "${MPI4PY_VER:?}"

install_system_packages() {
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential rsync zstd curl
}

install_uv() {
  command -v uv >/dev/null 2>&1 || [[ -x "$HOME/.local/bin/uv" ]] || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
}

make_venv() {
  mkdir -p "$REMOTE_DIR"; cd "$REMOTE_DIR"
  [[ -x .venv/bin/python ]] || uv venv -p 3.12 .venv
}

install_python_packages() {
  uv pip install --python .venv/bin/python "torch==$TORCH_VER" --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python .venv/bin/python "mpich==$MPICH_VER" "mpi4py==$MPI4PY_VER" numpy scipy scikit-learn pandas matplotlib
}

report_versions() {
  .venv/bin/python -c "import torch, mpi4py, numpy, sys; print('python', sys.version.split()[0], '| torch', torch.__version__, '| mpi4py', mpi4py.__version__, '| numpy', numpy.__version__)"
  .venv/bin/mpirun --version | head -2
}

install_system_packages; install_uv; make_venv; install_python_packages; report_versions
echo "node_install OK on $(hostname)"
