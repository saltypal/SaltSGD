#!/usr/bin/env bash
# Shared settings for every aws/*.sh script. Edit values HERE only.
# Any value can also be overridden from the shell, e.g.  NODE_COUNT=2 ./launch.sh

AWS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$AWS_DIR")"
export PATH="$HOME/.local/bin:$PATH"

# ---- account / region -------------------------------------------------------
export AWS_PROFILE="${AWS_PROFILE:-saltsgd}"
export AWS_REGION="${AWS_REGION:-ap-southeast-2}"
export AWS_DEFAULT_REGION="$AWS_REGION"
export AWS_PAGER=""
PROJECT_TAG="SaltSGD"                       # every resource gets Project=SaltSGD

# ---- the cluster ------------------------------------------------------------
NODE_TYPE="${NODE_TYPE:-m7i-flex.large}"    # 2 vCPU = 1 physical core + hyper-thread, 8 GiB (Free Plan allows only *.large)
NODE_COUNT="${NODE_COUNT:-8}"               # quota 16 vCPU = 8 x large
CORES_PER_NODE="${CORES_PER_NODE:-2}"       # ranks per node = 2 vCPU (hyper-threads of 1 core; say so in the report)
VOLUME_GB="${VOLUME_GB:-50}"                # gp3; room for url_k* + HIGGS + a temporary swap file
MAX_LIFETIME_MIN="${MAX_LIFETIME_MIN:-240}" # safety net: a node shuts itself down (= terminates) after this
AMI_SSM_PARAM="/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"

# ---- names ------------------------------------------------------------------
KEY_NAME="${KEY_NAME:-SaltSGD_key}"           # made by hand in the console (RSA, .pem)
KEY_FILE="$HOME/.ssh/saltsgd-key.pem"
SG_NAME="saltsgd-sg"
PLACEMENT_GROUP="saltsgd-pg"                # only deleted at teardown if it exists (c7i-flex has no cluster PG)
NODE_NAME_PREFIX="saltsgd-node"
VPC_NAME="saltsgd-vpc"                      # own VPC made by vpc.sh (free); launch.sh uses it when it exists
VPC_CIDR="10.20.0.0/16"
SUBNET_CIDR="10.20.1.0/27"                  # one subnet in one AZ: all nodes close together
NETWORK_FILE="$AWS_DIR/state/network.txt"   # vpc=... / subnet=... of the hand-made network (wins over name lookup)

# ---- on the nodes -----------------------------------------------------------
SSH_USER="ubuntu"
REMOTE_DIR="/home/ubuntu/SaltSGD"           # same absolute path on every node (MPICH needs it)
MPI_PORT_BASE_DIR="$REMOTE_DIR"

# ---- laptop-side state ------------------------------------------------------
STATE_DIR="$AWS_DIR/state"
NODES_FILE="$STATE_DIR/nodes.tsv"           # index, instance id, public ip, private ip, type
RESULTS_DIR="$PROJECT_DIR/results/aws"
LOG_DIR="$RESULTS_DIR/logs"

# ---- software pins (same as the laptop .venv) -------------------------------
TORCH_VER="2.15.0"
MPICH_VER="5.0.2"
MPI4PY_VER="4.1.2"

# ---- code: nodes git clone / pull this public repo (empty = rsync from the laptop instead)
REPO_URL="${REPO_URL:-https://github.com/saltypal/SaltSGD.git}"
REPO_BRANCH="${REPO_BRANCH:-main}"

# ---- data in S3 (prepared + packed on the laptop; nodes download with an instance profile, no keys)
ACCOUNT_SUFFIX="993188967609"
S3_URL_BUCKET="saltsgd-url-$ACCOUNT_SUFFIX"      # url_k*.tar.zst, a9a_np.tar.zst, SHA256SUMS
S3_HIGGS_BUCKET="saltsgd-higgs-$ACCOUNT_SUFFIX"  # higgs.tar.zst, SHA256SUMS
bucket_of() { [[ $1 == higgs ]] && echo "$S3_HIGGS_BUCKET" || echo "$S3_URL_BUCKET"; }

# ---- data: prepared + packed on the laptop (data/packed/*.tar.zst + SHA256SUMS), uploaded by push_data.sh
PACKED_DIR="$PROJECT_DIR/data/packed"
DATA_PUSH_DEFAULT="a9a_np url_k16"          # pushed by `setup_node.sh data`; add url_k14 url_k18 url_k20 higgs later

# ---- copy-to-nodes rules (the main chat owns the code; we only copy it) ------
CODE_EXCLUDES=(.venv/ data/ _archive/ results/ report/ figures/ explainer/ aws/state/ __pycache__/ '*.pyc' '*.docx' '.git/')

# ---- trainer defaults used by the matrices (override: LR_URL=0.2 ./run_aws.sh ...)
LR_URL="${LR_URL:-0.5}"                     # best of 0.05/0.1/0.2/0.5 in laptop L1
LR_HIGGS="${LR_HIGGS:-0.1}"
MAX_TIME="${MAX_TIME:-300}"                 # per-run cap in seconds (A1 uses 900)

# ---- prices (USD per node-hour, On-Demand Linux, Sydney, read 6 Dec 2026) ----
price_per_node_hour() {
  case "${1:-$NODE_TYPE}" in
    m7i-flex.large)   echo 0.1197 ;;
    c7i-flex.large)   echo 0.11072 ;;
    c7i-flex.xlarge)  echo 0.22145 ;;
    c7i-flex.2xlarge) echo 0.44289 ;;
    *)                echo 0 ;;
  esac
}

# ---- ssh --------------------------------------------------------------------
SSH_OPTS=(-i "$KEY_FILE" -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$STATE_DIR/known_hosts"
          -o ServerAliveInterval=30 -o ConnectTimeout=10 -o LogLevel=ERROR)
RSYNC_SSH="ssh ${SSH_OPTS[*]}"
