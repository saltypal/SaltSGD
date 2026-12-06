#!/usr/bin/env bash
# Launch the SaltSGD cluster (key pair, security group, N instances) and write state/nodes.tsv.
# Usage:  ./launch.sh [--count N] [--type TYPE] [--add] [--yes]   (DRY_RUN=1 ./launch.sh  = print only)
#         AMI_ID=ami-... VOLUME_GB=30 ./launch.sh --add --count 6 --yes   (more nodes from our image)
# BILLABLE. Pass --yes only after the student said yes in chat.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

YES=0; ADD=0

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --count) NODE_COUNT=$2; shift 2 ;;
      --type)  NODE_TYPE=$2;  shift 2 ;;
      --add)   ADD=1; shift ;;
      --yes)   YES=1; shift ;;
      *) die "unknown option $1" ;;
    esac
  done
}

show_plan() {
  local price; price=$(price_per_node_hour "$NODE_TYPE")
  log "region $AWS_REGION | $NODE_COUNT x $NODE_TYPE | ${VOLUME_GB} GB gp3 | self-terminate after ${MAX_LIFETIME_MIN} min"
  awk -v n="$NODE_COUNT" -v p="$price" 'BEGIN{printf "[plan] about %.2f USD per hour for the whole cluster (%.5f per node-hour)\n", n*p, p}' >&2
}

refuse_if_already_launched() {
  if [[ -s "$NODES_FILE" && "$ADD" != 1 ]]; then
    die "$NODES_FILE exists: a cluster is already launched. Use --add for more nodes, or ./teardown.sh --instances-only --yes first."
  fi
  return 0
}

# ---- network pieces -------------------------------------------------------------
# Use our own VPC (./vpc.sh create) when it exists, otherwise the account's default VPC.
default_vpc() {
  VPC_ID=$(saltsgd_vpc_id)
  if [[ -n "$VPC_ID" ]]; then log "using our VPC $VPC_ID ($VPC_NAME)"; return 0; fi
  VPC_ID=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
  log "own VPC not found: using the default VPC $VPC_ID"
}

# One AZ only: the first AZ that offers NODE_TYPE, with its default subnet.
pick_subnet() {
  SUBNET_ID=$(saltsgd_subnet_id)
  if [[ -n "$SUBNET_ID" ]]; then log "subnet $SUBNET_ID (from $VPC_NAME)"; return 0; fi
  AZ=$(aws ec2 describe-instance-type-offerings --location-type availability-zone \
        --filters "Name=instance-type,Values=$NODE_TYPE" \
        --query 'sort_by(InstanceTypeOfferings,&Location)[0].Location' --output text)
  SUBNET_ID=$(aws ec2 describe-subnets \
        --filters "Name=vpc-id,Values=$VPC_ID" "Name=availability-zone,Values=$AZ" Name=default-for-az,Values=true \
        --query 'Subnets[0].SubnetId' --output text)
  log "AZ $AZ, subnet $SUBNET_ID"
}

my_public_ip() { curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]'; }

# Add a rule, ignoring "already exists".
allow() {
  local out
  out=$(aws ec2 authorize-security-group-ingress --group-id "$SG_ID" "$@" 2>&1) \
    || [[ "$out" == *InvalidPermission.Duplicate* ]] || die "$out"
}

create_sg() {
  aws ec2 create-security-group --group-name "$SG_NAME" --vpc-id "$VPC_ID" \
    --description "SaltSGD MPI cluster" \
    --tag-specifications "ResourceType=security-group,Tags=[{Key=Project,Value=$PROJECT_TAG},{Key=Name,Value=$SG_NAME}]" \
    --query GroupId --output text
}

open_ports() {
  local ip; ip=$(my_public_ip)
  log "SSH allowed from $ip/32 only; all traffic allowed inside $SG_NAME"
  allow --protocol tcp --port 22 --cidr "$ip/32"
  allow --ip-permissions "IpProtocol=-1,UserIdGroupPairs=[{GroupId=$SG_ID}]"
}

ensure_security_group() {
  SG_ID=$(aws ec2 describe-security-groups \
        --filters "Name=group-name,Values=$SG_NAME" "Name=vpc-id,Values=$VPC_ID" \
        --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)
  [[ "$SG_ID" == None ]] && SG_ID=""
  if [[ -z "$SG_ID" ]]; then
    log "creating security group $SG_NAME"
    SG_ID=$(mutate create_sg) || true
    SG_ID=${SG_ID:-sg-dryrun}
  else
    log "reusing security group $SG_ID"
  fi
  if is_dry; then log "[dry-run] open_ports (ssh from my ip, self-traffic)"; else open_ports; fi
}

# ---- key pair ---------------------------------------------------------------------
create_key_pair() {
  mkdir -p "$(dirname "$KEY_FILE")"
  ( umask 077
    aws ec2 create-key-pair --key-name "$KEY_NAME" --key-type ed25519 \
      --tag-specifications "ResourceType=key-pair,Tags=[{Key=Project,Value=$PROJECT_TAG}]" \
      --query KeyMaterial --output text > "$KEY_FILE" )
  chmod 600 "$KEY_FILE"
  log "private key saved to $KEY_FILE (never printed)"
}

ensure_key_pair() {
  if aws ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
    [[ -f "$KEY_FILE" ]] || die "key pair $KEY_NAME exists in AWS but $KEY_FILE is missing: delete the key pair (teardown.sh) and retry"
    log "reusing key pair $KEY_NAME"
  else
    log "creating key pair $KEY_NAME"
    mutate create_key_pair
  fi
}

# ---- instances --------------------------------------------------------------------
resolve_ami() {        # AMI_ID=ami-... ./launch.sh  uses our own node image (code + venv + data ready)
  if [[ -n "${AMI_ID:-}" ]]; then log "AMI $AMI_ID (our node image)"; return 0; fi
  AMI_ID=$(aws ssm get-parameter --name "$AMI_SSM_PARAM" --query Parameter.Value --output text)
  log "AMI $AMI_ID (Ubuntu 24.04 amd64)"
}

user_data() { printf '#!/bin/bash\nshutdown -P +%s\n' "$MAX_LIFETIME_MIN"; }

run_instances() {
  local tags="{Key=Project,Value=$PROJECT_TAG},{Key=Name,Value=$NODE_NAME_PREFIX}"
  INSTANCE_IDS=$(mutate aws ec2 run-instances \
      --image-id "$AMI_ID" --instance-type "$NODE_TYPE" --count "$NODE_COUNT" \
      --key-name "$KEY_NAME" --security-group-ids "$SG_ID" --subnet-id "$SUBNET_ID" \
      --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$VOLUME_GB,VolumeType=gp3,DeleteOnTermination=true}" \
      --metadata-options HttpTokens=required,HttpEndpoint=enabled,HttpPutResponseHopLimit=2 \
      --instance-initiated-shutdown-behavior terminate \
      --user-data "$(user_data)" \
      --tag-specifications "ResourceType=instance,Tags=[$tags]" "ResourceType=volume,Tags=[$tags]" \
      --query 'Instances[].InstanceId' --output text) || true
  INSTANCE_IDS=${INSTANCE_IDS:-i-dryrun}
  log "launched: $INSTANCE_IDS"
}

wait_until_ready() {
  is_dry && { log "[dry-run] would wait for instance-status-ok"; return 0; }
  log "waiting for status checks (about 2 minutes)..."
  aws ec2 wait instance-status-ok --instance-ids $INSTANCE_IDS
}

# state/nodes.tsv: index, instance id, public ip, private ip, type; also name each new node.
write_nodes_file() {
  is_dry && { log "[dry-run] would write $NODES_FILE and name nodes ${NODE_NAME_PREFIX}-0.."; return 0; }
  local first=0 new="$STATE_DIR/nodes.new"
  [[ -s "$NODES_FILE" ]] && first=$(wc -l < "$NODES_FILE")
  aws ec2 describe-instances --instance-ids $INSTANCE_IDS \
    --query 'sort_by(Reservations[].Instances[],&AmiLaunchIndex)[].[InstanceId,PublicIpAddress,PrivateIpAddress,InstanceType]' \
    --output text | awk -F'\t' -v s="$first" 'BEGIN{OFS="\t"} {print NR-1+s,$1,$2,$3,$4}' > "$new"
  local i id _
  while IFS=$'\t' read -r i id _; do
    aws ec2 create-tags --resources "$id" --tags "Key=Name,Value=${NODE_NAME_PREFIX}-$i"
  done < "$new"
  cat "$new" >> "$NODES_FILE"; rm -f "$new"
  log "wrote $NODES_FILE"; cat "$NODES_FILE" >&2
}

main() {
  need_cmd aws; need_cmd curl
  parse_args "$@"
  show_identity
  show_plan
  require_yes
  refuse_if_already_launched
  default_vpc; pick_subnet
  ensure_key_pair; ensure_security_group
  resolve_ami; run_instances
  wait_until_ready; write_nodes_file
  load_nodes; wait_for_ssh
  log "cluster ready. Next: ./setup_node.sh all"
}
main "$@"
