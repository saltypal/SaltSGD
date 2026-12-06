#!/usr/bin/env bash
# Make / remove the SaltSGD VPC: VPC + internet gateway + one public subnet + route table. All free (no NAT gateway).
# Usage:  ./vpc.sh create --yes     (idempotent: reuses pieces that already exist)
#         ./vpc.sh delete --yes     (needs the instances and the security group gone first; teardown.sh calls it)
#         ./vpc.sh show             (read only)
# DRY_RUN=1 prints the steps only.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

YES=0
tags() { echo "ResourceType=$1,Tags=[{Key=Project,Value=$PROJECT_TAG},{Key=Name,Value=$2}]"; }

# ---- AZ: same rule as launch.sh (first AZ that offers NODE_TYPE) ------------------------------
pick_az() {
  AZ=$(aws ec2 describe-instance-type-offerings --location-type availability-zone \
        --filters "Name=instance-type,Values=$NODE_TYPE" \
        --query 'sort_by(InstanceTypeOfferings,&Location)[0].Location' --output text)
  log "AZ $AZ"
}

# ---- create: each step reuses what exists -------------------------------------------------------
ensure_vpc() {
  VPC_ID=$(saltsgd_vpc_id)
  if [[ -z "$VPC_ID" ]]; then
    log "creating VPC $VPC_NAME ($VPC_CIDR)"
    VPC_ID=$(mutate aws ec2 create-vpc --cidr-block "$VPC_CIDR" --tag-specifications "$(tags vpc "$VPC_NAME")" \
              --query Vpc.VpcId --output text) || true
    VPC_ID=${VPC_ID:-vpc-dryrun}
  else log "reusing VPC $VPC_ID"; fi
  # nodes need DNS names inside the VPC and public IPs for ssh from the laptop
  mutate aws ec2 modify-vpc-attribute --vpc-id "$VPC_ID" --enable-dns-support '{"Value":true}'
  mutate aws ec2 modify-vpc-attribute --vpc-id "$VPC_ID" --enable-dns-hostnames '{"Value":true}'
}

ensure_igw() {
  IGW_ID=$(saltsgd_igw_id)
  if [[ -z "$IGW_ID" ]]; then
    log "creating internet gateway"
    IGW_ID=$(mutate aws ec2 create-internet-gateway --tag-specifications "$(tags internet-gateway "$VPC_NAME-igw")" \
              --query InternetGateway.InternetGatewayId --output text) || true
    IGW_ID=${IGW_ID:-igw-dryrun}
    mutate aws ec2 attach-internet-gateway --internet-gateway-id "$IGW_ID" --vpc-id "$VPC_ID"
  else log "reusing internet gateway $IGW_ID"; fi
}

ensure_subnet() {
  SUBNET_ID=$(saltsgd_subnet_id)
  if [[ -z "$SUBNET_ID" ]]; then
    log "creating subnet $SUBNET_CIDR in $AZ"
    SUBNET_ID=$(mutate aws ec2 create-subnet --vpc-id "$VPC_ID" --cidr-block "$SUBNET_CIDR" --availability-zone "$AZ" \
                 --tag-specifications "$(tags subnet "$VPC_NAME-subnet")" --query Subnet.SubnetId --output text) || true
    SUBNET_ID=${SUBNET_ID:-subnet-dryrun}
  else log "reusing subnet $SUBNET_ID"; fi
  mutate aws ec2 modify-subnet-attribute --subnet-id "$SUBNET_ID" --map-public-ip-on-launch
}

ensure_route() {
  local rt
  rt=$(find_by_name describe-route-tables "$VPC_NAME-rt" 'RouteTables[0].RouteTableId')
  if [[ -z "$rt" ]]; then
    log "creating route table with 0.0.0.0/0 -> internet gateway"
    rt=$(mutate aws ec2 create-route-table --vpc-id "$VPC_ID" --tag-specifications "$(tags route-table "$VPC_NAME-rt")" \
          --query RouteTable.RouteTableId --output text) || true
    rt=${rt:-rtb-dryrun}
    mutate aws ec2 create-route --route-table-id "$rt" --destination-cidr-block 0.0.0.0/0 --gateway-id "$IGW_ID" >/dev/null
    mutate aws ec2 associate-route-table --route-table-id "$rt" --subnet-id "$SUBNET_ID" >/dev/null
  else log "reusing route table $rt"; fi
}

cmd_create() { require_yes; pick_az; ensure_vpc; ensure_igw; ensure_subnet; ensure_route
               log "VPC ready: $VPC_ID, subnet $SUBNET_ID ($AZ). launch.sh will use it automatically."; }

# ---- delete: reverse order; only our tagged pieces ----------------------------------------------
cmd_delete() {
  require_yes
  local vpc igw rt assoc
  vpc=$(saltsgd_vpc_id); [[ -n "$vpc" ]] || { log "no VPC $VPC_NAME: nothing to delete"; return 0; }
  rt=$(find_by_name describe-route-tables "$VPC_NAME-rt" 'RouteTables[0].RouteTableId')
  if [[ -n "$rt" ]]; then
    for assoc in $(aws ec2 describe-route-tables --route-table-ids "$rt" \
                   --query 'RouteTables[0].Associations[?!Main].RouteTableAssociationId' --output text); do
      mutate aws ec2 disassociate-route-table --association-id "$assoc"
    done
    mutate aws ec2 delete-route-table --route-table-id "$rt"
  fi
  local sn; sn=$(saltsgd_subnet_id); [[ -z "$sn" ]] || mutate aws ec2 delete-subnet --subnet-id "$sn"
  igw=$(saltsgd_igw_id)
  if [[ -n "$igw" ]]; then
    mutate aws ec2 detach-internet-gateway --internet-gateway-id "$igw" --vpc-id "$vpc"
    mutate aws ec2 delete-internet-gateway --internet-gateway-id "$igw"
  fi
  mutate aws ec2 delete-vpc --vpc-id "$vpc"
  log "deleted VPC $vpc and its subnet, route table and internet gateway"
}

cmd_show() { log "VPC: $(saltsgd_vpc_id || true) | subnet: $(saltsgd_subnet_id || true) | igw: $(saltsgd_igw_id || true)"; }

main() {
  need_cmd aws
  local cmd=${1:-show}; shift || true
  [[ "${1:-}" == --yes ]] && YES=1
  show_identity
  case "$cmd" in create) cmd_create ;; delete) cmd_delete ;; show) cmd_show ;; *) die "usage: vpc.sh create|delete|show [--yes]" ;; esac
}
main "$@"
