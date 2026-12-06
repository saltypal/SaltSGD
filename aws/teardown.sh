#!/usr/bin/env bash
# Delete everything tagged Project=SaltSGD, then VERIFY nothing billable is left.
# Usage:  ./teardown.sh --yes                   final collect, terminate instances, delete SG + key pair, verify
#         ./teardown.sh --instances-only --yes  terminate instances only (switch xlarge <-> 2xlarge); keeps SG + key
#         ./teardown.sh --verify-only           only check + write results/aws/teardown-check.txt
#         add --no-collect to skip the final collect.sh (only if results are already on the laptop)
# DRY_RUN=1 prints the deletes and still runs the read-only verification.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

YES=0; INSTANCES_ONLY=0; VERIFY_ONLY=0; COLLECT=1
DELETED=()                                 # human-readable list for the report
CHECK_FILE="$RESULTS_DIR/teardown-check.txt"
TAG_FILTER="Name=tag:Project,Values=$PROJECT_TAG"
LIVE_STATES="pending,running,shutting-down,stopping,stopped"

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --yes) YES=1 ;;
      --instances-only) INSTANCES_ONLY=1 ;;
      --verify-only) VERIFY_ONLY=1 ;;
      --no-collect) COLLECT=0 ;;
      *) die "unknown option $1" ;;
    esac; shift
  done
}

# ---- 1. results first -----------------------------------------------------------------------
final_collect() {
  ((COLLECT)) || { log "skipping final collect (--no-collect)"; return 0; }
  [[ -s "$NODES_FILE" ]] || { log "no nodes file: nothing to collect"; return 0; }
  log "final collect: everything must be on the laptop before the nodes disappear"
  "$AWS_DIR/collect.sh" || die "collect failed: fix it (or pass --no-collect if you are sure) before deleting"
}

# ---- 2. instances ---------------------------------------------------------------------------
live_instance_ids() {
  aws ec2 describe-instances --filters "$TAG_FILTER" "Name=instance-state-name,Values=$LIVE_STATES" \
    --query 'Reservations[].Instances[].InstanceId' --output text
}
terminate_instances() {
  local ids; ids=$(live_instance_ids)
  [[ -n "$ids" ]] || { log "no live instances tagged $PROJECT_TAG"; return 0; }
  log "terminating: $ids"
  mutate aws ec2 terminate-instances --instance-ids $ids >/dev/null
  DELETED+=("instances: $ids")
  is_dry || aws ec2 wait instance-terminated --instance-ids $ids
}

# ---- 3. security group, key pair, placement group ---------------------------------------------
delete_security_group() {
  local id tries
  id=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" \
        --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)
  [[ -z "$id" || "$id" == None ]] && { log "no security group $SG_NAME"; return 0; }
  for ((tries = 0; tries < 12; tries++)); do      # the network interfaces take a moment to disappear
    if is_dry; then log "[dry-run] aws ec2 delete-security-group $id"; break; fi
    aws ec2 delete-security-group --group-id "$id" 2>/dev/null && break
    sleep 10
  done
  DELETED+=("security group: $SG_NAME ($id)")
}
delete_key_pair() {
  aws ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1 || { log "no key pair $KEY_NAME"; return 0; }
  mutate aws ec2 delete-key-pair --key-name "$KEY_NAME" >/dev/null
  DELETED+=("key pair: $KEY_NAME")
  [[ -f "$KEY_FILE" ]] && { mutate rm -f "$KEY_FILE"; DELETED+=("local private key file: $KEY_FILE"); }
  return 0
}
delete_placement_group() {
  aws ec2 describe-placement-groups --group-names "$PLACEMENT_GROUP" >/dev/null 2>&1 || return 0
  mutate aws ec2 delete-placement-group --group-name "$PLACEMENT_GROUP"
  DELETED+=("placement group: $PLACEMENT_GROUP")
}
delete_vpc() {
  [[ -n "$(saltsgd_vpc_id)" ]] || return 0
  YES=1 mutate "$AWS_DIR/vpc.sh" delete --yes
  DELETED+=("VPC $VPC_NAME (subnet, route table, internet gateway)")
}
forget_local_state() {
  mutate rm -f "$NODES_FILE" "$STATE_DIR"/hosts_* "$STATE_DIR/mpi_iface" "$STATE_DIR/known_hosts"
}

# ---- 4. verification ---------------------------------------------------------------------------
# check <label> <count> : PASS when count is 0
CHECK_LINES=(); ALL_CLEAN=1
check() {
  local label=$1 count=$2 status=PASS
  [[ "$count" == 0 ]] || { status=FAIL; ALL_CLEAN=0; }
  CHECK_LINES+=("$(printf '%-4s %-58s %s' "$status" "$label" "$count")")
}
count_words() { wc -w <<<"$1" | tr -d ' '; }

verify_instances_and_volumes() {
  check "instances tagged Project=$PROJECT_TAG, not terminated" \
        "$(count_words "$(live_instance_ids)")"
  check "ANY instance in $AWS_REGION, not terminated" \
        "$(count_words "$(aws ec2 describe-instances --filters "Name=instance-state-name,Values=$LIVE_STATES" --query 'Reservations[].Instances[].InstanceId' --output text)")"
  check "EBS volumes in $AWS_REGION (any)" \
        "$(count_words "$(aws ec2 describe-volumes --query 'Volumes[].VolumeId' --output text)")"
}
verify_everything_else() {
  check "Elastic IPs"                "$(count_words "$(aws ec2 describe-addresses --query 'Addresses[].AllocationId' --output text)")"
  check "EBS snapshots owned by us"  "$(count_words "$(aws ec2 describe-snapshots --owner-ids self --query 'Snapshots[].SnapshotId' --output text)")"
  check "AMIs owned by us"           "$(count_words "$(aws ec2 describe-images --owners self --query 'Images[].ImageId' --output text)")"
  check "NAT gateways (not deleted)" "$(count_words "$(aws ec2 describe-nat-gateways --filter Name=state,Values=pending,available,deleting --query 'NatGateways[].NatGatewayId' --output text)")"
  check "security group $SG_NAME"    "$(count_words "$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" --query 'SecurityGroups[].GroupId' --output text)")"
  check "VPC $VPC_NAME"              "$(count_words "$(saltsgd_vpc_id)")"
  check "key pair $KEY_NAME"         "$(count_words "$(aws ec2 describe-key-pairs --filters "Name=key-name,Values=$KEY_NAME" --query 'KeyPairs[].KeyPairId' --output text)")"
  check "placement group $PLACEMENT_GROUP" "$(count_words "$(aws ec2 describe-placement-groups --filters "Name=group-name,Values=$PLACEMENT_GROUP" --query 'PlacementGroups[].GroupId' --output text)")"
}

write_report() {
  local verdict="NOT CLEAN: see FAIL lines above"; ((ALL_CLEAN)) && verdict="CLEAN: nothing billable is left in $AWS_REGION"
  {
    echo "SaltSGD teardown check"
    echo "time:     $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "account:  $(aws sts get-caller-identity --query Account --output text)   region: $AWS_REGION"
    echo
    echo "Deleted by this run:"
    ((${#DELETED[@]})) && printf '  - %s\n' "${DELETED[@]}" || echo "  (nothing: already gone)"
    echo
    echo "Verification (PASS = zero left):"
    printf '  %s\n' "${CHECK_LINES[@]}"
    echo
    echo "Verdict: $verdict"
    echo "(Only $AWS_REGION was used. Final proof of cost: Billing console -> Bills / Cost Explorer, tag Project=$PROJECT_TAG.)"
  } | { if is_dry; then cat; else tee "$CHECK_FILE"; fi; }
  ((ALL_CLEAN))
}

main() {
  need_cmd aws
  parse_args "$@"
  show_identity
  if ((VERIFY_ONLY)); then verify_instances_and_volumes; verify_everything_else; write_report; return; fi
  require_yes
  [[ -s "$NODES_FILE" ]] && load_nodes
  final_collect
  terminate_instances
  if ((INSTANCES_ONLY)); then
    mutate rm -f "$NODES_FILE" "$STATE_DIR"/hosts_* "$STATE_DIR/mpi_iface"
    verify_instances_and_volumes; printf '%s\n' "${CHECK_LINES[@]}" >&2; return
  fi
  delete_security_group; delete_key_pair; delete_placement_group; delete_vpc; forget_local_state
  verify_instances_and_volumes; verify_everything_else; write_report
}
main "$@"
