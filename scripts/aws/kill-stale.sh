#!/bin/bash
# Watchdog: terminate any evolmoves-tagged instances that have been
# running for more than MAX_AGE_HOURS, and any sky clusters whose
# status is stale.  Safe to invoke at any time.
#
# Usage:  scripts/aws/kill-stale.sh [hours]
# Default hours:  6  (clusters older than this get killed)

set -euo pipefail

PROFILE="${AWS_PROFILE:-tkf-gpu}"
REGION="${AWS_REGION:-us-east-1}"
MAX_AGE_HOURS="${1:-6}"

NOW=$(date -u +%s)
CUTOFF=$((NOW - MAX_AGE_HOURS * 3600))

echo "=== kill-stale (cutoff: ${MAX_AGE_HOURS}h ago) ==="

# Pull all evolmoves-tagged EC2 instances and their launch times.
mapfile -t instances < <(aws --profile "$PROFILE" --region "$REGION" \
  ec2 describe-instances \
  --filters "Name=instance-state-name,Values=running,pending,stopping" \
            "Name=tag:Project,Values=evolmoves" \
  --query 'Reservations[].Instances[].[InstanceId,LaunchTime,Tags[?Key==`Name`].Value|[0]]' \
  --output text)

stale_ids=()
for row in "${instances[@]:-}"; do
  [ -z "$row" ] && continue
  iid=$(echo "$row" | awk '{print $1}')
  launch=$(echo "$row" | awk '{print $2}')
  name=$(echo "$row" | awk '{print $3}')
  # parse ISO-8601 launch time to epoch
  ts=$(python3 -c "from datetime import datetime; print(int(datetime.fromisoformat('$launch'.replace('Z','+00:00')).timestamp()))")
  age=$((NOW - ts))
  age_h=$(( age / 3600 ))
  if [ "$ts" -lt "$CUTOFF" ]; then
    echo "STALE: $iid ($name) — age ${age_h}h, terminating"
    stale_ids+=("$iid")
  else
    echo "OK:    $iid ($name) — age ${age_h}h"
  fi
done

if [ "${#stale_ids[@]}" -gt 0 ]; then
  echo "Terminating ${#stale_ids[@]} stale instance(s)..."
  aws --profile "$PROFILE" --region "$REGION" \
    ec2 terminate-instances --instance-ids "${stale_ids[@]}"
fi

echo "=== done ==="
