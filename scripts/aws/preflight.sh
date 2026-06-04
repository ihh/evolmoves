#!/bin/bash
# Pre-flight safety check.  Run before launching new spot clusters.
# Lists any currently-running evolmoves-tagged instances + the current
# month's spend, and aborts with a non-zero exit if either crosses a
# threshold.
#
# Usage:  scripts/aws/preflight.sh
# Exit:   0 if safe to launch, 1 otherwise.

set -euo pipefail

PROFILE="${AWS_PROFILE:-tkf-gpu}"
REGION="${AWS_REGION:-us-east-1}"
ACCOUNT_ID="${AWS_ACCOUNT_ID:-618647024028}"

MAX_RUNNING_CLUSTERS="${MAX_RUNNING_CLUSTERS:-16}"   # abort if more than this
MAX_MONTHLY_SPEND="${MAX_MONTHLY_SPEND:-350}"        # USD; abort if month-to-date > this
                                                     # (budget is $400; leave headroom)

echo "=== AWS pre-flight check (profile=${PROFILE}, region=${REGION}) ==="

# --- 1. Running instances tagged Project=evolmoves -------------------------
running=$(aws --profile "$PROFILE" --region "$REGION" ec2 describe-instances \
  --filters "Name=instance-state-name,Values=running,pending" \
            "Name=tag:Project,Values=evolmoves" \
  --query 'Reservations[].Instances[].[InstanceId,InstanceType,LaunchTime,Tags[?Key==`Name`].Value|[0]]' \
  --output text 2>&1 | grep -v "^$" || true)

running_count=$(echo -n "$running" | grep -c "^i-" || true)
echo "Running evolmoves instances: $running_count"
[ -n "$running" ] && echo "$running" | head -20

if [ "$running_count" -ge "$MAX_RUNNING_CLUSTERS" ]; then
  echo "ABORT: already $running_count instances running (cap=$MAX_RUNNING_CLUSTERS)"
  exit 1
fi

# --- 2. Month-to-date spend on the budget ----------------------------------
spend=$(aws --profile "$PROFILE" --region "$REGION" \
  budgets describe-budget --account-id "$ACCOUNT_ID" \
  --budget-name tkf-mixdom-gpu-monthly \
  --query 'Budget.CalculatedSpend.ActualSpend.Amount' --output text 2>&1 || echo "ERROR")

if [ "$spend" = "ERROR" ]; then
  echo "WARN: could not fetch budget spend; continuing without that check"
else
  echo "Month-to-date spend: \$${spend} (cap=\$${MAX_MONTHLY_SPEND})"
  # bash arithmetic on floats is awkward; use python
  over=$(python3 -c "print(1 if float('$spend') > $MAX_MONTHLY_SPEND else 0)")
  if [ "$over" = "1" ]; then
    echo "ABORT: month-to-date spend \$${spend} exceeds cap \$${MAX_MONTHLY_SPEND}"
    exit 1
  fi
fi

# --- 3. Sky clusters ------------------------------------------------------
echo "Sky cluster status:"
sky status 2>&1 | head -30 || echo "(sky status failed; non-fatal)"

echo "=== pre-flight OK ==="
