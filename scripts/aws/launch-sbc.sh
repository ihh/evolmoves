#!/bin/bash
# Launch one spot EC2 instance to run a single SBC (simulation-based
# calibration) test on AWS.  Tier 1.6 of doc/plans/experimental-plan.md.
#
# Usage:  scripts/aws/launch-sbc.sh <jest-test-pattern> [<region>]
#         scripts/aws/launch-sbc.sh _ultrastat_sbc_long_mixed
#         scripts/aws/launch-sbc.sh _ultrastat_sbc_long
#
# The pattern is passed verbatim to `jest --testPathPattern=`.  The
# test runs under `--runInBand` to avoid Jest's worker forking (the
# SBC runner is already CPU-bound; no benefit to parallel workers).
#
# Same three-layer failsafe as launch-config.sh:
#  1. EXIT trap → upload logs + shutdown -h now
#  2. InstanceInitiatedShutdownBehavior=terminate
#  3. /etc/cron.d/evolmoves-watchdog poweroff after MAX_RUN_SECONDS + 30min
#
# Outputs:
#   s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/<pattern>/<ts>/
#     stdout.log, stderr.log, user-data.log

set -euo pipefail

PATTERN="${1:?usage: launch-sbc.sh <jest-test-pattern> [<region>]}"
REGION="${2:-us-east-1}"

# --- AWS env: scrub stale creds, force tkf-gpu profile ---------------------
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE="${AWS_PROFILE:-tkf-gpu}"
export AWS_DEFAULT_REGION="$REGION"

caller=$(aws sts get-caller-identity --output text --query 'Account')
if [ "$caller" != "618647024028" ]; then
  echo "ABORT: aws sts get-caller-identity returns account=$caller, expected 618647024028" >&2
  exit 1
fi

# --- Resource constants ----------------------------------------------------
BUCKET="tkf-mixdom-gpu-618647024028"
PREFIX="evolmoves/sbc"
INSTANCE_TYPE_CANDIDATES=(
  c6i.4xlarge   c5.4xlarge   c6a.4xlarge   c7i.4xlarge
  m6i.4xlarge   m5.4xlarge   m6a.4xlarge   m7i.4xlarge
)
INSTANCE_PROFILE="skypilot-v1"
SECURITY_GROUP="sg-01891e62463ce1302"
SPOT_MAX_PRICE="0.40"
# SBC long suite is ~45-60min per the test docstring; allow 2h hard cap.
MAX_RUN_SECONDS="7200"

# --- AMI lookup ------------------------------------------------------------
AMI=$(aws ec2 describe-images --region "$REGION" --owners 099720109477 \
  --filters \
    "Name=name,Values=ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*" \
    "Name=state,Values=available" \
    "Name=architecture,Values=x86_64" \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
echo "AMI: $AMI"

# --- Bundle working tree ---------------------------------------------------
TS=$(date -u +%Y%m%dT%H%M%SZ)
TARBALL_KEY="evolmoves/repo-bundles/evolmoves-${TS}.tar.gz"
echo "Bundling working tree..."
tar -C /Users/yam/evolmoves -czf - \
  --exclude=node_modules --exclude=.git --exclude='*.tar.gz' \
  --exclude='/tmp' --exclude='ts/experiments/benchmarks/results' \
  . \
  | aws s3 cp - "s3://${BUCKET}/${TARBALL_KEY}" --no-progress
echo "  → s3://${BUCKET}/${TARBALL_KEY}"

# Sanitize the pattern for use as an S3 path component (strip slashes, etc.)
SAFE_PATTERN="$(echo "$PATTERN" | tr -c '[:alnum:]_-' '_')"

# --- Compose user-data -----------------------------------------------------
USER_DATA=$(mktemp)
trap 'rm -f "$USER_DATA"' EXIT

cat > "$USER_DATA" <<USERDATA
#!/bin/bash
# evolmoves SBC user-data — for pattern ${PATTERN}, launched ${TS}
set -o pipefail
exec > >(tee /var/log/evolmoves-user-data.log) 2>&1
echo "=== user-data start: \$(date -u +%FT%TZ) ==="
echo "instance-id: \$(curl -s --max-time 3 http://169.254.169.254/latest/meta-data/instance-id || echo ?)"

S3_OUT="s3://${BUCKET}/${PREFIX}/${SAFE_PATTERN}/${TS}"

# === Install aws CLI first (Ubuntu base AMI lacks it) =====================
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y curl ca-certificates gnupg awscli
aws --version

push_log() {
  aws s3 cp /var/log/evolmoves-user-data.log "\$S3_OUT/user-data.log" --no-progress 2>/dev/null || true
}
push_log

upload_logs_and_die() {
  local rc=\$?
  echo "=== exiting (rc=\$rc) at \$(date -u +%FT%TZ); uploading logs and powering off ==="
  if [ -d /tmp/evolmoves-out ]; then
    aws s3 cp /tmp/evolmoves-out "\$S3_OUT" --recursive --no-progress || true
  fi
  push_log
  /sbin/shutdown -h now
}
trap upload_logs_and_die EXIT

SHUTDOWN_AT=\$(( \$(date +%s) + ${MAX_RUN_SECONDS} + 1800 ))
echo "*/2 * * * * root [ \\\$(date +%s) -gt \$SHUTDOWN_AT ] && /sbin/shutdown -h now" \\
  > /etc/cron.d/evolmoves-watchdog
chmod 644 /etc/cron.d/evolmoves-watchdog

# === Setup: Node 20 + repo ================================================
curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
apt-get install -y nodejs
node --version
push_log

mkdir -p /opt/evolmoves /tmp/evolmoves-out
cd /opt/evolmoves
echo "=== downloading repo tarball ==="
aws s3 cp "s3://${BUCKET}/${TARBALL_KEY}" - | tar -xz
ls -la | head -10
push_log

echo "=== npm install ==="
npm install 2>&1 | tail -20
push_log

# === Run the SBC test ======================================================
# jest's --testPathPattern doesn't traverse the _stat default-exclude
# in jest.config.mjs, so we must explicitly point it at the test path.
echo "=== jest --testPathPattern=${PATTERN} (cap ${MAX_RUN_SECONDS}s) ==="
timeout ${MAX_RUN_SECONDS} \\
  ./node_modules/.bin/jest \\
  --runInBand --testTimeout=7200000 \\
  --testPathPattern="${PATTERN}" \\
  --testPathIgnorePatterns='[]' \\
  >  /tmp/evolmoves-out/stdout.log \\
  2> /tmp/evolmoves-out/stderr.log
rc=\$?
echo "=== jest exit status: \$rc ==="
push_log

echo "--- last 80 lines of stdout ---"
tail -80 /tmp/evolmoves-out/stdout.log 2>/dev/null || true
echo "--- last 80 lines of stderr ---"
tail -80 /tmp/evolmoves-out/stderr.log 2>/dev/null || true

echo "=== user-data done at \$(date -u +%FT%TZ) (rc=\$rc) ==="
exit \$rc
USERDATA

# --- Launch with instance-type fallback -----------------------------------
NAME="evolmoves-sbc-${SAFE_PATTERN}-${TS}"
INSTANCE_ID=""
for INSTANCE_TYPE in "${INSTANCE_TYPE_CANDIDATES[@]}"; do
  echo "Trying ${INSTANCE_TYPE} spot in ${REGION}..."
  set +e
  out=$(aws ec2 run-instances \
    --region "$REGION" --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
    --security-group-ids "$SECURITY_GROUP" \
    --iam-instance-profile "Name=${INSTANCE_PROFILE}" \
    --instance-initiated-shutdown-behavior terminate \
    --instance-market-options "MarketType=spot,SpotOptions={MaxPrice=${SPOT_MAX_PRICE},InstanceInterruptionBehavior=terminate,SpotInstanceType=one-time}" \
    --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":30,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=evolmoves},{Key=Workload,Value=sbc},{Key=Pattern,Value=${PATTERN}},{Key=Name,Value=${NAME}},{Key=InstanceType,Value=${INSTANCE_TYPE}}]" \
    --user-data "file://${USER_DATA}" \
    --query 'Instances[0].InstanceId' --output text 2>&1)
  rc=$?
  set -e
  if [ $rc -eq 0 ] && [[ "$out" == i-* ]]; then
    INSTANCE_ID="$out"
    echo "  ✓ launched ${INSTANCE_TYPE} as ${INSTANCE_ID}"
    break
  else
    echo "  ✗ ${INSTANCE_TYPE} unavailable: $(echo "$out" | head -1)"
  fi
done

if [ -z "$INSTANCE_ID" ]; then
  echo "ABORT: no spot capacity in any candidate type in ${REGION}" >&2
  exit 1
fi

echo ""
echo "  Instance ID:  ${INSTANCE_ID}"
echo "  Output S3:    s3://${BUCKET}/${PREFIX}/${SAFE_PATTERN}/${TS}/"
echo ""
echo "Tail logs:"
echo "  aws s3 cp s3://${BUCKET}/${PREFIX}/${SAFE_PATTERN}/${TS}/user-data.log -"
