#!/bin/bash
# Launch one spot EC2 instance to run a single recovery-harness config.
#
# Usage:  scripts/aws/launch-config.sh <config-name> [<aws-region>]
#         scripts/aws/launch-config.sh survey-E2c-8leaf-k0.9-no-ladder
#
# Failsafes (three independent layers):
#  1. user-data wraps the harness in `timeout 14400` (4h hard wall-clock cap)
#     and `trap 'shutdown -h now' EXIT` so any exit path powers off.
#  2. instance launched with InstanceInitiatedShutdownBehavior=terminate,
#     so `shutdown -h now` from inside actually terminates (not stops).
#  3. external watchdog scripts/aws/kill-stale.sh terminates any
#     Project=evolmoves instance > 6h old (run from a local cron or by hand).
#
# Outputs land at:
#   s3://tkf-mixdom-gpu-618647024028/evolmoves/<config>/<launch-timestamp>/
#     stdout.log, stderr.log, ckpt/, user-data.log

set -euo pipefail

CONFIG="${1:?usage: launch-config.sh <config-name> [<region>]}"
REGION="${2:-us-east-1}"

# --- AWS env: scrub stale creds, force tkf-gpu profile ---------------------
# This script must be run with credentials that authenticate as
# claude-orchestrator (account 618647024028).  We refuse to launch
# otherwise — fail loud, not silent.
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE="${AWS_PROFILE:-tkf-gpu}"
export AWS_DEFAULT_REGION="$REGION"

caller=$(aws sts get-caller-identity --output text --query 'Account')
if [ "$caller" != "618647024028" ]; then
  echo "ABORT: aws sts get-caller-identity returns account=$caller, expected 618647024028" >&2
  echo "       run 'aws configure list --profile tkf-gpu' to debug" >&2
  exit 1
fi

# --- Resource constants ----------------------------------------------------
BUCKET="tkf-mixdom-gpu-618647024028"
PREFIX="evolmoves"
# Candidate instance types in preference order — 16 vCPU, 32+ GiB RAM.
# We try each until one has spot capacity in the chosen region.
# c-family is compute-optimised (cheaper, usually more spot supply); m-family
# has 4× RAM (overkill for harness workloads but a fallback).
INSTANCE_TYPE_CANDIDATES=(
  c6i.4xlarge   c5.4xlarge   c6a.4xlarge   c7i.4xlarge
  m6i.4xlarge   m5.4xlarge   m6a.4xlarge   m7i.4xlarge
)
INSTANCE_PROFILE="skypilot-v1"   # reused from prior SkyPilot setup; has S3 + EC2 full access
SECURITY_GROUP="sg-01891e62463ce1302"  # default SG; no inbound needed
SPOT_MAX_PRICE="0.40"            # all 4xlarge on-demand are ~$0.55-0.80; bid below
MAX_RUN_SECONDS="14400"          # 4h hard wall-clock cap (inside the harness)

# --- AMI lookup: latest canonical Ubuntu 22.04 LTS amd64 -------------------
AMI=$(aws ec2 describe-images --region "$REGION" --owners 099720109477 \
  --filters \
    "Name=name,Values=ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*" \
    "Name=state,Values=available" \
    "Name=architecture,Values=x86_64" \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
echo "AMI: $AMI"

# --- Bundle repo to S3 -----------------------------------------------------
# Use a tar of the WORKING TREE (not `git archive HEAD`) so uncommitted
# bug-fixes ship with the run.  Exclude node_modules, .git, large caches.
TS=$(date -u +%Y%m%dT%H%M%SZ)
TARBALL_KEY="${PREFIX}/repo-bundles/evolmoves-${TS}.tar.gz"
echo "Bundling working tree via tar..."
tar -C /Users/yam/evolmoves -czf - \
  --exclude=node_modules \
  --exclude=.git \
  --exclude='*.tar.gz' \
  --exclude='/tmp' \
  --exclude='ts/experiments/benchmarks/results' \
  . \
  | aws s3 cp - "s3://${BUCKET}/${TARBALL_KEY}" --no-progress
echo "  → s3://${BUCKET}/${TARBALL_KEY}"

# --- Compose user-data -----------------------------------------------------
# Variables substituted: CONFIG, TS, BUCKET, PREFIX, TARBALL_KEY, MAX_RUN_SECONDS
USER_DATA=$(mktemp)
trap 'rm -f "$USER_DATA"' EXIT

cat > "$USER_DATA" <<USERDATA
#!/bin/bash
# evolmoves run user-data — for config ${CONFIG}, launched ${TS}
set -o pipefail
exec > >(tee /var/log/evolmoves-user-data.log) 2>&1
echo "=== user-data start: \$(date -u +%FT%TZ) ==="
echo "instance-id: \$(curl -s --max-time 3 http://169.254.169.254/latest/meta-data/instance-id || echo ?)"

S3_OUT="s3://${BUCKET}/${PREFIX}/${CONFIG}/${TS}"

# === Install aws CLI as the very first thing ==============================
# Ubuntu 22.04 base AMI does NOT have aws CLI; the trap below needs it.
# Use the v1 from apt (fast install, supports s3 cp); v2 is overkill here.
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y curl ca-certificates gnupg awscli
aws --version

# === Push initial log dump so we can see boot-time failures ==============
# Run this before the trap so even if trap shutdown fails, we have logs.
push_log() {
  aws s3 cp /var/log/evolmoves-user-data.log "\$S3_OUT/user-data.log" --no-progress 2>/dev/null || true
}
push_log

# === Failsafe layer 1: trap-on-EXIT poweroff ==============================
# Any exit path (success, error, signal, ENOSPC, ...) hits this.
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

# === Failsafe layer 1b: belt-and-suspenders cron watchdog =================
# If the harness exits but trap somehow fails to fire (kernel-level wedge,
# /sbin/shutdown corrupted), this cron job terminates the instance after
# MAX_RUN_SECONDS + 30min from boot.
SHUTDOWN_AT=\$(( \$(date +%s) + ${MAX_RUN_SECONDS} + 1800 ))
echo "*/2 * * * * root [ \\\$(date +%s) -gt \$SHUTDOWN_AT ] && /sbin/shutdown -h now" \\
  > /etc/cron.d/evolmoves-watchdog
chmod 644 /etc/cron.d/evolmoves-watchdog

# === Setup =================================================================
# Node 20 via NodeSource
curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
apt-get install -y nodejs
node --version
push_log

# Working dir
mkdir -p /opt/evolmoves /tmp/evolmoves-out
cd /opt/evolmoves
echo "=== downloading repo tarball ==="
aws s3 cp "s3://${BUCKET}/${TARBALL_KEY}" - | tar -xz
ls -la | head -10
push_log

# Install deps.  We include devDependencies because tsx (the TS runner)
# lives there.  npm install is dominated by network anyway; omitting only
# typedoc / jest etc saves seconds, not minutes.
echo "=== npm install ==="
npm install 2>&1 | tail -20
push_log

# === Run the harness =======================================================
echo "=== running config ${CONFIG}; hard cap ${MAX_RUN_SECONDS}s ==="
timeout ${MAX_RUN_SECONDS} \\
  ./node_modules/.bin/tsx \\
  ts/experiments/benchmarks/run-recovery.ts \\
  ts/experiments/benchmarks/configs/${CONFIG}.json \\
  >  /tmp/evolmoves-out/stdout.log \\
  2> /tmp/evolmoves-out/stderr.log
rc=\$?
echo "=== harness exit status: \$rc ==="
push_log

# Capture checkpoint directory if present
for src in /tmp/recovery-ckpt-${CONFIG} ; do
  [ -d "\$src" ] && cp -r "\$src" /tmp/evolmoves-out/ckpt && echo "ckpt copied from \$src"
done

# Tail logs to user-data.log for cheap remote diagnosis
echo "--- last 50 lines of stdout ---"
tail -50 /tmp/evolmoves-out/stdout.log 2>/dev/null || true
echo "--- last 50 lines of stderr ---"
tail -50 /tmp/evolmoves-out/stderr.log 2>/dev/null || true

echo "=== user-data done at \$(date -u +%FT%TZ) (rc=\$rc) ==="
exit \$rc
USERDATA

# --- Launch (try each instance type until one has spot capacity) ----------
NAME="evolmoves-${CONFIG}-${TS}"
INSTANCE_ID=""
for INSTANCE_TYPE in "${INSTANCE_TYPE_CANDIDATES[@]}"; do
  echo "Trying ${INSTANCE_TYPE} spot in ${REGION}..."
  set +e
  out=$(aws ec2 run-instances \
    --region "$REGION" \
    --image-id "$AMI" \
    --instance-type "$INSTANCE_TYPE" \
    --security-group-ids "$SECURITY_GROUP" \
    --iam-instance-profile "Name=${INSTANCE_PROFILE}" \
    --instance-initiated-shutdown-behavior terminate \
    --instance-market-options "MarketType=spot,SpotOptions={MaxPrice=${SPOT_MAX_PRICE},InstanceInterruptionBehavior=terminate,SpotInstanceType=one-time}" \
    --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":30,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=evolmoves},{Key=Config,Value=${CONFIG}},{Key=Name,Value=${NAME}},{Key=InstanceType,Value=${INSTANCE_TYPE}}]" \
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
echo "  Name tag:     ${NAME}"
echo "  Output S3:    s3://${BUCKET}/${PREFIX}/${CONFIG}/${TS}/"
echo "  User-data log will be at:  s3://${BUCKET}/${PREFIX}/${CONFIG}/${TS}/user-data.log"
echo ""
echo "Tail logs (after a couple of minutes):"
echo "  aws s3 cp s3://${BUCKET}/${PREFIX}/${CONFIG}/${TS}/user-data.log -"
echo ""
echo "Watch instance state:"
echo "  aws ec2 describe-instances --instance-ids ${INSTANCE_ID} --query 'Reservations[].Instances[].[State.Name,PublicDnsName]' --output text"
