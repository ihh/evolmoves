#!/bin/bash
# Launch ONE on-demand EC2 instance to run the whole 218-family BAliBASE
# campaign in parallel, then upload full traces + MEA consensus + accuracy
# metrics to s3://evolmoves-results/ and self-terminate.
#
# Usage:  scripts/aws/launch-balibase-campaign.sh [<region>]
#
# Adapted from scripts/aws/launch-config.sh (the proven plain-aws-ec2 recipe;
# see doc/plans/aws-execution.md).  Differences:
#   - ON-DEMAND (not spot): the user wants a clean uninterrupted run; the job
#     is short (~40 min) so on-demand's ~3x cost is still ~$2.
#   - 64-vCPU instance (16xlarge): 218 families are embarrassingly parallel;
#     wall clock floors at the single longest family (~35-40 min).
#   - Pulls the BAliBASE dataset + MUSCLE from S3, runs the parallel campaign
#     harness (scripts/aws/balibase/run-campaign.sh) instead of the recovery
#     harness, holding the per-family --max-seconds cap (speedups -> quality).
#   - Results go to a SEPARATE bucket (evolmoves-results), per user request.
#
# Failsafes (same three independent layers as launch-config.sh):
#   1. user-data wraps the campaign in `timeout` + `trap ... EXIT` (poweroff).
#   2. InstanceInitiatedShutdownBehavior=terminate (shutdown -> terminate).
#   3. /etc/cron.d watchdog powers off after MAX_RUN_SECONDS + 30 min slack.
set -euo pipefail

REGION="${1:-us-east-1}"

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
SRC_BUCKET="tkf-mixdom-gpu-618647024028"            # repo bundles + data + muscle live here
PREFIX="evolmoves"
DATA_S3="s3://${SRC_BUCKET}/bio-datasets/data/balibase/bali3"
MUSCLE_S3="s3://${SRC_BUCKET}/${PREFIX}/balibase-assets/muscle"
RESULTS_BUCKET="evolmoves-results"                  # results go here (user request)
MODEL="ts/__tests__/__data__/lg.json"
# On-demand 64-vCPU compute-optimised, tried in order until one launches.
INSTANCE_TYPE_CANDIDATES=( c7i.16xlarge c6i.16xlarge c7a.16xlarge c6a.16xlarge m7i.16xlarge m6i.16xlarge )
INSTANCE_PROFILE="skypilot-v1"               # S3 + EC2 full access (reused)
SECURITY_GROUP="sg-01891e62463ce1302"        # default SG; no inbound needed
MAX_RUN_SECONDS="${MAX_RUN_SECONDS:-7200}"    # hard cap; 10x run sets 21600 (6h)
MCMC_MULT="${MCMC_MULT:-1}"                    # per-family MCMC budget multiplier (10x run = 10)
MCAP_MIN="${MCAP_MIN:-180}"; MCAP_MAX="${MCAP_MAX:-1800}"  # mcap clamp; 10x run = 1800/18000

# --- AMI lookup: latest canonical Ubuntu 22.04 LTS amd64 -------------------
AMI=$(aws ec2 describe-images --region "$REGION" --owners 099720109477 \
  --filters \
    "Name=name,Values=ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*" \
    "Name=state,Values=available" \
    "Name=architecture,Values=x86_64" \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
echo "AMI: $AMI"

# --- Bundle working tree to S3 (includes rust/pkg WASM; excludes node_modules) ---
TS=$(date -u +%Y%m%dT%H%M%SZ)
TARBALL_KEY="${PREFIX}/repo-bundles/evolmoves-balibase-${TS}.tar.gz"
echo "Bundling working tree -> s3://${SRC_BUCKET}/${TARBALL_KEY} ..."
tar -C /home/yam/evolmoves -czf - \
  --exclude=node_modules \
  --exclude=.git \
  --exclude=.claude \
  --exclude='rust/target' \
  --exclude='*.tar.gz' \
  --exclude='./tmp' \
  --exclude='ts/experiments/benchmarks/results' \
  . \
  | aws s3 cp - "s3://${SRC_BUCKET}/${TARBALL_KEY}" --no-progress
echo "  bundle uploaded"

RESULTS_S3="s3://${RESULTS_BUCKET}/balibase-campaign/${TS}"

# --- Compose user-data -----------------------------------------------------
USER_DATA=$(mktemp)
trap 'rm -f "$USER_DATA"' EXIT
cat > "$USER_DATA" <<USERDATA
#!/bin/bash
# BAliBASE campaign user-data — launched ${TS}
set -o pipefail
exec > >(tee /var/log/evolmoves-user-data.log) 2>&1
echo "=== user-data start: \$(date -u +%FT%TZ) ==="
echo "instance-id: \$(curl -s --max-time 3 http://169.254.169.254/latest/meta-data/instance-id || echo ?)"
S3_OUT="${RESULTS_S3}"

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y curl ca-certificates gnupg awscli python3
aws --version

push_log() { aws s3 cp /var/log/evolmoves-user-data.log "\$S3_OUT/user-data.log" --no-progress 2>/dev/null || true; }
push_log

# Failsafe 1: trap-on-EXIT — upload logs + the whole output dir, then power off.
upload_and_die() {
  local rc=\$?
  echo "=== exiting (rc=\$rc) at \$(date -u +%FT%TZ); final sync + poweroff ==="
  [ -d /tmp/evolmoves-out ] && aws s3 cp /tmp/evolmoves-out "\$S3_OUT" --recursive --no-progress || true
  push_log
  /sbin/shutdown -h now
}
trap upload_and_die EXIT

# Failsafe 1b: cron watchdog — power off after MAX_RUN_SECONDS + 30 min slack.
SHUTDOWN_AT=\$(( \$(date +%s) + ${MAX_RUN_SECONDS} + 1800 ))
echo "*/2 * * * * root [ \\\$(date +%s) -gt \$SHUTDOWN_AT ] && /sbin/shutdown -h now" > /etc/cron.d/evolmoves-watchdog
chmod 644 /etc/cron.d/evolmoves-watchdog

# Node 20 via NodeSource
curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
apt-get install -y nodejs
node --version
push_log

# Repo bundle
mkdir -p /opt/evolmoves /tmp/evolmoves-out /opt/data/bali3
cd /opt/evolmoves
echo "=== downloading repo bundle ==="
aws s3 cp "s3://${SRC_BUCKET}/${TARBALL_KEY}" - | tar -xz
echo "=== npm install ==="
npm install 2>&1 | tail -5
push_log

# BAliBASE data (in/ + ref/ only) and the static MUSCLE binary
echo "=== pulling BAliBASE data + muscle ==="
aws s3 sync "${DATA_S3}/in"  /opt/data/bali3/in  --no-progress
aws s3 sync "${DATA_S3}/ref" /opt/data/bali3/ref --no-progress
echo "  in/ \$(ls /opt/data/bali3/in | wc -l) files, ref/ \$(ls /opt/data/bali3/ref | wc -l) files"
aws s3 cp "${MUSCLE_S3}" /usr/local/bin/muscle --no-progress
chmod +x /usr/local/bin/muscle
/usr/local/bin/muscle -version 2>&1 | head -1 || true
push_log

# === Run the campaign (parallel across all families; caps held) ===========
echo "=== campaign start; nproc=\$(nproc); hard cap ${MAX_RUN_SECONDS}s ==="
REPO=/opt/evolmoves \
DATA=/opt/data/bali3 \
MODEL=${MODEL} \
MUSCLE=/usr/local/bin/muscle \
OUT=/tmp/evolmoves-out \
S3_OUT="\$S3_OUT" \
NPROC=\$(nproc) \
MCMC_MULT=${MCMC_MULT} MCAP_MIN=${MCAP_MIN} MCAP_MAX=${MCAP_MAX} \
timeout ${MAX_RUN_SECONDS} bash scripts/aws/balibase/run-campaign.sh \
  > /tmp/evolmoves-out/campaign.log 2>&1
rc=\$?
echo "=== campaign exit: \$rc ==="
tail -5 /tmp/evolmoves-out/campaign.log 2>/dev/null || true
cat /tmp/evolmoves-out/summary.txt 2>/dev/null || true
push_log
echo "=== user-data done at \$(date -u +%FT%TZ) (rc=\$rc) ==="
exit \$rc
USERDATA

# --- Launch (on-demand; try each instance type until one launches) --------
NAME="evolmoves-balibase-${TS}"
INSTANCE_ID=""
for INSTANCE_TYPE in "${INSTANCE_TYPE_CANDIDATES[@]}"; do
  echo "Trying ${INSTANCE_TYPE} on-demand in ${REGION}..."
  set +e
  out=$(aws ec2 run-instances \
    --region "$REGION" \
    --image-id "$AMI" \
    --instance-type "$INSTANCE_TYPE" \
    --security-group-ids "$SECURITY_GROUP" \
    --iam-instance-profile "Name=${INSTANCE_PROFILE}" \
    --instance-initiated-shutdown-behavior terminate \
    --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":60,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=evolmoves},{Key=Config,Value=balibase-campaign},{Key=Name,Value=${NAME}},{Key=InstanceType,Value=${INSTANCE_TYPE}}]" \
    --user-data "file://${USER_DATA}" \
    --query 'Instances[0].InstanceId' --output text 2>&1)
  rc=$?
  set -e
  if [ $rc -eq 0 ] && [[ "$out" == i-* ]]; then
    INSTANCE_ID="$out"; echo "  ✓ launched ${INSTANCE_TYPE} as ${INSTANCE_ID}"; break
  else
    echo "  ✗ ${INSTANCE_TYPE} unavailable: $(echo "$out" | head -1)"
  fi
done
if [ -z "$INSTANCE_ID" ]; then
  echo "ABORT: no on-demand capacity in any candidate type in ${REGION}" >&2
  exit 1
fi

echo ""
echo "  Instance ID:  ${INSTANCE_ID}"
echo "  Name tag:     ${NAME}"
echo "  Results S3:   ${RESULTS_S3}/"
echo ""
echo "Watch boot log (after ~2-3 min):"
echo "  AWS_PROFILE=tkf-gpu aws s3 cp ${RESULTS_S3}/user-data.log -"
echo "Watch results stream in:"
echo "  AWS_PROFILE=tkf-gpu aws s3 ls ${RESULTS_S3}/results.d/ | wc -l"
echo "Instance state:"
echo "  AWS_PROFILE=tkf-gpu aws ec2 describe-instances --instance-ids ${INSTANCE_ID} --query 'Reservations[].Instances[].State.Name' --output text"
echo ""
echo "INSTANCE_ID=${INSTANCE_ID}"
echo "RESULTS_S3=${RESULTS_S3}"