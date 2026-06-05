#!/bin/bash
# Launch one spot EC2 instance to run a single SBC shard.
#
# Usage:  scripts/aws/launch-sbc-shard.sh <config-name> <shard-index> [<region>]
#         scripts/aws/launch-sbc-shard.sh sbc-4leaf-k0.95 0
#
# Reads `ts/experiments/sbc-configs/<config-name>.json`, overrides its
# `shardIndex` field with the CLI argument, and runs
# `npx tsx ts/experiments/run-sbc.ts` on the resulting config inside
# the spot instance.  Output rank records (stdout) and human-readable
# histogram (stderr) land in S3 under
#   s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/<config-name>/shard-<NNN>/<ts>/
#
# Failsafes are the same three-layer scheme as launch-config.sh.

set -euo pipefail

CONFIG_NAME="${1:?usage: launch-sbc-shard.sh <config-name> <shard-index> [<region>]}"
SHARD_INDEX="${2:?usage: launch-sbc-shard.sh <config-name> <shard-index> [<region>]}"
REGION="${3:-us-east-1}"

unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export AWS_PROFILE="${AWS_PROFILE:-tkf-gpu}"
export AWS_DEFAULT_REGION="$REGION"

caller=$(aws sts get-caller-identity --output text --query 'Account')
if [ "$caller" != "618647024028" ]; then
  echo "ABORT: aws sts get-caller-identity returns account=$caller, expected 618647024028" >&2
  exit 1
fi

CONFIG_FILE="/Users/yam/evolmoves/ts/experiments/sbc-configs/${CONFIG_NAME}.json"
if [ ! -f "$CONFIG_FILE" ]; then
  echo "ABORT: config not found: $CONFIG_FILE" >&2
  exit 1
fi

BUCKET="tkf-mixdom-gpu-618647024028"
PREFIX="evolmoves/sbc/${CONFIG_NAME}"
INSTANCE_TYPE_CANDIDATES=(
  c6i.4xlarge   c5.4xlarge   c6a.4xlarge   c7i.4xlarge
  m6i.4xlarge   m5.4xlarge   m6a.4xlarge   m7i.4xlarge
)
INSTANCE_PROFILE="skypilot-v1"
SECURITY_GROUP="sg-01891e62463ce1302"
SPOT_MAX_PRICE="0.40"
MAX_RUN_SECONDS="14400"   # 4h hard cap

AMI=$(aws ec2 describe-images --region "$REGION" --owners 099720109477 \
  --filters \
    "Name=name,Values=ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*" \
    "Name=state,Values=available" \
    "Name=architecture,Values=x86_64" \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
echo "AMI: $AMI"

# Working-tree tarball — uploaded by this script unless the caller
# pre-uploaded one and provided its key via SHARED_TARBALL_KEY (saves
# 30+ sec per shard when launching many shards in parallel).
TS=$(date -u +%Y%m%dT%H%M%SZ)
if [ -n "${SHARED_TARBALL_KEY:-}" ]; then
  TARBALL_KEY="$SHARED_TARBALL_KEY"
  echo "Reusing pre-uploaded tarball: s3://${BUCKET}/${TARBALL_KEY}"
else
  TARBALL_KEY="evolmoves/repo-bundles/evolmoves-${TS}.tar.gz"
  echo "Bundling working tree..."
  tar -C /Users/yam/evolmoves -czf - \
    --exclude=node_modules --exclude=.git --exclude='*.tar.gz' \
    --exclude='/tmp' --exclude='ts/experiments/benchmarks/results' \
    . \
    | aws s3 cp - "s3://${BUCKET}/${TARBALL_KEY}" --no-progress
fi

# Render a per-shard config with shardIndex overridden.  We do this on
# the local machine and ship the rendered config in user-data so the
# instance doesn't need to know about shard numbering.
# macOS mktemp requires Xs at the END of the template — putting `.json`
# after the Xs makes the template literal and all parallel shards race
# on the same path.  Generate without suffix, then add it.
SHARD_CONFIG_LOCAL=$(mktemp /tmp/sbc-config-XXXXXX).json
mv "$(echo "$SHARD_CONFIG_LOCAL" | sed 's/\.json$//')" "$SHARD_CONFIG_LOCAL" 2>/dev/null || true
trap 'rm -f "$SHARD_CONFIG_LOCAL"' EXIT
python3 -c "
import json, sys
cfg = json.load(open('$CONFIG_FILE'))
cfg['shardIndex'] = int(${SHARD_INDEX})
print(json.dumps(cfg, indent=2))
" > "$SHARD_CONFIG_LOCAL"
SHARD_CONFIG_KEY="evolmoves/sbc/${CONFIG_NAME}/shard-configs/shard-${SHARD_INDEX}-${TS}.json"
aws s3 cp "$SHARD_CONFIG_LOCAL" "s3://${BUCKET}/${SHARD_CONFIG_KEY}" --no-progress

SHARD_PAD=$(printf "%03d" "$SHARD_INDEX")
S3_PREFIX="s3://${BUCKET}/${PREFIX}/shard-${SHARD_PAD}/${TS}"

USER_DATA=$(mktemp)
trap 'rm -f "$USER_DATA" "$SHARD_CONFIG_LOCAL"' EXIT

cat > "$USER_DATA" <<USERDATA
#!/bin/bash
# evolmoves SBC shard ${SHARD_INDEX} for ${CONFIG_NAME}, launched ${TS}
set -o pipefail
exec > >(tee /var/log/evolmoves-user-data.log) 2>&1
echo "=== user-data start: \$(date -u +%FT%TZ) ==="
echo "instance-id: \$(curl -s --max-time 3 http://169.254.169.254/latest/meta-data/instance-id || echo ?)"

S3_OUT="${S3_PREFIX}"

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

echo "=== downloading shard config ==="
aws s3 cp "s3://${BUCKET}/${SHARD_CONFIG_KEY}" /tmp/shard-config.json
cat /tmp/shard-config.json | head -30
push_log

echo "=== npm install ==="
npm install 2>&1 | tail -20
push_log

echo "=== running run-sbc.ts on shard ${SHARD_INDEX} (cap ${MAX_RUN_SECONDS}s) ==="
# run-sbc.ts streams records.jsonl + truths.jsonl directly to its CWD
# (per the streaming refactor 2026-06-04).  cd into the output dir so
# both land in /tmp/evolmoves-out/.  Stdout now only carries the trailing
# summary line; redirect it to a side file rather than overwriting
# records.jsonl.
cd /tmp/evolmoves-out
timeout ${MAX_RUN_SECONDS} \\
  /opt/evolmoves/node_modules/.bin/tsx \\
  /opt/evolmoves/ts/experiments/run-sbc.ts \\
  /tmp/shard-config.json \\
  >  /tmp/evolmoves-out/run-sbc.stdout \\
  2> /tmp/evolmoves-out/stderr.log
rc=\$?
cd /opt/evolmoves
echo "=== run-sbc exit status: \$rc ==="
push_log

echo "--- last 80 lines of stderr ---"
tail -80 /tmp/evolmoves-out/stderr.log 2>/dev/null || true
echo "--- record count ---"
wc -l /tmp/evolmoves-out/records.jsonl 2>/dev/null || true
echo "--- truth count ---"
wc -l /tmp/evolmoves-out/truths.jsonl 2>/dev/null || true

# Tag the shard config alongside the output so the run is fully self-describing.
cp /tmp/shard-config.json /tmp/evolmoves-out/shard-config.json

echo "=== user-data done at \$(date -u +%FT%TZ) (rc=\$rc) ==="
exit \$rc
USERDATA

NAME="evolmoves-sbc-${CONFIG_NAME}-shard${SHARD_PAD}-${TS}"
INSTANCE_ID=""
for INSTANCE_TYPE in "${INSTANCE_TYPE_CANDIDATES[@]}"; do
  set +e
  if [ -n "${ON_DEMAND:-}" ]; then
    out=$(aws ec2 run-instances \
      --region "$REGION" --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
      --security-group-ids "$SECURITY_GROUP" \
      --iam-instance-profile "Name=${INSTANCE_PROFILE}" \
      --instance-initiated-shutdown-behavior terminate \
      --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":30,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=evolmoves},{Key=Workload,Value=sbc},{Key=Config,Value=${CONFIG_NAME}},{Key=Shard,Value=${SHARD_INDEX}},{Key=Name,Value=${NAME}},{Key=Pricing,Value=on-demand}]" \
      --user-data "file://${USER_DATA}" \
      --query 'Instances[0].InstanceId' --output text 2>&1)
  else
    out=$(aws ec2 run-instances \
      --region "$REGION" --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
      --security-group-ids "$SECURITY_GROUP" \
      --iam-instance-profile "Name=${INSTANCE_PROFILE}" \
      --instance-initiated-shutdown-behavior terminate \
      --instance-market-options "MarketType=spot,SpotOptions={MaxPrice=${SPOT_MAX_PRICE},InstanceInterruptionBehavior=terminate,SpotInstanceType=one-time}" \
      --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":30,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=evolmoves},{Key=Workload,Value=sbc},{Key=Config,Value=${CONFIG_NAME}},{Key=Shard,Value=${SHARD_INDEX}},{Key=Name,Value=${NAME}}]" \
      --user-data "file://${USER_DATA}" \
      --query 'Instances[0].InstanceId' --output text 2>&1)
  fi
  rc=$?
  set -e
  if [ $rc -eq 0 ] && [[ "$out" == i-* ]]; then
    INSTANCE_ID="$out"
    echo "  ✓ shard ${SHARD_INDEX}: ${INSTANCE_TYPE} as ${INSTANCE_ID}"
    break
  fi
done

if [ -z "$INSTANCE_ID" ]; then
  echo "ABORT: no spot capacity for shard ${SHARD_INDEX}" >&2
  exit 1
fi

echo "  s3 output: ${S3_PREFIX}"
