#!/bin/bash
# Fan-out launcher: launch all N shards of an SBC config in parallel.
#
# Usage:  scripts/aws/fanout-sbc.sh <config-name> [<region>]
#         scripts/aws/fanout-sbc.sh sbc-4leaf-k0.95
#
# Reads R_total and R_shard from the config; computes N_shards =
# ceil(R_total / R_shard); calls scripts/aws/launch-sbc-shard.sh once
# per shard with limited concurrency to avoid AWS API rate-limiting.
#
# Default concurrency: 8 simultaneous `aws ec2 run-instances` calls.
# Override via the CONCURRENCY env-var.

set -euo pipefail

CONFIG_NAME="${1:?usage: fanout-sbc.sh <config-name> [<region>]}"
REGION="${2:-us-east-1}"
CONCURRENCY="${CONCURRENCY:-8}"

CONFIG_FILE="/Users/yam/evolmoves/ts/experiments/sbc-configs/${CONFIG_NAME}.json"
if [ ! -f "$CONFIG_FILE" ]; then
  echo "ABORT: config not found: $CONFIG_FILE" >&2
  exit 1
fi

# Read R_total and R_shard from the config.
R_TOTAL=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['R_total'])")
R_SHARD=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE'))['R_shard'])")
N_SHARDS=$(python3 -c "import math; print(math.ceil($R_TOTAL / $R_SHARD))")

echo "Config:    $CONFIG_NAME"
echo "R_total:   $R_TOTAL"
echo "R_shard:   $R_SHARD"
echo "N_shards:  $N_SHARDS"
echo "Concurrency: $CONCURRENCY"
echo ""

# Pre-flight check.
echo "Running preflight..."
scripts/aws/preflight.sh
echo ""

read -r -p "Launch $N_SHARDS shards now? [y/N] " yn
case "$yn" in
  [yY]|[yY][eE][sS]) ;;
  *) echo "aborted"; exit 1;;
esac

# Launch with bounded parallelism.
seq 0 $(( N_SHARDS - 1 )) \
  | xargs -P "$CONCURRENCY" -I{} \
      bash -c "scripts/aws/launch-sbc-shard.sh '$CONFIG_NAME' '{}' '$REGION'"

echo ""
echo "All $N_SHARDS shards launched."
echo "Outputs land at: s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/${CONFIG_NAME}/shard-NNN/<ts>/"
echo "Aggregate with: python3 scripts/sbc/aggregate.py s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/${CONFIG_NAME}/"
