#!/usr/bin/env bash
#
# wipe-ledger.sh — delete ALL items from every EvolBrew ledger DynamoDB table,
# leaving the tables + the deployed stack (API Gateway, custom domain, Lambdas)
# intact so api.evolbrew.org keeps working — it just starts empty.
#
# WHY: the log→probability-space DP kernel consolidation (2026-07) perturbs
# sampled MCMC states by ~1e-13, which can flip a near-tie MH accept over enough
# iterations.  The ledger stores no kernel float, but a `wasm-f64` AUDIT-tier
# block's verification is "re-run from seedIn and reproduce nextStateHash/seedOut
# bit-for-bit", and two clients on different kernel versions would no longer
# concord.  Pre-release the ledger is testing-only, so the clean fix is to wipe
# it (authorized by Ian, 2026-07-14) rather than grandfather old-kernel blocks.
#
# USAGE (requires AWS credentials with DynamoDB access to the deployed tables):
#   ./wipe-ledger.sh                      # dry-run: counts items, deletes nothing
#   ./wipe-ledger.sh --yes                # actually delete
#   PREFIX=evolbrew-ledger REGION=us-east-1 ./wipe-ledger.sh --yes
#
# PREFIX must equal the deployed TablePrefix (template.yaml default 'evolbrew-ledger';
# check the stack's Parameters / the Lambda LEDGER_TABLE_PREFIX env if unsure).
# REGION must be the stack's region.
set -euo pipefail

PREFIX="${PREFIX:-evolbrew-ledger}"
REGION="${REGION:-${AWS_REGION:-us-east-1}}"
APPLY=0
[[ "${1:-}" == "--yes" ]] && APPLY=1

# table -> its single HASH key attribute (from template.yaml KeySchema).
declare -A KEYS=(
  ["${PREFIX}-manifests"]=manifestId
  ["${PREFIX}-blocks"]=blockId
  ["${PREFIX}-keyclaims"]=id
  ["${PREFIX}-reputation"]=signerId
  ["${PREFIX}-burns"]=id
)

echo "Region: $REGION   Prefix: $PREFIX   Mode: $([[ $APPLY == 1 ]] && echo DELETE || echo DRY-RUN)"
echo

for table in "${!KEYS[@]}"; do
  key="${KEYS[$table]}"
  echo "== $table (key: $key) =="
  # One scan projecting only the key attr; the AWS CLI auto-paginates the 1MB
  # server pages and aggregates all Items (fine for a small pre-release table).
  items_json=$(aws dynamodb scan --region "$REGION" --table-name "$table" \
    --projection-expression "#k" --expression-attribute-names "{\"#k\":\"$key\"}" \
    --output json 2>/dev/null) || { echo "  (table not found or no access — skipping)"; continue; }
  total=$(echo "$items_json" | python3 -c 'import sys,json;print(len(json.load(sys.stdin).get("Items",[])))')
  if [[ $APPLY == 1 && $total -gt 0 ]]; then
    # Delete in batch-write chunks of 25 (the BatchWriteItem limit).
    echo "$items_json" | KEY="$key" TABLE="$table" REGION="$REGION" python3 -c '
import sys, json, subprocess, os
key, table, region = os.environ["KEY"], os.environ["TABLE"], os.environ["REGION"]
items = json.load(sys.stdin).get("Items", [])
for i in range(0, len(items), 25):
    req = {table: [{"DeleteRequest": {"Key": {key: it[key]}}} for it in items[i:i+25]]}
    subprocess.run(["aws","dynamodb","batch-write-item","--region",region,
                    "--request-items", json.dumps(req)], check=True, stdout=subprocess.DEVNULL)
'
  fi
  echo "  items: $total $([[ $APPLY == 1 ]] && echo '(deleted)' || echo '(would delete with --yes)')"
done

echo
echo "Done. $([[ $APPLY == 1 ]] && echo 'Ledger wiped.' || echo 'Dry-run only; re-run with --yes to delete.')"
