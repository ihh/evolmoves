#!/bin/bash
# Kernel move-mix + MTM-tries efficiency screen (revisit of #55/#140).
# Each config runs to a MATCHED alignment-ESS target; we record WALL (lower =
# more efficient), the alignment/logL ESS reached, distinct topologies visited
# and topology-move acceptance (topology mixing).  Configs run IN PARALLEL across
# cores on CPU/WASM (single-class LG → clean parallelism, no GPU contention).
# Shared LG warm-start per family.  Loud flag if a config can't reach the target.
set -uo pipefail
cd /home/yam/evolmoves
export NODE_OPTIONS="--max-old-space-size=4096" EVOLMOVES_DISABLE_WGSL=1
LG=ts/__tests__/__data__/lg.json
IN=/home/yam/bio-datasets/data/balibase/bali3/in
OUT=${OUT:-/tmp/kernel-screen}
ESS=${ESS:-20}            # matched ESS target (of the metric below)
METRIC=${METRIC:-alignment}  # ess metric to MATCH on: alignment | topology | logL
CAP=${CAP:-3600}          # per-run wall safety cap (loud flag if hit below target)
SEEDS=${SEEDS:-1}         # replicate seeds (space-separated) — mean±spread over these
FAM=${FAM:-BB12029}
CLI="npx tsx ts/cli/evolmoves.ts"
mkdir -p "$OUT"

# name | extra mcmc flags.  Override the whole list via the CONFIGS env (newline-sep).
default_configs() {
cat <<'EOF'
base|
adapt|--adapt-weights
mtm1|--weight-spra-pendant-mtm 3 --pendant-tries 1
mtm2|--weight-spra-pendant-mtm 3 --pendant-tries 2
mtm4|--weight-spra-pendant-mtm 3 --pendant-tries 4
mtm8|--weight-spra-pendant-mtm 3 --pendant-tries 8
mtmOnly4|--weight-spr 0 --weight-spra 0 --weight-spra-pendant-mtm 4 --pendant-tries 4
slidefam|--weight-slide-node 2 --weight-slide-node-align 2 --weight-slice-branch 1
topoHeavy|--weight-spr 2 --weight-spra 2 --weight-nni 4 --weight-nnia 4
alignHeavy|--weight-align 10 --weight-branch 6 --weight-node 6
EOF
}
CONFIG_LIST="${CONFIGS:-$(default_configs)}"

# shared warm-start
[ -s "$OUT/$FAM.warm.stk" ] || $CLI init -i "$IN/$FAM" -m "$LG" -o "$OUT/$FAM.warm.stk" -q 2>"$OUT/$FAM.warm.log"

run_one () {
  local name="$1" flags="$2" seed="$3" tag="$1.s$3" log="$OUT/$FAM.$1.s$3.log"
  local t0=$SECONDS
  # shellcheck disable=SC2086
  $CLI mcmc -i "$OUT/$FAM.warm.stk" -m "$LG" $flags \
     --target-ess "$ESS" --ess-metric "$METRIC" -n 2000000000 --max-seconds "$CAP" \
     -t 10 -s "$seed" -o /dev/null 2>"$log"
  echo "$((SECONDS - t0))" > "$OUT/$FAM.$tag.wall"
  echo "  [$tag] done in $(cat "$OUT/$FAM.$tag.wall")s" >&2
}

ncfg=$(echo "$CONFIG_LIST" | grep -c '|'); nseed=$(echo $SEEDS | wc -w)
echo "=== screen on $FAM, target alignESS=$ESS, $ncfg configs x $nseed seeds in parallel ==="
while IFS= read -r line; do
  [ -z "$line" ] && continue
  name="${line%%|*}"; flags="${line#*|}"
  for s in $SEEDS; do run_one "$name" "$flags" "$s" & done
done <<< "$CONFIG_LIST"
wait
echo "=== all done -> analysis ==="
python3 scripts/kernel-move-screen-analyze.py "$OUT" "$FAM" "$ESS"
