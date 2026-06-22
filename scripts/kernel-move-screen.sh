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
ESS=${ESS:-20}            # matched alignment-ESS target
CAP=${CAP:-3600}          # per-config wall safety cap (loud flag if hit below target)
SEED=${SEED:-1}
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
  local name="$1" flags="$2" log="$OUT/$FAM.$name.log"
  local t0=$SECONDS
  # shellcheck disable=SC2086
  $CLI mcmc -i "$OUT/$FAM.warm.stk" -m "$LG" $flags \
     --target-ess "$ESS" --ess-metric alignment -n 2000000000 --max-seconds "$CAP" \
     -t 10 -s "$SEED" -o /dev/null 2>"$log"
  echo "$((SECONDS - t0))" > "$OUT/$FAM.$name.wall"
  echo "  [$name] done in $(cat "$OUT/$FAM.$name.wall")s" >&2
}

echo "=== screen on $FAM, target alignESS=$ESS, $(echo "$CONFIG_LIST" | grep -c '|') configs in parallel ==="
while IFS= read -r line; do
  [ -z "$line" ] && continue
  name="${line%%|*}"; flags="${line#*|}"
  run_one "$name" "$flags" &
done <<< "$CONFIG_LIST"
wait
echo "=== all done — summary (sorted by wall; lower = more efficient) ==="
{
printf "config\twall_s\tessAln\tessLogL\tnTopos\ttopoAcc\n"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  name="${line%%|*}"; log="$OUT/$FAM.$name.log"; wall=$(cat "$OUT/$FAM.$name.wall" 2>/dev/null || echo NA)
  essA=$(grep 'ESS (alignment)' "$log" 2>/dev/null | tail -1 | awk '{print $NF}')
  essL=$(grep -oE 'logL=[0-9.]+' "$log" 2>/dev/null | tail -1 | cut -d= -f2)
  ntop=$(grep -oiE '[0-9]+ (distinct )?topolog' "$log" 2>/dev/null | tail -1 | grep -oE '^[0-9]+')
  topo=$(grep -iE 'pruneGraft|prune-graft|\bnni\b|nnia|reattach|slideNode' "$log" 2>/dev/null \
         | grep -oE '[0-9]+/[0-9]+' | awk -F/ '{a+=$1;p+=$2} END{if(p>0)printf "%d/%d",a,p; else print "NA"}')
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "${wall:-NA}" "${essA:-NA}" "${essL:-NA}" "${ntop:-NA}" "${topo:-NA}"
done <<< "$CONFIG_LIST"
} | tee "$OUT/$FAM.summary.tsv" | column -t -s$'\t'
