#!/bin/bash
# Depth-vs-mixing, done right: single-chain vs replica-exchange at EQUAL WALL CLOCK,
# with replica running its rungs in PARALLEL (rung-concurrency = #rungs) so the cold
# (T=1) chain runs at full speed too.  Both cold chains therefore reach ~the same
# depth in the same wall time; the only difference is tempering swaps → isolates
# MIXING.  Per family: warm-init (reused) | single-chain | replica(16 rungs, hot 2).
# Scores the TCS-MEA consensus of each trace vs the BAliBASE reference (core blocks).
set -uo pipefail
cd /home/yam/evolmoves
export NODE_OPTIONS="--max-old-space-size=8192" DISABLE_WGSL=1
WARM=/tmp/balicamp-aws/warm
REF=/home/yam/bio-datasets/data/bench1.0/bali3/ref
M=ts/__tests__/__data__/lg.json
OUT=/tmp/balicamp-aws/rcompare
CLI="npx tsx ts/cli/evolmoves.ts"
SEC=${SEC:-120}            # equal wall-clock budget per chain
RUNGS=${RUNGS:-16}; HOT=${HOT:-2}
mkdir -p "$OUT"
g () { echo "$1" | grep -o '[01]\.[0-9][0-9][0-9][0-9]' | head -1; }
core () { local cr; cr=$($CLI score-msa -t "$1" -r "$2" --core-blocks 2>/dev/null); echo "cTC=$(g "$(echo "$cr"|grep '^TCS')") cSP=$(g "$(echo "$cr"|grep '^SPS')")"; }

for F in "$@"; do
  [ -s "$WARM/$F.stk" ] || { echo "  $F: no warm"; continue; }
  cp "$WARM/$F.stk" "$OUT/$F.in.stk"; python3 scripts/aws/balibase/floor.py "$OUT/$F.in.stk" 0.02 2>/dev/null
  # single-chain (1 core)
  $CLI mcmc -i "$OUT/$F.in.stk" -m "$M" -n 50000000 -t 20 -s 1 --max-seconds "$SEC" \
    --samples "$OUT/$F.single.stk" -o /dev/null -q 2>/dev/null
  $CLI consensus-alignment -i "$OUT/$F.single.stk" -m "$M" -o "$OUT/$F.single" >/dev/null 2>&1
  sc=$(core "$OUT/$F.single.fasta" "$REF/$F"); ns=$(grep -c '^# STOCKHOLM' "$OUT/$F.single.stk" 2>/dev/null || echo 0)
  # replica (16 rungs in parallel, same wall)
  $CLI mcmc -i "$OUT/$F.in.stk" -m "$M" --replica --rungs "$RUNGS" --hot-temp "$HOT" \
    --swap-interval 20 --rung-concurrency "$RUNGS" -n 50000000 -t 20 -s 1 --max-seconds "$SEC" \
    --samples "$OUT/$F.replica.stk" -o /dev/null > "$OUT/$F.replica.log" 2>&1
  $CLI consensus-alignment -i "$OUT/$F.replica.stk" -m "$M" -o "$OUT/$F.replica" >/dev/null 2>&1
  rc=$(core "$OUT/$F.replica.fasta" "$REF/$F"); nr=$(grep -c '^# STOCKHOLM' "$OUT/$F.replica.stk" 2>/dev/null || echo 0)
  cold=$(grep -oE '0↔1:[0-9]+%' "$OUT/$F.replica.log" | head -1)
  wi="$(awk -F'\t' '{print "cTC="$5" cSP="$4}' /tmp/balicamp-aws/warminit/res/$F.tsv 2>/dev/null)"
  printf "  %-9s warm[%s]  single[%s, %ssmp]  replica[%s, %ssmp, cold-swap %s]\n" \
    "$F" "$wi" "$sc" "$ns" "$rc" "$nr" "${cold:-NA}"
done
echo "=== done ==="
