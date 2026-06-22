#!/bin/bash
# C10 side-by-side at MATCHED EFFECTIVE SAMPLES (#151), per family:
#   LG : mcmc -m lg.json                         (cheap proposal + LG target)
#   A  : mcmc -m lg-c10.json                      (full C10: C10 proposal + C10 target)
#   B  : mcmc -m lg.json --final-target lg-c10.json  (cheap LG proposal + C10 accept)
# lg.json and lg-c10.json carry IDENTICAL indel params, so A and B target the
# SAME C10 posterior — the only difference is the proposal (expensive mixture
# Forward in A vs cheap LG Forward in B).  All three stop at the same alignment
# ESS (--target-ess), so "effective samples" are matched; we then compare the
# MEA-tcs consensus vs the BAliBASE core-block reference, plus wall/steps/n.
# Shared LG warm-start per family (this experiment only).
set -uo pipefail
cd /home/yam/evolmoves
export NODE_OPTIONS="--max-old-space-size=8192" DISABLE_WGSL=1
IN=/home/yam/bio-datasets/data/balibase/bali3/in
REF=/home/yam/bio-datasets/data/balibase/bali3/ref
LG=ts/__tests__/__data__/lg.json
C10=ts/__tests__/__data__/lg-c10.json
OUT=${OUT:-/tmp/c10-sidebyside}
# Equal-wall design: A and B are ~several× slower per sample than LG (A's mixture
# proposal Forward is the bottleneck), so matched-ESS would need impractically
# long A runs.  Instead give all three the SAME wall budget and report the
# alignment-ESS each REACHES (+ consensus quality) — directly exposing how much
# effective sampling each model buys per second, and whether B (cheap proposal,
# C10 accept) out-samples A (full C10) at equal wall.
WALL=${WALL:-500}              # equal wall-clock budget per run (s)
SEED=${SEED:-1}
CLI="npx tsx ts/cli/evolmoves.ts"
FAMS=${FAMS:-"BB11002 BB11020 BB12002 BB12029"}
mkdir -p "$OUT"
g () { echo "$1" | grep -o '[01]\.[0-9][0-9][0-9][0-9]' | head -1; }
core () { local cr; cr=$($CLI score-msa -t "$1" -r "$2" --core-blocks 2>/dev/null); echo "$(g "$(echo "$cr"|grep '^TCS')") $(g "$(echo "$cr"|grep '^SPS')")"; }

TSV="$OUT/results.tsv"
echo -e "family\tmethod\tn\twall_s\tess_aln\tTCS\tSPS" > "$TSV"

run () {  # $1=family  $2=method-label  $3..=mcmc model args
  local F=$1 M=$2; shift 2
  local stk="$OUT/$F.$M.samples.stk" log="$OUT/$F.$M.log" fas="$OUT/$F.$M"
  local t0=$SECONDS
  # target-ess 1e9 is unreachable ⇒ the chain runs the full --max-seconds budget
  # while still emitting the alignment-ESS mixing report.
  $CLI mcmc -i "$OUT/$F.warm.stk" "$@" \
      --target-ess 1000000000 --ess-metric alignment -n 50000000 --max-seconds "$WALL" \
      -t 10 -s "$SEED" --samples "$stk" -o /dev/null 2>"$log"
  local wall=$((SECONDS - t0))
  local n; n=$(grep -c '^# STOCKHOLM' "$stk" 2>/dev/null || echo 0)
  # final mixing report line is '  ESS (alignment)    4.8' (spaced); the live
  # autopilot 'ESS(alignment)=N' lines are unspaced, so this matches only the report.
  local ess; ess=$(grep 'ESS (alignment)' "$log" 2>/dev/null | tail -1 | awk '{print $NF}'); ess=${ess:-NA}
  # consensus under the TARGET model (LG for LG; C10 for A and B) + core-block score
  local cm=$LG; [ "$M" != "LG" ] && cm=$C10
  $CLI consensus-alignment -i "$stk" -m "$cm" -o "$fas" >/dev/null 2>&1
  local sc; sc=$(core "$fas.fasta" "$REF/$F"); local TCS=${sc% *} SPS=${sc#* }
  echo -e "$F\t$M\t$n\t$wall\t$ess\t${TCS:-NA}\t${SPS:-NA}" | tee -a "$TSV"
}

for F in $FAMS; do
  [ -s "$IN/$F" ] || { echo "  $F: no input at $IN/$F"; continue; }
  echo "=== $F: shared LG warm-start ==="
  $CLI init -i "$IN/$F" -m "$LG" -o "$OUT/$F.warm.stk" -q 2>"$OUT/$F.warm.log" \
    || { echo "  $F: warm-start failed (see $OUT/$F.warm.log)"; continue; }
  run "$F" LG -m "$LG"
  run "$F" A  -m "$C10"
  run "$F" B  -m "$LG" --final-target "$C10"
done
echo "=== done -> $TSV ==="
column -t "$TSV"
