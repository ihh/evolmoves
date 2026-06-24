#!/bin/bash
# Rerun the 4 favorite BAliBASE families with GTR stationary-FREQUENCY sampling
# (--gtr ⇒ Holmes-Rubin block-Gibbs: freq weight 1, exchangeabilities OFF by
# default) PLUS the default tree + alignment moves, full envelope.  Each chain
# runs until it reaches alignment-ESS $ESS (target 30-50; --max-seconds is a
# runaway safety, not an ESS-sacrificing cap).  Reports the alignment-ESS reached,
# how many frequency moves fired, and the MEA-consensus TCS/SPS vs the BAliBASE
# core-block reference.
set -uo pipefail
cd /home/yam/evolmoves
export NODE_OPTIONS="--max-old-space-size=8192"
IN=/home/yam/bio-datasets/data/balibase/bali3/in
REF=/home/yam/bio-datasets/data/balibase/bali3/ref
LG=ts/__tests__/__data__/lg.json
OUT=${OUT:-/tmp/balibase-freqsample}
ESS=${ESS:-40}                 # target alignment-ESS (user: 30-50)
CAP=${CAP:-900}                # runaway-safety wall cap per family (s)
SEED=${SEED:-1}
CLI="npx tsx ts/cli/evolmoves.ts"
FAMS=${FAMS:-"BB11002 BB11020 BB12002 BB12029"}
mkdir -p "$OUT"
g () { echo "$1" | grep -o '[01]\.[0-9][0-9][0-9][0-9]' | head -1; }
# whole-alignment + core TCS/SPS -> "TCSfull SPSfull TCScore SPScore"
# (Ian: never report core-only — no one just looks at the core any more.)
score () {
  local full core; full=$($CLI score-msa -t "$1" -r "$2" 2>/dev/null); core=$($CLI score-msa -t "$1" -r "$2" --core-blocks 2>/dev/null)
  echo "$(g "$(echo "$full"|grep '^TCS')") $(g "$(echo "$full"|grep '^SPS')") $(g "$(echo "$core"|grep '^TCS')") $(g "$(echo "$core"|grep '^SPS')")"
}
TSV="$OUT/results.tsv"
echo -e "family\tn\twall_s\tess_aln\treached\tfreq_moves\tTCS_full\tSPS_full\tTCS_core\tSPS_core" > "$TSV"
for F in $FAMS; do
  [ -s "$IN/$F" ] || { echo "  $F: no input at $IN/$F"; continue; }
  echo "=== $F: LG warm-start + GTR freq-sampling MCMC (target alignESS $ESS, cap ${CAP}s) ==="
  $CLI init -i "$IN/$F" -m "$LG" -o "$OUT/$F.warm.stk" -q 2>"$OUT/$F.warm.log" \
    || { echo "  $F: warm-start failed (see $OUT/$F.warm.log)"; continue; }
  stk="$OUT/$F.samples.stk"; log="$OUT/$F.mcmc.log"
  t0=$SECONDS
  $CLI mcmc -i "$OUT/$F.warm.stk" -m "$LG" --gtr --band-width Infinity \
      --target-ess "$ESS" --ess-metric alignment -n 2000000000 --max-seconds "$CAP" \
      -t 10 -s "$SEED" --samples "$stk" -o /dev/null 2>"$log"
  wall=$((SECONDS - t0))
  n=$(grep -c '^# STOCKHOLM' "$stk" 2>/dev/null || echo 0)
  ess=$(grep 'ESS (alignment)' "$log" 2>/dev/null | tail -1 | awk '{print $NF}'); ess=${ess:-NA}
  reached=yes; awk -v e="$ess" -v t="$ESS" 'BEGIN{exit !(e+0 >= t-0.5)}' 2>/dev/null || reached=NO
  [ "$ess" = NA ] && reached=NO
  [ "$reached" = NO ] && echo "  !! $F did NOT reach alignESS $ESS (reached $ess) in ${wall}s" >&2
  # frequency-move count (freqBlockGibbs proposed) from the final move table
  fm=$(grep -oE 'freqBlockGibbs[[:space:]]+[0-9]+' "$log" 2>/dev/null | tail -1 | grep -oE '[0-9]+$'); fm=${fm:-0}
  $CLI consensus-alignment -i "$stk" -m "$LG" -o "$OUT/$F.cons" >/dev/null 2>&1
  read TCSf SPSf TCSc SPSc <<<"$(score "$OUT/$F.cons.fasta" "$REF/$F")"
  echo -e "$F\t$n\t$wall\t$ess\t$reached\t$fm\t${TCSf:-NA}\t${SPSf:-NA}\t${TCSc:-NA}\t${SPSc:-NA}" | tee -a "$TSV"
done
echo "=== done -> $TSV ==="
column -t "$TSV"
