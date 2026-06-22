#!/bin/bash
# C10 side-by-side at MATCHED EFFECTIVE SAMPLES (#151), per family:
#   LG : mcmc -m lg.json                         (cheap proposal + LG target)
#   A  : mcmc -m lg-c10.json                      (full C10: C10 proposal + C10 target)
#   B  : mcmc -m lg.json --final-target lg-c10.json  (cheap LG proposal + C10 accept)
# lg.json and lg-c10.json carry IDENTICAL indel params, so A and B target the
# SAME C10 posterior — the only difference is the proposal (expensive mixture
# Forward in A vs cheap LG Forward in B).
#
# MATCHED-ESS design (the literal request): all three run until they reach the
# SAME alignment ESS (--target-ess), and WALL-CLOCK IS FREE TO VARY — A is the
# slow pole (its O(L^2.C.A) mixture proposal Forward), so it simply runs longer.
# We then compare the MEA-tcs consensus vs the BAliBASE core-block reference, and
# report each method's wall + n to reach the matched ESS (the cost story).
# CAP is a runaway safety only; if a run hits it BELOW target the row is loudly
# flagged matched=NO (never a silent ESS sacrifice).
# Shared LG warm-start per family (this experiment only).
set -uo pipefail
cd /home/yam/evolmoves
export NODE_OPTIONS="--max-old-space-size=8192"
IN=/home/yam/bio-datasets/data/balibase/bali3/in
REF=/home/yam/bio-datasets/data/balibase/bali3/ref
LG=ts/__tests__/__data__/lg.json
C10=ts/__tests__/__data__/lg-c10.json
OUT=${OUT:-/tmp/c10-sidebyside}
ESS=${ESS:-100}               # MATCHED target alignment-ESS for all three methods
CAP=${CAP:-0}                 # runaway-safety wall cap per run (s); 0 = no cap (pure matched-ESS)
SEED=${SEED:-1}
# GPU: the MCMC runs go through `node-gpu` (Dawn/Vulkan runtime → engages the WGSL
# Forward; policy default is 'both').  Measured ~2× faster than WASM for the C10
# mixture (its O(L^2.C.A) Forward), f32-parity to CPU (~1e-3 nat).  init/consensus/
# score don't need the GPU runtime, so they use plain tsx (faster startup).
MCLI=${MCLI:-"node-gpu --import tsx ts/cli/evolmoves.ts"}
CLI="npx tsx ts/cli/evolmoves.ts"
FAMS=${FAMS:-"BB11002 BB11020 BB12002 BB12029"}
mkdir -p "$OUT"
g () { echo "$1" | grep -o '[01]\.[0-9][0-9][0-9][0-9]' | head -1; }
core () { local cr; cr=$($CLI score-msa -t "$1" -r "$2" --core-blocks 2>/dev/null); echo "$(g "$(echo "$cr"|grep '^TCS')") $(g "$(echo "$cr"|grep '^SPS')")"; }

TSV="$OUT/results.tsv"
echo -e "family\tmethod\tn\twall_s\tess_aln\tmatched\tTCS\tSPS" > "$TSV"

run () {  # $1=family  $2=method-label  $3..=mcmc model args
  local F=$1 M=$2; shift 2
  local stk="$OUT/$F.$M.samples.stk" log="$OUT/$F.$M.log" fas="$OUT/$F.$M"
  # Stop at the MATCHED target ESS; -n huge so iterations never bind first.  No
  # --max-seconds unless CAP>0 (a runaway safety, NOT an ESS-sacrificing cap).
  # CAP=0 means "no cap" — but OMITTING --max-seconds makes the runner apply its
  # OWN default (1800 s), which silently wall-caps the chain below the target ESS.
  # So always pass --max-seconds explicitly; 0 maps to effectively-unbounded.
  local capEff="$CAP"; [ "${CAP:-0}" -le 0 ] && capEff=999999999
  local t0=$SECONDS
  $MCLI mcmc -i "$OUT/$F.warm.stk" "$@" \
      --target-ess "$ESS" --ess-metric alignment -n 2000000000 --max-seconds "$capEff" \
      -t 10 -s "$SEED" --samples "$stk" -o /dev/null 2>"$log"
  local wall=$((SECONDS - t0))
  local n; n=$(grep -c '^# STOCKHOLM' "$stk" 2>/dev/null || echo 0)
  # final mixing report line is '  ESS (alignment)    4.8' (spaced); the live
  # autopilot 'ESS(alignment)=N' lines are unspaced, so this matches only the report.
  local ess; ess=$(grep 'ESS (alignment)' "$log" 2>/dev/null | tail -1 | awk '{print $NF}'); ess=${ess:-NA}
  # loud flag: did this run actually REACH the matched ESS, or get cut short?
  local matched=yes
  awk -v e="$ess" -v t="$ESS" 'BEGIN{exit !(e+0 >= t-0.5)}' 2>/dev/null || matched="NO"
  [ "$ess" = NA ] && matched="NO"
  [ "$matched" = NO ] && echo "  !! $F $M did NOT reach matched ESS $ESS (reached $ess) — wall-capped/stuck" >&2
  # consensus under the TARGET model (LG for LG; C10 for A and B) + core-block score
  local cm=$LG; [ "$M" != "LG" ] && cm=$C10
  $CLI consensus-alignment -i "$stk" -m "$cm" -o "$fas" >/dev/null 2>&1
  local sc; sc=$(core "$fas.fasta" "$REF/$F"); local TCS=${sc% *} SPS=${sc#* }
  echo -e "$F\t$M\t$n\t$wall\t$ess\t$matched\t${TCS:-NA}\t${SPS:-NA}" | tee -a "$TSV"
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
