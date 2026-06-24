#!/bin/bash
# 2x2 experiment (#177): does PARAMETER sampling (frequencies + indel rates, NO
# exchangeabilities) and/or TOPOLOGY (tree) sampling improve CONSENSUS ALIGNMENT
# accuracy?  For each BAliBASE family we run four cells at a MATCHED cold-chain
# alignment-ESS (default 50) via replica exchange (the ESS auto-stop, #175):
#
#         | tree moves OFF        | tree moves ON
#  -------+-----------------------+-----------------------
#  param  | none  (align only)    | tree  (align+topo+brlen)
#  OFF    |                       |
#  -------+-----------------------+-----------------------
#  param  | param (align+freq+    | both  (align+topo+brlen
#  ON     |        indel)         |        +freq+indel)
#
#  - alignment moves (alignSubtree/alignBranch/alignNode) are ON in EVERY cell —
#    they are the substrate that produces the consensus; the experiment varies
#    only the tree + parameter axes around them.
#  - "tree" = topology (SPRA/SPR/NNIA/NNI) + branch lengths (treeScale/branchSlide).
#  - "param" = GTR stationary frequencies (Holmes-Rubin block-Gibbs, exch weight 0)
#    + indel rates (kappa/rate/r), via --gtr --sample-indel.
#  - Each cell shares ONE warm-start per family (controls for the starting point).
#  - Full envelope (--band-width Infinity); NO band on divergent protein.
#  - Replica ladder: --rungs/--hot-temp geometric, sub-only tempering
#    (--indel-temper-fraction 0) to avoid hot-rung length runaway.
#  - Scoring reports BOTH whole-alignment AND core-block TCS/SPS (no core-only).
set -uo pipefail
cd /home/yam/evolmoves
export NODE_OPTIONS="--max-old-space-size=8192"
IN=${IN:-/home/yam/bio-datasets/data/balibase/bali3/in}
REF=${REF:-/home/yam/bio-datasets/data/balibase/bali3/ref}
LG=${LG:-ts/__tests__/__data__/lg.json}
OUT=${OUT:-/tmp/balibase-2x2}
ESS=${ESS:-50}                 # MATCHED target cold-chain alignment-ESS
CAP=${CAP:-1800}               # per-cell wall-clock safety cap (s); reaching ESS stops sooner
SEED=${SEED:-1}
RUNGS=${RUNGS:-7}              # replica rungs (cold T=1 .. hot)
HOT=${HOT:-5.66}              # hottest rung; 7 rungs → first gap 5.66^(1/6)=1.335,
                              # inside the [2^(1/3), 2^(1/2)]=[1.26,1.41] first-rung rule
SWAP=${SWAP:-10}             # swap interval
RC=${RC:-6}                   # rung concurrency (auto-falls back to serial for param cells)
THIN=${THIN:-10}
ITERCAP=${ITERCAP:-100000000}  # huge iter cap — ESS / wall is the real stop
CONS_TIMEOUT=${CONS_TIMEOUT:-300}
CLI="npx tsx ts/cli/evolmoves.ts"
FAMS=${FAMS:-"BB11002 BB11020 BB12002 BB12029"}
CELLS=${CELLS:-"none tree param both"}
mkdir -p "$OUT"

# extract a 0.dddd score from a score-msa stdout block ($1=label TCS|SPS, $2=text)
g () { echo "$2" | grep "^$1" | grep -oE '[01]\.[0-9]+' | head -1; }
# whole-alignment + core TCS/SPS -> "TCSfull SPSfull TCScore SPScore"
score () {
  local test="$1" ref="$2" full core
  full=$($CLI score-msa -t "$test" -r "$ref" 2>/dev/null)
  core=$($CLI score-msa -t "$test" -r "$ref" --core-blocks 2>/dev/null)
  echo "$(g TCS "$full") $(g SPS "$full") $(g TCS "$core") $(g SPS "$core")"
}

# per-cell move-weight flags (alignment defaults stay on in all cells)
cell_flags () {
  case "$1" in
    none)  echo "--weight-spra 0 --weight-spr 0 --weight-nnia 0 --weight-nni 0 --weight-scale 0 --weight-slide 0" ;;
    tree)  echo "--weight-spra 1 --weight-spr 1 --weight-nnia 2 --weight-nni 2 --weight-scale 2 --weight-slide 3" ;;
    param) echo "--weight-spra 0 --weight-spr 0 --weight-nnia 0 --weight-nni 0 --weight-scale 0 --weight-slide 0 --gtr --sample-indel" ;;
    both)  echo "--weight-spra 1 --weight-spr 1 --weight-nnia 2 --weight-nni 2 --weight-scale 2 --weight-slide 3 --gtr --sample-indel" ;;
  esac
}

TSV="$OUT/results.tsv"
echo -e "family\tcell\twall_s\tess_aln\treached\tn\tfreqMv\tindelMv\tTCS_full\tSPS_full\tTCS_core\tSPS_core" > "$TSV"

for F in $FAMS; do
  [ -s "$IN/$F" ] || { echo "  $F: no input at $IN/$F" >&2; continue; }
  warm="$OUT/$F.warm.stk"
  if [ ! -s "$warm" ]; then
    echo "=== $F: LG warm-start (shared across cells) ===" >&2
    $CLI init -i "$IN/$F" -m "$LG" -o "$warm" -q 2>"$OUT/$F.warm.log" \
      || { echo "  $F: warm-start failed (see $OUT/$F.warm.log)" >&2; continue; }
  fi
  for C in $CELLS; do
    tag="$F.$C"; stk="$OUT/$tag.samples.stk"; log="$OUT/$tag.mcmc.log"
    echo "=== $tag: replica (rungs=$RUNGS hot=$HOT) target alignESS $ESS, cap ${CAP}s ===" >&2
    t0=$SECONDS
    $CLI mcmc -i "$warm" -m "$LG" --band-width Infinity \
        --replica --rungs "$RUNGS" --hot-temp "$HOT" --swap-interval "$SWAP" \
        --rung-concurrency "$RC" --indel-temper-fraction 0 \
        --target-ess "$ESS" --ess-metric alignment \
        -n "$ITERCAP" --max-seconds "$CAP" -t "$THIN" -s "$SEED" \
        $(cell_flags "$C") --samples "$stk" -o /dev/null 2>"$log"
    wall=$((SECONDS - t0))
    n=$(grep -c '^# STOCKHOLM' "$stk" 2>/dev/null || echo 0)
    # cold alignment-ESS: last "[replica] ... cold ESS(alignment)=N" line
    ess=$(grep -oE 'cold ESS\(alignment\)=[0-9]+' "$log" 2>/dev/null | tail -1 | grep -oE '[0-9]+$'); ess=${ess:-NA}
    if grep -q 'stopped early' "$log" 2>/dev/null; then reached=yes; else reached=NO; fi
    [ "$reached" = NO ] && echo "  !! $tag did NOT reach alignESS $ESS (reached $ess) in ${wall}s" >&2
    freqMv=$(grep -oE 'freqBlockGibbs[[:space:]]+[0-9]+' "$log" 2>/dev/null | tail -1 | grep -oE '[0-9]+$'); freqMv=${freqMv:-0}
    indelMv=$(grep -oiE '(kappaSlide|rateScale|rSlide)[[:space:]]+[0-9]+' "$log" 2>/dev/null | grep -oE '[0-9]+$' | awk '{s+=$1} END{print s+0}'); indelMv=${indelMv:-0}
    if [ "${n:-0}" -ge 2 ]; then
      timeout "$CONS_TIMEOUT" $CLI consensus-alignment -i "$stk" -m "$LG" -o "$OUT/$tag.cons" >/dev/null 2>&1
      if [ -s "$OUT/$tag.cons.fasta" ]; then
        read TCSf SPSf TCSc SPSc <<<"$(score "$OUT/$tag.cons.fasta" "$REF/$F")"
      else
        TCSf=NA SPSf=NA TCSc=NA SPSc=NA; echo "  !! $tag consensus produced no output (hang/timeout?)" >&2
      fi
    else
      TCSf=NA SPSf=NA TCSc=NA SPSc=NA; echo "  !! $tag too few samples ($n)" >&2
    fi
    echo -e "$F\t$C\t$wall\t$ess\t$reached\t$n\t$freqMv\t$indelMv\t${TCSf:-NA}\t${SPSf:-NA}\t${TCSc:-NA}\t${SPSc:-NA}" | tee -a "$TSV"
  done
done
echo "=== done -> $TSV ===" >&2
column -t "$TSV"
