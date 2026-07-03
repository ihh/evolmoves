#!/bin/bash
# Parallel Pfam divergence sweep for the NN reattachment residual.
#
# CPU-ONLY: gpuPolicy defaults to 'neither' and we run plain tsx (NOT node-gpu), so NONE of the parallel
# cells touch the GPU (the box exposes only one usable card; 16 procs would contend).  The metric is
# reattachMtm ACCEPTANCE RATE (wall-clock-free), so concurrent cells are fine — no timing to corrupt.
#
# Each (family, rung, subsample) cell trains an on-policy residual + runs a paired BASE/TRAINED A/B and
# appends one JSON line (pooled acceptance counts per arm) to $OUT.  Aggregate with nn-pfam-aggregate.ts.
#
# Grid + iters are env-overridable (for a quick smoke).  Defaults = the full K=12 sweep.
#   OUT=/tmp/nn-pfam-sweep.jsonl CONC=16 bash scripts/nn-pfam-sweep.sh
set -u
cd /home/yam/evolmoves || exit 1

PFAM=${PFAM_DIR:-$HOME/bio-datasets/data/pfam-seed}
OUT=${OUT:-/tmp/nn-pfam-sweep.jsonl}
CONC=${CONC:-16}
FAMILIES=${FAMILIES:-"PF00013 PF00046 PF00014 PF00076"}
RUNGS=${RUNGS:-"0.55 0.40 0.30 0.22"}
SUBSAMPLES=${SUBSAMPLES:-"1000 2000 3000 4000"}   # seedBase per subsample (different 12-seq draw)
K=${K:-12}
ONPOLICY=${ONPOLICY:-30}
TRAINITERS=${TRAINITERS:-100}
ABITERS=${ABITERS:-2500}
TSX=${TSX:-node_modules/.bin/tsx}

: > "$OUT"
CMDS=$(mktemp)
ncells=0
for fam in $FAMILIES; do
  for rung in $RUNGS; do
    for seed in $SUBSAMPLES; do
      echo "EVOLMOVES_DISABLE_WGSL=1 $TSX ts/experiments/nn-measure.ts --mode pfam --pfam-file $PFAM/$fam.sto --subsample $K --target-identity $rung --on-policy-rounds $ONPOLICY --epochs-per-round 1 --train-iters $TRAINITERS --ab-iters $ABITERS --reps 1 --thin 5 --lr 0.02 --reward-weights 1,0,0 --seed $seed --out-json $OUT --quiet" >> "$CMDS"
      ncells=$((ncells + 1))
    done
  done
done

echo "[sweep] $ncells cells (K=$K, on-policy $ONPOLICY, ab-iters $ABITERS), concurrency $CONC → $OUT"
echo "[sweep] start: $(date)"
xargs -P "$CONC" -I {} bash -c '{}' < "$CMDS"
rc=$?
rm -f "$CMDS"
echo "[sweep] end:   $(date)"
echo "[sweep] DONE rc=$rc, $(wc -l < "$OUT") / $ncells cells written → $OUT"
echo "[sweep] aggregate: npx tsx ts/experiments/nn-pfam-aggregate.ts $OUT"
