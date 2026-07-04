#!/bin/bash
# Parallel Pfam divergence sweep for the NN reattachment residual — HARDENED against silent attrition,
# and (per CLAUDE.md) treating a THROW as a bug to root-cause, NOT as attrition to retry.
#
# CPU-ONLY: gpuPolicy defaults to 'neither' and we run plain tsx (NOT node-gpu), so NONE of the parallel
# cells touch the GPU (the box exposes only one usable card).  The metric is reattachMtm ACCEPTANCE RATE +
# topology ESS (both wall-clock-FREE), so concurrent cells are fine — no timing to corrupt.
#
# Defense in depth (a cell that throws/OOMs/hangs must NOT vanish silently — the missing cells would be
# exactly the hardest-rung/smallest-family ones, which biases the pooled result):
#   - each cell has a stable id (family_rung_seed) and is wrapped so it ALWAYS leaves a footprint:
#     an rc file ($STATUSDIR/<id>.rc) + a stderr log; absent rc = died/hung, rc!=0 = failed.
#   - a per-cell `timeout` so a hang is flagged (rc 124), not an infinite -P slot.
#   - an expected-cells MANIFEST (ground truth for the aggregator's completeness assert).
#   - RETRY is for ENVIRONMENTAL failures ONLY (timeout/kill/OOM); a THROW (rc=1, a JS exception) is a BUG —
#     it is NEVER retried or tolerated, it HALTS the run (exit 2) with a root-cause mandate.  A deterministic
#     throw corrupts detailed balance and can silently bias the cells that did NOT throw.
#
#   OUT=/tmp/nn-pfam-sweep.jsonl CONC=16 bash scripts/nn-pfam-sweep.sh
#   npx tsx ts/experiments/nn-pfam-aggregate.ts $OUT $STATUSDIR/manifest.txt
set -u
cd /home/yam/evolmoves || exit 1

PFAM=${PFAM_DIR:-$HOME/bio-datasets/data/pfam-seed}
OUT=${OUT:-/tmp/nn-pfam-sweep.jsonl}
STATUSDIR=${STATUSDIR:-${OUT%.jsonl}.status}
CONC=${CONC:-16}
FAMILIES=${FAMILIES:-"PF00013 PF00046 PF00014 PF00076"}
RUNGS=${RUNGS:-"0.55 0.40 0.30 0.22"}
SUBSAMPLES=${SUBSAMPLES:-"1000 2000 3000 4000"}   # seedBase per subsample (different 12-seq draw)
K=${K:-12}
ONPOLICY=${ONPOLICY:-30}
TRAINITERS=${TRAINITERS:-100}
ABITERS=${ABITERS:-2500}
CELL_TIMEOUT=${CELL_TIMEOUT:-7200}   # seconds; a cell exceeding this is flagged rc=124 (env), NOT vanished
RETRIES=${RETRIES:-2}
TSX=${TSX:-node_modules/.bin/tsx}

rm -rf "$STATUSDIR"; mkdir -p "$STATUSDIR"
: > "$OUT"
MANIFEST="$STATUSDIR/manifest.txt"; : > "$MANIFEST"

declare -A CMD_OF
for fam in $FAMILIES; do for rung in $RUNGS; do for seed in $SUBSAMPLES; do
  id="${fam}_${rung}_${seed}"
  echo "$id" >> "$MANIFEST"
  # NOT --quiet: the per-cell .log then captures the on-policy training trace (reward + ‖w‖ per round) so a
  # collapse is visible EARLY, plus the fixture line (achieved %id) and the A/B table.
  CMD_OF[$id]="EVOLMOVES_DISABLE_WGSL=1 timeout --kill-after=30s ${CELL_TIMEOUT}s $TSX ts/experiments/nn-measure.ts --mode pfam --pfam-file $PFAM/$fam.sto --subsample $K --target-identity $rung --on-policy-rounds $ONPOLICY --epochs-per-round 1 --train-iters $TRAINITERS --ab-iters $ABITERS --reps 1 --thin 5 --lr 0.02 --reward-weights 1,0,0 --seed $seed --cell-id $id --out-json $OUT"
done; done; done
ncells=$(wc -l < "$MANIFEST")
: > "$STATUSDIR/progress.log"
echo "[sweep] $ncells cells (K=$K, on-policy $ONPOLICY, ab-iters $ABITERS), CONC=$CONC, per-cell timeout ${CELL_TIMEOUT}s → $OUT"
echo "[sweep] LIVE monitoring:"
echo "[sweep]   progress:    tail -f $STATUSDIR/progress.log        (one line per completed cell + running count)"
echo "[sweep]   per-cell:    tail $STATUSDIR/<cell-id>.log          (on-policy reward + ‖w‖ trace, achieved %id, A/B table)"
echo "[sweep]   partial tbl: npx tsx ts/experiments/nn-pfam-aggregate.ts $OUT $MANIFEST --allow-incomplete"

# Classify a cell: done (rc==0 + JSONL line) | throw (rc==1 JS exception, OR rc0-but-no-line = a BUG) |
# env (rc 124 timeout / 137,143 killed / no rc = died|hung = environmental, retryable).
cell_status () {
  local id="$1" rc
  [ -f "$STATUSDIR/$id.rc" ] || { echo env; return; }
  rc=$(cat "$STATUSDIR/$id.rc" 2>/dev/null)
  if [ "$rc" = "0" ]; then
    grep -qF "\"cellId\":\"$id\"" "$OUT" && echo done || echo throw
  elif [ "$rc" = "1" ]; then echo throw
  else echo env; fi
}

run_ids () {   # run the given whitespace-separated cell-ids in parallel; each leaves rc + log + a progress line
  local cmds; cmds=$(mktemp)
  for id in $1; do
    # capture the cell's OWN stdout+stderr into its .log (training trace); write rc; append a live progress line.
    printf '%s\n' "( ${CMD_OF[$id]} ; rc=\$?; echo \$rc > $STATUSDIR/$id.rc; echo \"\$(date +%T) done $id rc=\$rc [\$(wc -l < $OUT)/$ncells written]\" >> $STATUSDIR/progress.log ) >> $STATUSDIR/$id.log 2>&1"
  done > "$cmds"
  xargs -P "$CONC" -I {} bash -c '{}' < "$cmds"
  rm -f "$cmds"
}

echo "[sweep] pass 0 start: $(date)"
run_ids "$(cat "$MANIFEST")"

# retry ENVIRONMENTAL failures only (never a throw)
attempt=0
while [ "$attempt" -lt "$RETRIES" ]; do
  retry=""
  while read -r id; do [ "$(cell_status "$id")" = "env" ] && retry="$retry $id"; done < "$MANIFEST"
  [ -z "$retry" ] && break
  attempt=$((attempt + 1))
  echo "[sweep] retry $attempt/$RETRIES (environmental only):$retry  ($(date))"
  run_ids "$retry"
done

# final categorisation
threw=""; env=""; done_n=0
while read -r id; do
  case "$(cell_status "$id")" in
    done)  done_n=$((done_n + 1)) ;;
    throw) threw="$threw $id" ;;
    env)   env="$env $id" ;;
  esac
done < "$MANIFEST"
written=$(wc -l < "$OUT")
echo "[sweep] end: $(date)"
echo "[sweep] done=$done_n / $ncells ; written=$written"

if [ -n "$threw" ]; then
  echo ""
  echo "[sweep] !! A CELL THREW — this is a BUG, not attrition. Per CLAUDE.md it MUST be root-caused before"
  echo "[sweep]    trusting ANY result: the same fault can silently corrupt detailed balance / acceptance on"
  echo "[sweep]    cells that did NOT throw. threw:$threw"
  for id in $threw; do
    echo "[sweep]    --- $id (rc=$(cat "$STATUSDIR/$id.rc" 2>/dev/null || echo none)) ---"
    tail -4 "$STATUSDIR/$id.log" 2>/dev/null
  done
  exit 2
fi
if [ -n "$env" ]; then
  echo "[sweep] FAILED — $((ncells - done_n)) cells unrecovered after $RETRIES retries (environmental: timeout/kill):$env"
  echo "[sweep]    inspect $STATUSDIR/<id>.{rc,log}; raise CELL_TIMEOUT or lower CONC and re-run."
  exit 1
fi
echo "[sweep] OK — all $ncells cells present, zero throws."
echo "[sweep] aggregate: npx tsx ts/experiments/nn-pfam-aggregate.ts $OUT $MANIFEST"
