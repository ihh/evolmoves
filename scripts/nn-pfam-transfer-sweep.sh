#!/bin/bash
# Cross-family TRANSFER sweep — one process per FOLD (held-out family); same hardening as nn-pfam-sweep.sh.
# Each fold trains ONE residual on the OTHER families and deploys it ZERO-SHOT on the held-out family's
# subsamples.  CPU-ONLY (plain tsx, gpuPolicy neither).  Metric: reattachMtm acceptance + topology ESS.
#
# A throw is a bug (CLAUDE.md): retried only for environmental failures; a genuine throw HALTS (exit 2).
#
#   OUT=/tmp/nn-transfer.jsonl bash scripts/nn-pfam-transfer-sweep.sh
#   npx tsx ts/experiments/nn-pfam-transfer-aggregate.ts $OUT $STATUSDIR/manifest.txt
set -u
cd /home/yam/evolmoves || exit 1

FAMILIES=${FAMILIES:-"PF00013 PF00046 PF00014 PF00076 PF00018 PF13499"}
OUT=${OUT:-/tmp/nn-transfer.jsonl}
STATUSDIR=${STATUSDIR:-${OUT%.jsonl}.status}
TARGET=${TARGET:-0.30}
K=${K:-12}
ROUNDS=${ROUNDS:-30}
TRAINITERS=${TRAINITERS:-100}
ABITERS=${ABITERS:-2000}
TESTSUB=${TESTSUB:-3}
CONC=${CONC:-6}
CELL_TIMEOUT=${CELL_TIMEOUT:-10800}
RETRIES=${RETRIES:-2}
TSX=${TSX:-node_modules/.bin/tsx}

rm -rf "$STATUSDIR"; mkdir -p "$STATUSDIR"
: > "$OUT"; MANIFEST="$STATUSDIR/manifest.txt"; : > "$MANIFEST"; : > "$STATUSDIR/progress.log"

FAMCSV=$(echo "$FAMILIES" | tr -s ' ' ',')   # comma-separated ⇒ ONE arg, survives the xargs→bash-c nesting (no quoting)
declare -A CMD_OF
for ho in $FAMILIES; do
  id="ho_${ho}"
  echo "$id" >> "$MANIFEST"
  CMD_OF[$id]="EVOLMOVES_DISABLE_WGSL=1 timeout --kill-after=30s ${CELL_TIMEOUT}s $TSX ts/experiments/nn-pfam-transfer.ts --held-out $ho --families $FAMCSV --target-identity $TARGET --subsample $K --rounds $ROUNDS --train-iters $TRAINITERS --ab-iters $ABITERS --test-subsamples $TESTSUB --reward-weights 1,0,0 --lr 0.02 --seed 1000 --cell-id $id --out-json $OUT"
done
nfold=$(wc -l < "$MANIFEST")
echo "[transfer] $nfold folds (held-out families), K=$K target $TARGET, rounds $ROUNDS, ab-iters $ABITERS, test-sub $TESTSUB, CONC=$CONC → $OUT"
echo "[transfer] LIVE: tail -f $STATUSDIR/progress.log | per-fold: tail $STATUSDIR/<ho_FAM>.log | partial: npx tsx ts/experiments/nn-pfam-transfer-aggregate.ts $OUT $MANIFEST --allow-incomplete"

cell_status () {
  local id="$1" rc
  [ -f "$STATUSDIR/$id.rc" ] || { echo env; return; }
  rc=$(cat "$STATUSDIR/$id.rc" 2>/dev/null)
  if [ "$rc" = "0" ]; then grep -qF "\"cellId\":\"${id}_s0\"" "$OUT" && echo done || echo throw
  elif [ "$rc" = "1" ]; then echo throw; else echo env; fi
}
run_ids () {
  local cmds; cmds=$(mktemp)
  for id in $1; do
    printf '%s\n' "( ${CMD_OF[$id]} ; rc=\$?; echo \$rc > $STATUSDIR/$id.rc; echo \"\$(date +%T) done $id rc=\$rc [\$(wc -l < $OUT) rows]\" >> $STATUSDIR/progress.log ) >> $STATUSDIR/$id.log 2>&1"
  done > "$cmds"
  xargs -P "$CONC" -I {} bash -c '{}' < "$cmds"
  rm -f "$cmds"
}

echo "[transfer] start: $(date)"
run_ids "$(cat "$MANIFEST")"
attempt=0
while [ "$attempt" -lt "$RETRIES" ]; do
  retry=""; while read -r id; do [ "$(cell_status "$id")" = "env" ] && retry="$retry $id"; done < "$MANIFEST"
  [ -z "$retry" ] && break; attempt=$((attempt + 1)); echo "[transfer] retry $attempt/$RETRIES (env):$retry ($(date))"; run_ids "$retry"
done
threw=""; env=""; done_n=0
while read -r id; do case "$(cell_status "$id")" in done) done_n=$((done_n+1));; throw) threw="$threw $id";; env) env="$env $id";; esac; done < "$MANIFEST"
echo "[transfer] end: $(date) ; done=$done_n/$nfold ; rows=$(wc -l < "$OUT")"
if [ -n "$threw" ]; then
  echo "[transfer] !! A FOLD THREW — a bug to root-cause (CLAUDE.md), not attrition. threw:$threw"
  for id in $threw; do echo "--- $id (rc=$(cat "$STATUSDIR/$id.rc" 2>/dev/null))---"; tail -4 "$STATUSDIR/$id.log" 2>/dev/null; done
  exit 2
fi
[ -n "$env" ] && { echo "[transfer] FAILED — env-unrecovered folds:$env (see $STATUSDIR)"; exit 1; }
echo "[transfer] OK — all $nfold folds present."
echo "[transfer] aggregate: npx tsx ts/experiments/nn-pfam-transfer-aggregate.ts $OUT $MANIFEST"
