#!/bin/bash
# Local multi-core SBC fan-out (V-phase: $0 AWS — runs on THIS box's CPU cores,
# not EC2; the AWS scripts in scripts/aws/ launch spot instances instead).
#
# Launches shardIndex [START..END] of an sbc-config as parallel local
# `run-sbc.ts` processes (one per core), each streaming records.jsonl +
# truths.jsonl into <OUTDIR>/shard-NNN/.  Resume-safe: re-running reuses the
# existing records.jsonl (run-sbc skips completed reps) — never wipe OUTDIR.
#
# Usage:
#   scripts/run-sbc-local.sh <config-name> <start> <end> <outdir> [concurrency]
#
#   Lambda (V3, reps 0-499):  scripts/run-sbc-local.sh v3-protein-4leaf-r1000  0 19 /tmp/evolmoves-v3
#   Ada    (V3, reps 500-999): scripts/run-sbc-local.sh v3-protein-4leaf-r1000 20 39 /tmp/evolmoves-v3
#
# After both boxes finish, sync each box's OUTDIR to S3 and aggregate:
#   aws s3 sync /tmp/evolmoves-v3 s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/v3-protein-r1000/<box>/
#   python3 scripts/sbc/aggregate.py s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/v3-protein-r1000/

set -uo pipefail
cd "$(dirname "$0")/.."

# GPU policy (opt-in CPU-lock).  This fan-out does NOT force WGSL off.  Where the
# node has a Dawn adapter (e.g. Ada) the Felsenstein/triad-gap kernels offload to
# the otherwise-idle GPU (appears help-or-neutral); plain `npx tsx` (Lambda) has
# no adapter so everything runs CPU/WASM regardless.  To FORCE all-CPU — for
# precision-uniform shards, or a small-VRAM card at OOM risk under N processes —
# `export EVOLMOVES_DISABLE_WGSL=1` before launching.  (NB: config.forceCpuForward
# gates ONLY the SMIDE Forward, not Felsenstein/triad — see
# doc handoff / memory forcecpu-vs-disable-wgsl.)  To actually ENGAGE the GPU on a
# box that needs the wrapper, launch under `node-gpu --import tsx` (TODO: make the
# launcher configurable; currently hardcoded to `npx tsx`).

CONFIG_NAME="${1:?usage: run-sbc-local.sh <config-name> <start> <end> <outdir> [concurrency]}"
START="${2:?need start shard index}"
END="${3:?need end shard index}"
OUTDIR="${4:?need output dir}"
CONCURRENCY="${5:-$(( END - START + 1 ))}"

CONFIG_FILE="ts/experiments/sbc-configs/${CONFIG_NAME}.json"
[ -f "$CONFIG_FILE" ] || { echo "ABORT: config not found: $CONFIG_FILE" >&2; exit 1; }
command -v python3 >/dev/null || { echo "ABORT: python3 required (per-shard config render)" >&2; exit 1; }
mkdir -p "$OUTDIR"

echo "config:      $CONFIG_NAME"
echo "shards:      $START..$END  ($(( END - START + 1 )) processes)"
echo "concurrency: $CONCURRENCY   (box has $(nproc) cores)"
echo "outdir:      $OUTDIR   (resume-safe; existing records.jsonl reused)"
echo ""

launch_shard() {
  local idx="$1"
  local pad sdir scfg
  pad=$(printf "%03d" "$idx")
  sdir="$OUTDIR/shard-$pad"
  mkdir -p "$sdir"
  scfg="$sdir/config.json"
  # Render a per-shard config with shardIndex overridden (mirrors
  # scripts/aws/launch-sbc-shard.sh) so each process owns its replicate range.
  python3 -c "import json; c=json.load(open('$CONFIG_FILE')); c['shardIndex']=$idx; json.dump(c, open('$scfg','w'), indent=2)"
  echo "  -> shard $pad : $sdir/run.log"
  # Launcher is configurable: default `npx tsx` (plain node, CPU on a box without
  # a Dawn adapter).  To ENGAGE the GPU (Felsenstein/triad offload), set e.g.
  # SBC_LAUNCHER="$HOME/.local/bin/node-gpu --import tsx".  Pair with
  # EVOLMOVES_DISABLE_WGSL=1 to force all-CPU under the same node binary.
  SBC_RECORDS_PATH="$sdir/records.jsonl" SBC_TRUTHS_PATH="$sdir/truths.jsonl" \
    ${SBC_LAUNCHER:-npx tsx} ts/experiments/run-sbc.ts "$scfg" > "$sdir/run.log" 2>&1 &
}

inflight=0
for idx in $(seq "$START" "$END"); do
  launch_shard "$idx"
  inflight=$(( inflight + 1 ))
  if [ "$inflight" -ge "$CONCURRENCY" ]; then
    wait -n          # bash 4.3+; wait for any one shard to finish, then launch the next
    inflight=$(( inflight - 1 ))
  fi
done
wait
echo ""
echo "All shards [$START..$END] of $CONFIG_NAME complete."
echo "Records: $OUTDIR/shard-*/records.jsonl   Truths: $OUTDIR/shard-*/truths.jsonl"
echo "Next: aws s3 sync $OUTDIR s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/v3-protein-r1000/\$(hostname -s)/"
