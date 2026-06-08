#!/bin/bash
# M2-F sequential runner: F.1 (6-leaf protein, no-ladder vs ladder) then
# F.2 (8-leaf protein, no-ladder vs ladder).  F.3 and F.4 are conditional
# on F.2 results — keep them OUT of the default sequence; launch separately.
#
# Each config is run via run-recovery.ts (which already drives chain-parallel
# replicates).  Per-config wall ~1-12 hr (no-ladder fast, ladder 4x slower).
# Estimated total for {F.1, F.2}: ~17 hr on Ada (24 cores, gpuPolicy=felsenstein).
#
# Resume-safe: re-running picks up at the per-chain ckpt and skips already-
# finished configs (the parent run-recovery.ts handles the per-chain resume).
# **Never wipe /tmp/evolmoves-m2f.**
#
# Usage:
#   scripts/run-m2f-sequential.sh [outdir]
# Default outdir: /tmp/evolmoves-m2f

set -uo pipefail
cd "$(dirname "$0")/.."

OUTDIR="${1:-/tmp/evolmoves-m2f}"
mkdir -p "$OUTDIR"

# F.1 then F.2.  F.3 and F.4 are conditional on F.2 outcome — not launched here.
CONFIGS=(
  m2-f1a-6leaf-protein-no-ladder
  m2-f1b-6leaf-protein-sub-only-ladder
  m2-f2a-8leaf-protein-no-ladder
  m2-f2b-8leaf-protein-sub-only-ladder
)

echo "M2-F sequential run starting at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "outdir: $OUTDIR"
echo "configs (in order): ${CONFIGS[*]}"
echo ""

for name in "${CONFIGS[@]}"; do
  cfg="ts/experiments/benchmarks/configs/${name}.json"
  outsub="$OUTDIR/$name"
  mkdir -p "$outsub"
  log="$outsub/run.log"

  if [ -f "$outsub/done" ]; then
    echo "==> $(date -u +%Y-%m-%dT%H:%M:%SZ): SKIP $name (already done)"
    continue
  fi

  echo "==> $(date -u +%Y-%m-%dT%H:%M:%SZ): launching $name"
  echo "    log: $log"

  start=$(date +%s)
  (cd "$outsub" && npx tsx "$OLDPWD/ts/experiments/benchmarks/run-recovery.ts" "$OLDPWD/$cfg") > "$log" 2>&1
  rc=$?
  end=$(date +%s)
  elapsed=$(( end - start ))

  if [ "$rc" -eq 0 ]; then
    echo "    PASS  ($elapsed s)"
    touch "$outsub/done"
  else
    echo "    FAIL  ($elapsed s, exit $rc) — see $log; continuing"
  fi
  echo ""
done

echo "M2-F sequential run finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
