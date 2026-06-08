#!/bin/bash
# M2 — Replica-ladder Phase E protein follow-ups, sequential runner.
#
# Runs the four M2 configs (E.1 → E.2 → E.3 → E.4) back-to-back, each via
# `npx tsx ts/experiments/benchmarks/run-recovery.ts`, capturing each one's
# stdout/stderr to /tmp/evolmoves-m2/<config-name>/run.log alongside its
# per-replicate JSON dump.
#
# Resume-safe per config via the recovery harness's per-chain snapshot path;
# re-running this script picks up partially-completed runs.  Never wipe the
# outdir.
#
# Reassigned 2026-06-08 from Lambda to Ada per user.
#
# Usage:
#   scripts/run-m2-sequential.sh [outdir]
# Default outdir: /tmp/evolmoves-m2

set -uo pipefail
cd "$(dirname "$0")/.."

OUTDIR="${1:-/tmp/evolmoves-m2}"
mkdir -p "$OUTDIR"

CONFIGS=(
  m2-e1-4leaf-protein-no-ladder
  m2-e2-4leaf-protein-sub-only-ladder
  m2-e3-4leaf-protein-modelwide-ladder
  m2-e4-4leaf-protein-no-ladder-linspace
)

echo "M2 sequential run starting at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "outdir: $OUTDIR"
echo ""

for name in "${CONFIGS[@]}"; do
  cfg="ts/experiments/benchmarks/configs/${name}.json"
  outsub="$OUTDIR/$name"
  mkdir -p "$outsub"
  log="$outsub/run.log"
  json="$outsub/result.json"

  echo "==> $(date -u +%Y-%m-%dT%H:%M:%SZ): launching $name"
  echo "    log:  $log"
  echo "    json: $json"

  start=$(date +%s)
  # Per-chain snapshots land in $outsub/snapshots/ (the harness derives them
  # from RecoveryConfig.snapshotDir if set, else from cwd; we cd into outsub
  # so any default path lands here).
  (cd "$outsub" && npx tsx "$OLDPWD/ts/experiments/benchmarks/run-recovery.ts" "$OLDPWD/$cfg") > "$log" 2>&1
  rc=$?
  end=$(date +%s)
  elapsed=$(( end - start ))

  if [ "$rc" -eq 0 ]; then
    echo "    PASS  ($elapsed s)"
  else
    echo "    FAIL  ($elapsed s, exit $rc) — see $log"
    # Continue to the next config rather than aborting the whole sequence;
    # the failed config can be re-run after the sequence is done.
  fi
  echo ""
done

echo "M2 sequential run finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
