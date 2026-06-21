#!/usr/bin/env bash
# baliphy-bench.sh — treat BAli-Phy as the topology-mixing bar.
#
# For one BAliBASE family, run EvolMoves and BAli-Phy at matched wall-clock +
# matched substitution model (LG08), and report each sampler's TOPOLOGY MIXING
# (lag-1 consecutive-sample RF distance, the per-sample topology-change rate) and
# EvolMoves' full per-move profile (acceptance + ESJD/s + RF/s, from the new
# --diagnostics-json instrumentation).  This is the standing "are we meeting the
# bar" dashboard we re-run as we improve moves.
#
# CAVEAT (printed below): BAli-Phy uses RS07 indel + SAMPLES per-branch indel
# rates; EvolMoves uses fixed TKF92.  So this compares sampler+model jointly, not
# sampler-only.  Substitution is matched (LG08).  Model-pinned mode is a TODO.
#
# Usage: baliphy-bench.sh <FAMILY> <WALL_SEC> [OUTDIR]
#   FAMILY    BAliBASE family id (e.g. BB12029); input read from $DATA/in/$FAMILY
#   WALL_SEC  per-sampler wall-clock budget (each sampler runs this long)
# Env overrides:
#   DATA      BAliBASE root (default ~/bio-datasets/data/bench1.0/bali3)
#   MODEL     substitution JSON (default ts/__tests__/__data__/lg.json)
#   EM_MOVES  EvolMoves move-weight flags (default: full slice/gibbs mix)
#   MAMBA     micromamba bin (default ~/baliphy/bin/micromamba)
set -uo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1

FAMILY=${1:?usage: baliphy-bench.sh FAMILY WALL_SEC [OUTDIR]}
WALL=${2:?usage: baliphy-bench.sh FAMILY WALL_SEC [OUTDIR]}
OUT=${3:-/tmp/baliphy-bench/$FAMILY}
DATA=${DATA:-$HOME/bio-datasets/data/bench1.0/bali3}
MODEL=${MODEL:-ts/__tests__/__data__/lg.json}
MAMBA=${MAMBA:-$HOME/baliphy/bin/micromamba}
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$HOME/baliphy/mamba}
MM="$MAMBA run -n baliphy"
CLI="node_modules/.bin/tsx ts/cli/evolmoves.ts"
# Default EvolMoves mix: full band, alignment Gibbs + the realign-marginal
# topology movers we are benchmarking — reattach-MTM (SPRA + K-try pendant
# resample) and the reach-3 SlideNodeAlign — plus the peeled SliceBranch length
# sampler.  (gibbsSPR + slicedSlideNodeAlign were folded into reattachMTM /
# SlideNodeAlign in the reattach-MTM refactor and their CLI flags removed.)
EM_MOVES=${EM_MOVES:---weight-align 2 --weight-branch 3 --weight-node 1 --weight-spra 1 --weight-nnia 1 --weight-nni 0 --weight-spra-pendant-mtm 3 --weight-slide-node-align 3 --slide-reach 3 --weight-scale 1 --weight-slide 2 --weight-slice-branch 2}

mkdir -p "$OUT"
IN="$DATA/in/$FAMILY"
[ -f "$IN" ] || { echo "no input $IN" >&2; exit 1; }
NSEQ=$(grep -c '>' "$IN")
echo "### baliphy-bench: $FAMILY ($NSEQ seqs), ${WALL}s/sampler, model LG08 ###"

# --- EvolMoves -------------------------------------------------------------
echo "[EvolMoves] init warm-start + mcmc (full band, reattach-MTM + SlideNodeAlign + SliceBranch)..."
EVOLMOVES_DISABLE_WGSL=1 timeout $((WALL+60)) $CLI init -i "$IN" -m "$MODEL" -o "$OUT/em.warm.stk" -q > "$OUT/em.init.log" 2>&1
t0=$(date +%s)
EVOLMOVES_DISABLE_WGSL=1 $CLI mcmc -i "$OUT/em.warm.stk" -m "$MODEL" \
  -n 100000000 -t 5 -s 1 --max-seconds "$WALL" --band-width Infinity $EM_MOVES \
  --samples "$OUT/em.samples.stk" --diagnostics-json "$OUT/em.diag.json" -o /dev/null \
  > "$OUT/em.mcmc.log" 2>&1
EM_WALL=$(($(date +%s)-t0))
grep -a '^#=GF NH ' "$OUT/em.samples.stk" 2>/dev/null | sed 's/^#=GF NH //' > "$OUT/em.trees"
EM_N=$(wc -l < "$OUT/em.trees")
EM_RF=$($MM trees-distances autocorrelation --metric topology "$OUT/em.trees" 2>/dev/null | sed -n '2p' | awk '{print $2}')

# --- BAli-Phy --------------------------------------------------------------
echo "[BAli-Phy] -S lg08 (default RS07 indel)..."
rm -rf "$OUT/$FAMILY-1"
( cd "$OUT" && EVOLMOVES_DISABLE_WGSL=1 timeout "$WALL" $MM bali-phy "$IN" -S lg08 --seed=1 > bp.log 2>&1 )
BP_TREES="$OUT/$FAMILY-1/C1.trees"
# Sample count = rows in C1.log (one per logged iteration) minus its header.
BP_LOG="$OUT/$FAMILY-1/C1.log"
BP_N=$([ -f "$BP_LOG" ] && echo $(( $(wc -l < "$BP_LOG") - 1 )) || echo '?')
BP_RF=$($MM trees-distances autocorrelation --metric topology "$BP_TREES" 2>/dev/null | sed -n '2p' | awk '{print $2}')

# --- report ----------------------------------------------------------------
echo
echo "================= $FAMILY : topology mixing (lag-1 consecutive-sample RF) ================="
printf "  %-12s  samples=%-6s  lag1-RF=%s\n" "EvolMoves" "$EM_N" "${EM_RF:-n/a}"
printf "  %-12s  samples=%-6s  lag1-RF=%s\n" "BAli-Phy"  "$BP_N" "${BP_RF:-n/a}"
echo "  (higher lag1-RF = faster per-sample topology mixing; ~0 = frozen)"
echo
echo "================= EvolMoves per-move profile (from --diagnostics-json) ================="
python3 - "$OUT/em.diag.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(f"  samples={d['samples']} iters={d['iterations']} finalLogL={d['finalLogLikelihood']} stop={d['stopReason']}")
print(f"  {'move':28s} {'acc/prop':>12s} {'acc%':>6s} {'acc/s':>7s} {'esjd/s':>9s} {'RF/s':>8s} {'topoΔ':>6s}")
for m in sorted(d['moves'], key=lambda x:-x.get('rfJumpPerSec',0)):
    print(f"  {m['type']:28s} {str(m['accepted'])+'/'+str(m['proposed']):>12s} "
          f"{100*m['acceptRate']:>5.1f}% {m['acceptsPerSec']:>7.2f} {m['esjdPerSec']:>9.2f} "
          f"{m.get('rfJumpPerSec',0):>8.3f} {m.get('topoChanges',0):>6d}")
PY
echo
echo "MODEL CAVEAT: BAli-Phy uses RS07 indel + samples per-branch indel rates; EvolMoves uses fixed TKF92."
echo "  Substitution matched (LG08). This benchmarks sampler+model jointly. Artifacts in $OUT/"
