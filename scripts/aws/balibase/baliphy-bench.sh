#!/usr/bin/env bash
# baliphy-bench.sh — EvolMoves vs BAli-Phy on matched data, model and wall clock.
#
# ⛔⛔ READ `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md` BEFORE INTERPRETING ANY NUMBER
# THIS PRINTS.  The claim "EvolMoves mixes topology worse than BAli-Phy" has been a recurring FALSE
# ALARM; every time it is traced, the two run the SAME algorithm (Gibbs-proportional-to-likelihood SPR,
# alignment marginalised at accept) at comparable per-ATTEMPT rates, and the only measured gap is
# RUNTIME per attempt.  This script is built to make that distinction unmissable: it reports the
# per-attempt rate and the per-SECOND rate as two separate blocks, because conflating them is trap 3.
#
# ★ THE HEADLINE METRIC IS RF PER SECOND, not RF per sample and never moves/sec.
#   - RF per SAMPLE is not comparable: the two tools thin differently (measured on BB12029: EvolMoves
#     117 samples in 60 s against BAli-Phy's 38, so a per-sample figure differs by the thinning ratio
#     before either sampler has done anything).
#   - moves/sec alone has MIS-REPORTED a change in this estate before: a minimal-envelope A/B read as a
#     1.14x win on ms/iter was 0.34x on RFdist/sec, because the cheaper move accepted half as often and
#     moved a shorter distance ([[minimal-envelope-topology-mixing-loss]]).
#   Both sides' trees go through BAli-Phy's OWN `trees-distances`, so the metric cannot favour either
#   implementation by construction.
#
# ⚠ WHAT IS NOT MATCHED — this is a joint sampler+model comparison, not sampler-only: substitution IS
#   matched (LG08 both sides), but the INDEL model is not.  EvolMoves runs TKF92 with FIXED rates;
#   BAli-Phy runs RS07 and SAMPLES per-branch indel rates.  A model-pinned mode is a TODO.
#
# ⚠ CPU ISOLATION IS A PRECONDITION, not a nicety ([[timed-ab-needs-cpu-isolation]]): this is a
#   wall-clock measurement, so anything else on the box corrupts it.  The script REFUSES to run above
#   LOAD_MAX (default 1.0) rather than quietly producing a number nobody can reproduce.
#
# Usage: baliphy-bench.sh <FAMILY> <WALL_SEC> [OUTDIR]
# Env: DATA (BAliBASE root) · MODEL (substitution JSON) · EM_MOVES · BURN (burn-in fraction, default .5)
#      LOAD_MAX (refuse above this 1-min load average; set 0 to skip the check)
set -uo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1

FAMILY=${1:?usage: baliphy-bench.sh FAMILY WALL_SEC [OUTDIR]}
WALL=${2:?usage: baliphy-bench.sh FAMILY WALL_SEC [OUTDIR]}
OUT=${3:-/tmp/baliphy-bench/$FAMILY}
DATA=${DATA:-$HOME/bio-datasets/data/bench1.0/bali3}
MODEL=${MODEL:-ts/__tests__/__data__/lg.json}
BURN=${BURN:-0.5}
LOAD_MAX=${LOAD_MAX:-1.0}
BP_BIN=${BP_BIN:-$HOME/baliphy/inst/bin}

# ⛔ The NATIVE binary, not the TS CLI.  The TS CLI is the retiring reference tier and is several times
#    slower; benchmarking it against BAli-Phy would understate the production engine and measure code
#    that is being deleted.  It runs in its default Throughput mode — the shipped configuration.
EM_BIN=${EM_BIN:-rust/target/release/evolmoves}
EM_MOVES=${EM_MOVES:---weight-align 2 --weight-branch 3 --weight-node 1 --weight-spra 1 --weight-nnia 1 --weight-nni 0 --weight-spra-pendant-mtm 3 --weight-slide-node-align 3 --slide-reach 3 --weight-scale 1 --weight-slide 2 --weight-slice-branch 2}

for t in "$EM_BIN" "$BP_BIN/bali-phy" "$BP_BIN/trees-distances"; do
  [ -x "$t" ] || { echo "missing or not executable: $t" >&2; exit 1; }
done
IN="$DATA/in/$FAMILY"
[ -f "$IN" ] || { echo "no input $IN" >&2; exit 1; }

if [ "$LOAD_MAX" != "0" ]; then
  LOAD=$(awk '{print $1}' /proc/loadavg)
  if awk -v l="$LOAD" -v m="$LOAD_MAX" 'BEGIN{exit !(l>m)}'; then
    echo "REFUSING: 1-min load average $LOAD exceeds LOAD_MAX=$LOAD_MAX." >&2
    echo "  This is a WALL-CLOCK benchmark; a loaded box makes the result unreproducible." >&2
    echo "  Wait for the box to idle, or set LOAD_MAX=0 to measure anyway (and say so in the report)." >&2
    exit 2
  fi
fi

mkdir -p "$OUT"
NSEQ=$(grep -c '^>' "$IN")
NCOL=$(awk '/^>/{next}{l+=length($0)} END{print l}' "$IN")
# ⚠ The native binary infers input FORMAT from the EXTENSION; BAliBASE `in/` files have none, so an
#   unsuffixed path is parsed as Stockholm and refused as "no sequence rows found".
cp "$IN" "$OUT/$FAMILY.fasta"

# --- EvolMoves -------------------------------------------------------------
# ⚠ `init` is TIMED AND REPORTED SEPARATELY, not hidden.  BAli-Phy builds its own starting alignment
#   INSIDE its budget, so charging EvolMoves nothing for the warm start would flatter it; folding the
#   warm start into the sampling budget would understate the sampler.  Both numbers are printed.
echo "[EvolMoves] warm start (BioNJ + aligner)..."
t0=$(date +%s)
"$EM_BIN" init -i "$OUT/$FAMILY.fasta" -m "$MODEL" -o "$OUT/em.warm.stk" -q > "$OUT/em.init.log" 2>&1
EM_INIT_RC=$?
EM_INIT=$(($(date +%s)-t0))
[ $EM_INIT_RC -eq 0 ] || { echo "init failed (rc=$EM_INIT_RC):"; cat "$OUT/em.init.log"; exit 1; }

echo "[EvolMoves] sampling ${WALL}s..."
t0=$(date +%s)
"$EM_BIN" mcmc -i "$OUT/em.warm.stk" -m "$MODEL" -n 100000000 -t 5 -s 1 \
  --max-seconds "$WALL" --band-width Infinity $EM_MOVES \
  --samples "$OUT/em.samples.stk" --move-stats "$OUT/em.moves.tsv" -o /dev/null \
  > "$OUT/em.mcmc.log" 2>&1
EM_WALL=$(($(date +%s)-t0))
grep -a '^#=GF NH ' "$OUT/em.samples.stk" 2>/dev/null | sed 's/^#=GF NH //' > "$OUT/em.trees"

# --- BAli-Phy --------------------------------------------------------------
# $BALIPHY_MOVE_STATS is the ihh/BAli-Phy `move-instrumentation` fork's per-move dump.  Its absence is
# what left the false-alarm finding's central question open; it is present on this machine.
echo "[BAli-Phy] sampling ${WALL}s (-S lg08, default RS07 indel)..."
# `:?` so an unset/empty OUT or FAMILY stops the shell instead of expanding to a top-level path.
rm -rf "${OUT:?}/${FAMILY:?}-1"
t0=$(date +%s)
( cd "$OUT" && BALIPHY_MOVE_STATS="$OUT/bp.moves.txt" timeout "$WALL" \
    "$BP_BIN/bali-phy" "$FAMILY.fasta" -S lg08 --seed=1 > bp.log 2>&1 )
BP_WALL=$(($(date +%s)-t0))
BP_TREES="$OUT/$FAMILY-1/C1.trees"

# --- metric ----------------------------------------------------------------
# rf_per_sec <treesfile> <wall> -> "lag1RF samples rf_per_sec", on the POST-BURN-IN suffix.
# ⚠ Burn-in is dropped from BOTH sides by the same fraction.  Including it would reward whichever tool
#   starts further from stationarity: early-chain RF is inflated by the walk in, and the two start
#   differently (EvolMoves from a BioNJ warm start, BAli-Phy from its own).
rf_per_sec() {
  local f=$1 wall=$2 n keep start lag1
  n=$(grep -c . "$f" 2>/dev/null || echo 0)
  [ "$n" -ge 4 ] || { echo "- $n -"; return; }
  start=$(awk -v n="$n" -v b="$BURN" 'BEGIN{printf "%d", n*b+1}')
  tail -n +"$start" "$f" > "$f.post"
  keep=$(grep -c . "$f.post")
  lag1=$("$BP_BIN/trees-distances" autocorrelation --metric topology "$f.post" 2>/dev/null \
         | awk '$1==1{print $2; exit}')
  [ -n "$lag1" ] || { echo "- $keep -"; return; }
  awk -v l="$lag1" -v k="$keep" -v w="$wall" 'BEGIN{printf "%.4f %d %.4f", l, k, l*(k-1)/w}'
}
read -r EM_LAG1 EM_N EM_RFS <<<"$(rf_per_sec "$OUT/em.trees" "$EM_WALL")"
read -r BP_LAG1 BP_N BP_RFS <<<"$(rf_per_sec "$BP_TREES" "$BP_WALL")"

# --- BAli-Phy per-attempt topology rate, from the DECODED MoveStats bins ----
# ⛔⛔ THE BIN SEMANTICS ARE READ FROM THE FORK'S SOURCE, NOT GUESSED — this is trap 1, the single
#    commonest way this comparison has gone wrong.  `SPR_stats` (src/mcmc/sample-topology-SPR.cc) builds
#    a Result of 2+bins slots:  counts[0] -> X0 = EVERY attempt, with "success" counting a move that
#    STAYED PUT;  counts[1+i] -> X(1+i) = the `dist == i` bin.  `dist` is 0 or 1 only.
#    ⇒ X1 = topology UNCHANGED, X2 = topology CHANGED.  **X2 is the dist>=1 bin.**
#    Reading X0 as the topology-change rate is the error the finding documents: measured on BB12029,
#    SPR (all) reports X0 = 86% "accept" while only 38 of its 230 attempts proposed a topology change
#    at all, and only 15.8% of THOSE were accepted.
# ⚠ NNI USES A DIFFERENT CONVENTION and must NOT be read the same way: sample-topology-NNI.cc builds
#    Result(2) with totals[1] = the mean BRANCH LENGTH before accepted swaps, so NNI's X1 is a length,
#    not a bin.  NNI is reported from X0 and flagged, never summed into the SPR total.
bp_spr_table() {
  [ -f "$OUT/bp.moves.txt" ] || { echo "  (no \$BALIPHY_MOVE_STATS dump — is this the instrumented fork?)"; return; }
  awk -F'\t' '
    $1 ~ /^SPR/ && $2=="X2" && $4+0>0 { t[$1]+=$4; a[$1]+=$3*$4 }
    END {
      for (m in t) { tt+=t[m]; aa+=a[m]
        printf "  %-22s %10d %10.1f %11.1f%%\n", m, t[m], a[m], 100*a[m]/t[m] }
      if (tt>0) printf "  %-22s %10d %10.1f %11.1f%%\n", "TOTAL (dist>=1)", tt, aa, 100*aa/tt
    }' "$OUT/bp.moves.txt"
}
em_topo_table() {
  [ -f "$OUT/em.moves.tsv" ] || { echo "  (no --move-stats)"; return; }
  awk -F'\t' '
    NR>1 && ($1=="reattachMtm"||$1=="pruneGraftAlign"||$1=="nniAlign"||$1=="slideNodeAlign"||$1=="nni"||$1=="pruneGraft") {
      printf "  %-22s %10d %10d %11.1f%%\n", $1, $3, $2, ($3>0?100*$2/$3:0); t+=$3; a+=$2 }
    END { if (t>0) printf "  %-22s %10d %10d %11.1f%%\n", "TOTAL", t, a, 100*a/t }' "$OUT/em.moves.tsv"
}

cat <<EOF

=========================================================================
 $FAMILY — $NSEQ sequences, $NCOL residues — budget ${WALL}s each
 BAli-Phy  $("$BP_BIN/bali-phy" --version 2>&1 | head -1 | cut -c1-60)
 box 1-min load at report time: $(awk '{print $1}' /proc/loadavg)   burn-in dropped: ${BURN}
=========================================================================

 THROUGHPUT  (the headline; RF/s = lag-1 RF x (samples-1) / wall, post burn-in)
   tool        wall   samples   lag-1 RF    RF/sec
   EvolMoves  ${EM_WALL}s   ${EM_N}        ${EM_LAG1}      ${EM_RFS}
   BAli-Phy   ${BP_WALL}s   ${BP_N}        ${BP_LAG1}      ${BP_RFS}
   EvolMoves warm start, NOT in the budget above: ${EM_INIT}s

 PER-ATTEMPT  (the control: is this a RUNTIME gap or a MIXING gap?)
                                 attempts   accepted  accept-rate
  (⚠ OURS counts every topology attempt incl. no-op proposals; BAli-Phy X2 is already dist>=1 filtered,
   so the two accept-RATES are not directly comparable — the ACCEPTED COUNTS at equal wall clock are.)
  EvolMoves topology moves:
$(em_topo_table)
  BAli-Phy SPR family, dist>=1 bin (X2) only:
$(bp_spr_table)
  BAli-Phy NNI family (X0 = all attempts; its X1 is a branch LENGTH, not a bin):
$(awk -F'\t' '$1 ~ /^NNI/ && $2=="X0" && $4+0>0 {printf "  %-22s %10d %10.1f %11.1f%%\n", $1, $4, $3*$4, 100*$3}' "$OUT/bp.moves.txt" 2>/dev/null | head -8)

 DECOMPOSITION (trap 3: break any per-second gap into attempts/s x change-per-attempt
                BEFORE saying anything about move quality)
$(awk -F'\t' '$2=="X0" && $4+0>0 { if ($1 ~ /^SPR/ || $1 ~ /^NNI/) topo+=$4 } END {
    printf "  BAli-Phy topology attempts: %d  (%.1f/s)\n", topo, topo/'"$BP_WALL"' }' "$OUT/bp.moves.txt" 2>/dev/null)
$(awk -F'\t' 'NR>1 && ($1=="reattachMtm"||$1=="pruneGraftAlign"||$1=="nniAlign"||$1=="slideNodeAlign"||$1=="nni"||$1=="pruneGraft") {t+=$3} END {
    printf "  EvolMoves topology attempts: %d  (%.1f/s)\n", t, t/'"$EM_WALL"' }' "$OUT/em.moves.tsv" 2>/dev/null)
  ⇒ If attempts/s differ by more than the change-per-attempt does, the gap is RUNTIME and no change
    to the move kernel can close it.  That has been the answer every time it has been measured.

 Artifacts in $OUT
=========================================================================
EOF
