#!/usr/bin/env bash
# reattach-cost-benefit.sh — is reattachMtm's K / attach-policy cost BUYING anything?
#
# ⛔ WHY THIS EXISTS.  ✔ MEASURED (BB12029, isolated, 30 s each): reattachMtm costs
#   33.3 ms/attempt at K=1 + uniform attach, and 312.5 ms at the DEFAULT K=4 + likelihood —
#   a 9.4x self-inflicted multiplier, which on the default mix is ~73 % of total wall clock.
#   The split: ~178 ms for the 3 extra pendant tries (each a full realign), ~101 ms for the
#   all-candidate attach scan.
#
# ⛔⛔ THAT IS NOT BY ITSELF AN ARGUMENT TO LOWER K.  The expensive configuration presumably
#   buys mixing per attempt; the question is whether it buys MORE than 9.4x, because that is
#   what it costs.  Answering it with moves/sec would repeat the exact error the
#   minimal-envelope A/B made: that change read as a 1.14x WIN on ms/iter and was 0.34x on
#   RFdist/sec, because the cheaper move accepted half as often and jumped a shorter distance
#   ([[minimal-envelope-topology-mixing-loss]]).  ⇒ the metric here is RF PER SECOND at matched
#   wall clock, never attempts/sec.
#
# ⚠ CPU ISOLATION IS A PRECONDITION ([[timed-ab-needs-cpu-isolation]]): matched wall clock means
#   nothing if the box is shared.  Refuses above LOAD_MAX.
#
# Usage: reattach-cost-benefit.sh <warm.stk> <wall_sec> [outdir]
set -uo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
WARM=${1:?usage: reattach-cost-benefit.sh WARM.stk WALL_SEC [OUTDIR]}
WALL=${2:?usage: reattach-cost-benefit.sh WARM.stk WALL_SEC [OUTDIR]}
OUT=${3:-/tmp/reattach-cb}
MODEL=${MODEL:-ts/__tests__/__data__/lg.json}
BP_BIN=${BP_BIN:-$HOME/baliphy/inst/bin}
LOAD_MAX=${LOAD_MAX:-1.0}
EM=${EM_BIN:-rust/target/release/evolmoves}
if [ "$LOAD_MAX" != "0" ]; then
  LOAD=$(awk '{print $1}' /proc/loadavg)
  awk -v l="$LOAD" -v m="$LOAD_MAX" 'BEGIN{exit !(l>m)}' && {
    echo "REFUSING: load $LOAD > $LOAD_MAX; a matched-wall-clock A/B needs an idle box." >&2; exit 2; }
fi
mkdir -p "$OUT"
# The bench move mix, with reattachMtm's two cost knobs varied.
BASE="--weight-align 2 --weight-branch 3 --weight-node 1 --weight-spra 1 --weight-nnia 1 --weight-nni 0 --weight-spra-pendant-mtm 3 --weight-slide-node-align 3 --slide-reach 3 --weight-scale 1 --weight-slide 2 --weight-slice-branch 2"
printf "%-26s %9s %9s %9s %11s %10s\n" config iters reattach accepted lag1RF RF/sec
for cfg in "K4_lik:--pendant-tries 4 --reattach-attach likelihood" \
           "K1_lik:--pendant-tries 1 --reattach-attach likelihood" \
           "K4_uni:--pendant-tries 4 --reattach-attach uniform" \
           "K1_uni:--pendant-tries 1 --reattach-attach uniform"; do
  name=${cfg%%:*}; flags=${cfg#*:}
  "$EM" mcmc -i "$WARM" -m "$MODEL" -n 100000000 -t 5 -s 1 \
    --max-seconds "$WALL" --band-width Infinity $BASE $flags \
    --samples "$OUT/$name.stk" --move-stats "$OUT/$name.tsv" -o /dev/null > /dev/null 2>&1
  grep -a '^#=GF NH ' "$OUT/$name.stk" 2>/dev/null | sed 's/^#=GF NH //' > "$OUT/$name.trees"
  n=$(grep -c . "$OUT/$name.trees"); [ "$n" -lt 4 ] && { printf "%-26s  (too few samples)\n" "$name"; continue; }
  # ⚠ Drop the burn-in from BOTH arms by the same fraction: early-chain RF is inflated by the
  #   walk-in, and all four arms start from the same warm state, so an un-trimmed comparison
  #   rewards whichever arm wanders fastest rather than whichever mixes best.
  start=$(awk -v n="$n" 'BEGIN{printf "%d", n*0.5+1}')
  tail -n +"$start" "$OUT/$name.trees" > "$OUT/$name.post"
  k=$(grep -c . "$OUT/$name.post")
  lag1=$("$BP_BIN/trees-distances" autocorrelation --metric topology "$OUT/$name.post" 2>/dev/null | awk '$1==1{print $2; exit}')
  read -r it rt ra < <(awk -F'\t' 'NR>1{if($1=="iterations")i=$3; if($1=="reattachMtm"){t=$3;a=$2}} END{print i, t, a}' "$OUT/$name.tsv")
  awk -v n="$name" -v i="$it" -v t="$rt" -v a="$ra" -v l="$lag1" -v k="$k" -v w="$WALL" \
    'BEGIN{printf "%-26s %9d %9d %9d %11s %10.4f\n", n, i, t, a, (l==""?"-":l), (l==""?0:l*(k-1)/w)}'
done
echo
echo "⇒ Compare the RF/sec column, NOT iters.  If K4_lik's RF/sec is not ~9.4x K1_uni's,"
echo "  the default is paying 9.4x the wall clock for less than 9.4x the mixing."
