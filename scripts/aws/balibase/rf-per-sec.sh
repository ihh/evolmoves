#!/usr/bin/env bash
# rf-per-sec.sh — the throughput metric, computed at BOTH native and MATCHED sampling granularity.
#
# ⛔ WHY A MATCHED-GRANULARITY VARIANT EXISTS, and why quoting only the native one is misleading.
# `RF/sec = lag-1 RF x (samples-1) / wall` estimates the topology distance TRAVERSED per second by
# summing consecutive-sample hops.  That sum UNDERCOUNTS whenever the walk doubles back between
# samples — so the estimate degrades as sampling gets COARSER, and the two tools are not sampled at the
# same rate.  They cannot be: a BAli-Phy "iteration" is a full SWEEP over all moves and it writes one
# tree per sweep, while EvolMoves writes one per `-t` single MOVES (trap 2 of the false-alarm finding:
# the units differ).  ✔ MEASURED on BB12029 at 60 s: EvolMoves 117 samples against BAli-Phy's 38, i.e.
# BAli-Phy is sampled ~3x more coarsely and is therefore undercounted ~3x harder.
# ⇒ The bias has a KNOWN DIRECTION: it flatters the finer-sampled tool.  Subsampling the finer chain
#   down to the coarser one's count makes the granularity — and so the bias — symmetric.
# ⚠ Report BOTH.  If the two variants disagree in DIRECTION, the comparison is granularity-limited and
#   neither number should be quoted as a result.
#
# Usage: rf-per-sec.sh <trees-A> <wallA> <trees-B> <wallB> [labelA] [labelB] [burn]
set -uo pipefail
A=${1:?}; WA=${2:?}; B=${3:?}; WB=${4:?}; LA=${5:-A}; LB=${6:-B}; BURN=${7:-0.5}
TD=${BP_BIN:-$HOME/baliphy/inst/bin}/trees-distances
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

post() {  # drop the burn-in prefix
  local f=$1 n start
  n=$(grep -c . "$f")
  start=$(awk -v n="$n" -v b="$BURN" 'BEGIN{printf "%d", n*b+1}')
  tail -n +"$start" "$f" | grep -c . > /dev/null
  tail -n +"$start" "$f"
}
lag1() { "$TD" autocorrelation --metric topology "$1" 2>/dev/null | awk '$1==1{print $2; exit}'; }
rfs()  { awk -v l="$1" -v k="$2" -v w="$3" 'BEGIN{ if(k<2||l==""){print "-"} else printf "%.4f", l*(k-1)/w }'; }

post "$A" > "$WORK/a"; post "$B" > "$WORK/b"
NA=$(grep -c . "$WORK/a"); NB=$(grep -c . "$WORK/b")

printf "%-12s %8s %10s %10s %10s\n" tool wall samples lag-1RF RF/sec
for pair in "$LA:$WORK/a:$NA:$WA" "$LB:$WORK/b:$NB:$WB"; do
  IFS=: read -r lab f n w <<<"$pair"
  printf "%-12s %7ss %10d %10s %10s\n" "$lab" "$w" "$n" "$(lag1 "$f")" "$(rfs "$(lag1 "$f")" "$n" "$w")"
done

# --- matched granularity: thin the finer chain to the coarser one's count ---
M=$(( NA < NB ? NA : NB ))
echo
echo "matched granularity ($M samples each, the coarser chain's count):"
for pair in "$LA:$WORK/a:$NA:$WA" "$LB:$WORK/b:$NB:$WB"; do
  IFS=: read -r lab f n w <<<"$pair"
  # keep every ceil(n/M)-th line, so a chain already at M is untouched
  awk -v n="$n" -v m="$M" 'BEGIN{step=int((n+m-1)/m); if(step<1)step=1} (NR-1)%step==0' "$f" > "$f.m"
  k=$(grep -c . "$f.m")
  printf "%-12s %7ss %10d %10s %10s\n" "$lab" "$w" "$k" "$(lag1 "$f.m")" "$(rfs "$(lag1 "$f.m")" "$k" "$w")"
done
