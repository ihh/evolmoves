#!/bin/bash
# On-instance BAliBASE campaign runner — parallel across families.
#
# Faithful port of the local /tmp/balicamp/run.sh per-family pipeline
# (MUSCLE baseline + init top-K warm-start -> floor branch lengths ->
# hands-free MCMC with a size-scaled --max-seconds cap -> MEA tcs+sps ->
# score full+core), with three additions for the cloud run:
#   1. fans out across families with `xargs -P` (longest-first for makespan),
#   2. retains the FULL posterior trace per family (gzipped Stockholm samples),
#   3. uploads each family's outputs to S3 incrementally as it finishes
#      (so a mid-run instance death still preserves completed work, and
#      progress is observable live in the bucket).
#
# The per-family wall budget is the SAME mcap formula as local — the
# eigendecomp + exp-cache speedups go into MORE samples per family at fixed
# wall time, not a shorter run (user's explicit choice).
#
# Modes:
#   run-campaign.sh                 -> orchestrator (fan out across families)
#   run-campaign.sh --one F n L     -> run a single family (invoked by xargs)
#
# Env (orchestrator exports these; workers inherit):
#   REPO     repo checkout dir            (default: cwd)
#   DATA     dir with in/ and ref/        (required)
#   MODEL    substitution model json      (default: ts/__tests__/__data__/lg.json)
#   MUSCLE   muscle binary                (default: /usr/local/bin/muscle)
#   OUT      local output dir             (default: /tmp/evolmoves-out)
#   S3_OUT   s3://.../<run>  (optional)   -> per-family incremental upload
#   NPROC    parallel workers             (default: nproc)
#   TGT      target alignment-ESS         (default: 100)
#   TKFLAGS  init warm-start flags        (default: top-K, gap/match thresholds 0)
#   INIT_CAP init wall cap (s)            (default: 900)
#   MCAP_MIN MCAP_MAX  mcmc cap clamp (s) (default: 180 / 1800)
#   FAMILIES families tsv (F\tn\tL)       (default: scripts/aws/balibase/families.tsv)
set -uo pipefail

REPO=${REPO:-$(pwd)}
cd "$REPO"
export DISABLE_WGSL=1          # GPU off (matches local); WASM Felsenstein on via rust/pkg

DATA=${DATA:?set DATA to the dir containing in/ and ref/}
MODEL=${MODEL:-ts/__tests__/__data__/lg.json}
MUSCLE=${MUSCLE:-/usr/local/bin/muscle}
OUT=${OUT:-/tmp/evolmoves-out}
S3_OUT=${S3_OUT:-}
TGT=${TGT:-100}
TKFLAGS=${TKFLAGS:---top-k-factor 0.3 --gap-factor 0 --match-prob-threshold 0}
INIT_CAP=${INIT_CAP:-900}
MCAP_MIN=${MCAP_MIN:-180}
MCAP_MAX=${MCAP_MAX:-1800}
MCMC_MULT=${MCMC_MULT:-1}   # scale the whole per-family MCMC wall budget (10 = 10x run)
FAMILIES=${FAMILIES:-scripts/aws/balibase/families.tsv}
CLI="node_modules/.bin/tsx ts/cli/evolmoves.ts"

mkdir -p "$OUT"/{traces,consensus,logs,results.d,warm}

mcap () { python3 -c "n=$1;L=$2;print(min($MCAP_MAX,max($MCAP_MIN,round($MCMC_MULT*180*n*L*L/2e6))))"; }
g () { echo "$1" | grep -o '[01]\.[0-9][0-9][0-9][0-9]' | head -1; }
score4 () {  # "fSPS fTCS cSPS cTCS" for MSA $1 vs ref $2 (dashes if unscorable)
  local fl cr
  fl=$($CLI score-msa -t "$1" -r "$2" 2>/dev/null); cr=$($CLI score-msa -t "$1" -r "$2" --core-blocks 2>/dev/null)
  echo "$(g "$(echo "$fl"|grep '^SPS')") $(g "$(echo "$fl"|grep '^TCS')") $(g "$(echo "$cr"|grep '^SPS')") $(g "$(echo "$cr"|grep '^TCS')")"
}

upload_family () {  # push one family's artefacts to S3 (if S3_OUT set)
  local F=$1
  [ -n "$S3_OUT" ] || return 0
  aws s3 cp "$OUT/results.d/$F.tsv"          "$S3_OUT/results.d/$F.tsv"          --no-progress 2>/dev/null || true
  [ -s "$OUT/traces/$F.samples.stk.gz" ]   && aws s3 cp "$OUT/traces/$F.samples.stk.gz"   "$S3_OUT/traces/$F.samples.stk.gz"   --no-progress 2>/dev/null || true
  [ -s "$OUT/consensus/$F.tcs.fasta" ]     && aws s3 cp "$OUT/consensus/$F.tcs.fasta"     "$S3_OUT/consensus/$F.tcs.fasta"     --no-progress 2>/dev/null || true
  [ -s "$OUT/consensus/$F.sps.fasta" ]     && aws s3 cp "$OUT/consensus/$F.sps.fasta"     "$S3_OUT/consensus/$F.sps.fasta"     --no-progress 2>/dev/null || true
  [ -s "$OUT/consensus/$F.muscle.fa" ]     && aws s3 cp "$OUT/consensus/$F.muscle.fa"     "$S3_OUT/consensus/$F.muscle.fa"     --no-progress 2>/dev/null || true
  aws s3 cp "$OUT/logs/$F.mcmc.log"          "$S3_OUT/logs/$F.mcmc.log"          --no-progress 2>/dev/null || true
}

run_one () {
  local F=$1 nseqs=$2 len=$3

  # [0] MUSCLE baseline (independent of init/mcmc; recorded for every family)
  $MUSCLE -align "$DATA/in/$F" -output "$OUT/consensus/$F.muscle.fa" > "$OUT/logs/$F.muscle.log" 2>&1 || \
    $MUSCLE -in "$DATA/in/$F" -out "$OUT/consensus/$F.muscle.fa" > "$OUT/logs/$F.muscle.log" 2>&1
  local mfs mft mcs mct
  if [ -s "$OUT/consensus/$F.muscle.fa" ]; then read mfs mft mcs mct <<< "$(score4 "$OUT/consensus/$F.muscle.fa" "$DATA/ref/$F")"; else mfs=- mft=- mcs=- mct=-; fi
  local MUS="${mfs:--}\t${mft:--}\t${mcs:--}\t${mct:--}"

  # [1] init warm-start (top-K de-diagonalizes deep families)
  local t0 init_s
  t0=$(date +%s); timeout "$INIT_CAP" $CLI init -i "$DATA/in/$F" -m "$MODEL" $TKFLAGS -o "$OUT/warm/$F.stk" -q > "$OUT/logs/$F.init.log" 2>&1
  init_s=$(($(date +%s)-t0))
  if [ ! -s "$OUT/warm/$F.stk" ]; then
    printf "%s\t%s\t%s\tINIT_FAIL\t%s\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t$MUS\n" "$F" "$nseqs" "$len" "$init_s" > "$OUT/results.d/$F.tsv"
    upload_family "$F"; return 0
  fi
  # [1b] floor branch lengths (init can emit :0 => -inf LL under TKF92)
  python3 scripts/aws/balibase/floor.py "$OUT/warm/$F.stk" 0.02 2>/dev/null

  # [2] hands-free mcmc (alignment-ESS target, size-scaled wall budget)
  local CAPF mcmc_s
  t0=$(date +%s); CAPF=$(mcap "$nseqs" "$len")
  $CLI mcmc -i "$OUT/warm/$F.stk" -m "$MODEL" --auto --target-ess "$TGT" --ess-metric alignment \
    -n 5000000 -t 20 -s 1 --max-seconds "$CAPF" --samples "$OUT/traces/$F.samples.stk" -o /dev/null > "$OUT/logs/$F.mcmc.log" 2>&1
  mcmc_s=$(($(date +%s)-t0))
  if [ ! -s "$OUT/traces/$F.samples.stk" ]; then
    printf "%s\t%s\t%s\tMCMC_FAIL\t%s\t%s\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t$MUS\n" "$F" "$nseqs" "$len" "$init_s" "$mcmc_s" > "$OUT/results.d/$F.tsv"
    gzip -f "$OUT/traces/$F.samples.stk" 2>/dev/null || true
    upload_family "$F"; return 0
  fi
  local nsamp stop aess
  nsamp=$(grep -c '^# STOCKHOLM' "$OUT/traces/$F.samples.stk")
  stop=$(grep -oE 'stop reason: [a-zA-Z]+' "$OUT/logs/$F.mcmc.log" | tail -1 | awk '{print $3}')
  aess=$(grep -oE 'ESS \(alignment\)[ ]+[0-9.]+' "$OUT/logs/$F.mcmc.log" | tail -1 | grep -oE '[0-9.]+$')

  # [3] MEA (both objectives) + [4] score
  $CLI consensus-alignment -i "$OUT/traces/$F.samples.stk" -m "$MODEL" -o "$OUT/consensus/$F.tcs" > /dev/null 2>&1
  $CLI consensus-alignment -i "$OUT/traces/$F.samples.stk" -m "$MODEL" --objective sps -o "$OUT/consensus/$F.sps" > /dev/null 2>&1
  local tfs tft tcs tct sfs sft scs sct
  read tfs tft tcs tct <<< "$(score4 "$OUT/consensus/$F.tcs.fasta" "$DATA/ref/$F")"
  read sfs sft scs sct <<< "$(score4 "$OUT/consensus/$F.sps.fasta" "$DATA/ref/$F")"
  printf "%s\t%s\t%s\tOK\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t$MUS\n" \
    "$F" "$nseqs" "$len" "$init_s" "$mcmc_s" "$nsamp" "${stop:-?}" "${aess:-?}" \
    "${tfs:--}" "${tft:--}" "${tcs:--}" "${tct:--}" "${sfs:--}" "${sft:--}" "${scs:--}" "${sct:--}" > "$OUT/results.d/$F.tsv"

  # retain the FULL posterior trace (gzipped) and push everything to S3
  gzip -f "$OUT/traces/$F.samples.stk"
  upload_family "$F"
}

# --- single-family mode (xargs worker) ------------------------------------
if [ "${1:-}" = "--one" ]; then run_one "$2" "$3" "$4"; exit 0; fi

# --- orchestrator ---------------------------------------------------------
export REPO DATA MODEL MUSCLE OUT S3_OUT TGT TKFLAGS INIT_CAP MCAP_MIN MCAP_MAX MCMC_MULT
HEADER="family\tnseqs\tlen\tstatus\tinit_s\tmcmc_s\tsamples\tstop\taln_ess\ttcs_fSPS\ttcs_fTCS\ttcs_cSPS\ttcs_cTCS\tsps_fSPS\tsps_fTCS\tsps_cSPS\tsps_cTCS\tmus_fSPS\tmus_fTCS\tmus_cSPS\tmus_cTCS"
NPROC=${NPROC:-$(nproc)}
echo "[$(date -u +%FT%TZ)] campaign start: $(wc -l < "$FAMILIES") families, ${NPROC} workers, caps ${MCAP_MIN}..${MCAP_MAX}s"

# Longest-first (descending n*L^2) so the biggest families start first and the
# small ones fill the gaps — minimises makespan vs the local smallest-first order.
awk -F'\t' 'NF>=3{printf "%s\t%s\t%s\t%d\n",$1,$2,$3,($2*$3*$3)}' "$FAMILIES" \
  | sort -t$'\t' -k4,4nr | cut -f1-3 \
  | xargs -P "$NPROC" -L1 bash -c './scripts/aws/balibase/run-campaign.sh --one "$@"' _

# Assemble the final table (header + per-family lines, restored to the
# families.tsv order) and a by-reference-set summary.
{ printf "$HEADER\n"; while IFS=$'\t' read -r F _ _; do cat "$OUT/results.d/$F.tsv" 2>/dev/null; done < "$FAMILIES"; } > "$OUT/results.tsv"
python3 scripts/aws/balibase/summarize.py "$OUT/results.tsv" > "$OUT/summary.txt" 2>/dev/null || echo "(summary failed)" > "$OUT/summary.txt"

echo "[$(date -u +%FT%TZ)] campaign done: $(grep -c $'\tOK\t' "$OUT/results.tsv") OK / $(($(wc -l < "$OUT/results.tsv")-1)) families"
if [ -n "$S3_OUT" ]; then
  aws s3 cp "$OUT/results.tsv" "$S3_OUT/results.tsv" --no-progress 2>/dev/null || true
  aws s3 cp "$OUT/summary.txt" "$S3_OUT/summary.txt" --no-progress 2>/dev/null || true
fi
