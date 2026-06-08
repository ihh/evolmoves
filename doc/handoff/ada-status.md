# Ada status

_Last updated: 2026-06-08T11:58Z_

## Current state
IDLE — V3 complete; B2 (~5 days out) is next compute task.

## Last completed: V3 (Ada half, R=500)

### Headline
- **20 / 20 shards complete, 500 / 500 truths, 0 chain errors.**
- **logLikelihood χ²(df=9) = 12.36** on R=500 — slightly over the
  runbook pass-mark of 10, but not statistically significant
  (critical value at p=0.05 is 16.92). Final call comes from the
  pooled R=1000 once Lambda's half is folded in.
- Started: 2026-06-07T21:04Z
- Finished compute: ~2026-06-08T06:59Z (slowest shard
  35 696 s elapsed)
- Cleanup + status push: 2026-06-08T11:58Z

### Pooled rank histograms (Ada R=500, K=10 bins, expected=50/bin)
| Scalar | χ²(df=9) | Pass ≤10 |
|---|---|---|
| logLikelihood | 12.36 | marginal |
| truthVsNullLogOdds | 12.36 | marginal (collinear with logL) |
| treeHeight | 6.96 | ✓ |
| totalBranchLength | 16.04 | mild fail |
| meanPairwiseIdentity | 1988.73 (n=486) | known near-deterministic scalar |
| alignmentLength | 2550.84 | known near-deterministic scalar |

Saturation: 1 / 500 reps with `signalGap < 0` (0.2 %) — matches the
R=30 probe ("0 % saturated") within noise.

### Elapsed per shard
min 26 347 s (shard-036, 7 h 19 m), max 35 696 s (shard-038, 9 h 55 m),
median 32 887 s (9 h 8 m). All in parallel ⇒ wall-clock ≈ slowest =
9 h 55 m, well under the runbook 15–20 h ETA.

### S3 mirror
`s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/v3-protein-r1000/ada/`
— byte-perfect verified per-shard (records.jsonl, truths.jsonl,
run.log all match local; 20 shards × 3 files = 60 files all sized
identically local-vs-S3). Lambda's aggregator can pull from here.

### Cleanup performed
- 80 hung tsx workers (stuck in Dawn-teardown after summary emit —
  same family as the SIGSEGV-post-success caveat in
  `scripts/test-gpu.sh`) were SIGTERM'd then SIGKILL'd. Data on disk
  unaffected (summary line is final disk write before teardown).
- S3 sync loop (PID 3449388) stopped cleanly.
- Launcher (PID 3448139) reaped.
- GPU 0: 149 MiB / 48 GB (baseline); GPU 1: 10 MiB / 48 GB.
- RAM: 7.6 GiB / 125 GiB used.

### Note for the V3 write-up
`forceCpuForward: true` only flips the SMIDE Forward kernel to CPU
(`mcmc-runner-async.ts:573` sets `gpuMinGeoMean = Infinity`); it does
NOT disable other GPU paths (Felsenstein, gap-block, triad
transfer-build). Each tsx worker held 75–291 MiB on GPU 0 (~3 GiB
aggregate) with occasional 4–13 % SM utilisation, contributing some
throughput. For a strictly-CPU run, set `EVOLMOVES_DISABLE_WGSL=1`
in the swarm env. V3 numerical results are unaffected — all WGSL
kernels are parity-validated (`test:gpu` 12/12 PASS on this box).

## Queued (no action until trigger)
- B2 RV11 indices 10–19 (Ada call-in #2, trigger: Lambda starts B2
  shard 0–9 and posts the cue line ~Day 7 of the campaign).
- B3 RV12 full multi-leaf (Ada sole owner, trigger: B2 complete).

## Done this session
- Pre-warm + V3 launch (2026-06-06 → 2026-06-07)
- V3 Ada half complete, S3 mirror verified, processes cleaned up
  (2026-06-08T11:58Z)

## Blockers / notes
- Dawn teardown hang on shard exit is reproducible. Not a blocker
  for V3 (data flushed before hang) but if B3 has the same
  failure mode at the end of each chain, longer chains will tie up
  cores doing nothing post-completion. Worth tracking; could be
  worked around by `process.exit(0)` after the `# summary` line.
