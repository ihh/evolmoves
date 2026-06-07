# V2 — DNA SBC re-baseline (R=1000) — **PASS**

_Recorded 2026-06-06 (Lambda)._

## Verdict

**PASS.** The R=1000 DNA SBC re-baseline (4-leaf, k=0.98 / λ=0.49 μ=0.5 r=0.5,
bl=0.3, all 5 moves) reproduces the 2026-06-04 CPU baseline: pooled per-scalar
χ²(df=9) is within ±20% of the baseline on all three diagnostic scalars, with
**0 chain errors** across both shards.

## Pooled χ² (two R=500 shards → R=1000, 10 bins, expected 100/bin)

| scalar | shard0 χ² | shard1 χ² | **pooled χ²** | baseline | ±20% band | verdict |
|---|---|---|---|---|---|---|
| logLikelihood    | 64.36 | 8.76  | **52.5** | 47.4 | [37.9, 56.9] | ✅ |
| treeHeight       | 25.88 | 19.84 | **41.2** | 42.4 | [33.9, 50.9] | ✅ |
| totalBranchLength| 20.08 | 16.68 | **27.7** | 27.0 | [21.6, 32.4] | ✅ |
| meanPairwiseIdentity | 1068.6 | — | (tie-artifact) | — | — | n/a |
| alignmentLength  | 1092.6 | 967.4 | (tie-artifact) | — | — | n/a |

Pooled rank histograms (shard0 + shard1, sum = 1000):
- logLikelihood:     `[131,98,84,89,94,93,82,86,87,156]` → χ²=52.5
- treeHeight:        `[143,121,107,90,71,99,92,77,89,111]` → χ²=41.2
- totalBranchLength: `[140,104,114,90,99,77,83,94,99,100]` → χ²=27.7

`meanPairwiseIdentity` / `alignmentLength` show the known integer-tie artifact
for DNA (a single dominant bin), called out in the V2 config; they are not part
of the pass criterion.

## Run metadata

- shards: `/tmp/evolmoves-v2b/shard{0,1}/` (records.jsonl + run-wasm.log).
- shard0: rangeStart=0 rangeEnd=500, nRecords=2768, nResumed=228, **nChainErrors=0**, elapsedS≈26115.
- shard1: rangeStart=500 rangeEnd=1000, nRecords=2836, nResumed=161, **nChainErrors=0**, elapsedS≈25555.
- seedBase=20260604 (same truths as the 2026-06-04 CPU baseline).
- **Backend: WASM** (`SmideForwardMatrix`, the pre-band-compact path). The
  config is named `-wgsl` and intended for node-gpu, but per the user's decision
  WGSL is ~30% slower than WASM for small DNA with no correctness gain (banded/
  local WGSL parity proven separately), so V2 ran on plain node → WASM. This
  validates the WASM SMIDE Forward == the CPU baseline (chain target preserved).
- Resumed from the v2b checkpoint (run-sbc.ts skips completed reps).

## Interpretation

The chain samples calibrated draws at bl=0.3 (unsaturated regime); the pooled
χ² matches the CPU baseline within noise (±20%). This re-confirms the kernel-
correctness conclusion (also established by per-state DB and the SBC-saturation
finding) on a fresh R=1000 run. Unblocks V3 (protein SBC at scale).
