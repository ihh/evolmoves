# Lambda status

_Last updated: 2026-06-06T18:29Z_

## Current task
**V1: Linear-space MCMC integration check** (post-webgpu plan §V1)
Confirm `forwardMemoryBudget=1024` (linear-space Hirschberg recursion) gives
the same chain target as `Infinity` (full matrix) on the 4-leaf DNA κ=0.98
bl=0.3 fixture. Two arms, R=30 each, identical seedBase=20260606 ⇒ identical
truths; only the budget differs. Run in **pure TS** (`EVOLMOVES_DISABLE_WASM=1`,
no WGSL) so the only variable is matrix-vs-recursion — V5 covers backend parity.
- Started: 2026-06-06T18:29Z
- ETA: ~2026-06-06T19:15Z (R=30 pure-TS, two arms in parallel; ~34 s/rep mixed-backend in smoke, pure-TS slower)
- Progress: launching two background arms (budgetInf, budget1024)
- GPU 0: 0 %, 12 MiB / 11 GB (idle — V1 is CPU-only by design)
- GPU 1: 0 %, 260 MiB / 11 GB (idle)

## Queued
- V2: DNA SBC re-baseline through WGSL (R=1000, 2 GPUs) — turns WGSL on
- V3: Protein SBC at scale (Lambda R=500 shard) — first Ada activation
- V4: Per-state DB diagnostic suite (budget ∞ and 1024)
- V5: Three-tier numerical parity (`npm run test:gpu`)
- Phase M (M1–M4), Phase B0/B1/B2/B3-baselines (later)

## Done this session
- Plumbed `forwardMemoryBudget` through `SBCConfig` + `SBCRunConfig` →
  `runMCMCAsync` / `runReplicaMCMCAsync` (was implemented in the runners
  but not exposed to SBC). Type-clean (no new tsc errors). at 2026-06-06T18:29Z

## Blockers / notes
None. Smoke test (2 reps, budget=1024) ran the linear-space recursion clean
(no interior-cell-read faults). One smoke replicate drew a saturated history
(signalGap=−86) — irrelevant to V1 since it's a differential test (both arms
share truths).
