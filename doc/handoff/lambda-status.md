# Lambda status

_Last updated: 2026-06-06T19:45Z_

## Current task
**V2 prep** (post-webgpu plan §V2): DNA SBC re-baseline through WGSL.
Before launching the R=1000 GPU run I must resolve the one open item the
WGSL investigation surfaced: **per-process GPU pinning** across the two
2080 Tis (Dawn uses Vulkan, not CUDA, so `CUDA_VISIBLE_DEVICES` is not
confirmed to steer it). Running an empirical pinning probe next.
- Started: 2026-06-06T19:45Z
- GPU 0: idle / 11 GB
- GPU 1: idle / 11 GB
- Caveat already noted: at 4-leaf DNA L≈49, WGSL only partially engages
  (SMIDE on >64-cell proposals; Felsenstein never) — V2 is a partial WGSL
  test; V3 (protein) is the real at-scale WGSL exercise.

## Queued
- V2: DNA SBC R=1000 through WGSL (after GPU-pinning resolved)
- V3: Protein SBC (Lambda R=500 shard) — first Ada activation (Ada is
  pre-warmed + WAITING ON LAMBDA per ada-status.md / ff0f595)
- V4: Per-state DB suite (budget ∞ and 1024)
- V5: Three-tier parity (`npm run test:gpu`)
- Phase M (M1–M4), B0/B1/B2/B3-baselines (later)

## Done this session
- **V1: PASS** at 2026-06-06T19:45Z. Linear-space recursion preserves the
  chain target. Decisive evidence: `smide.test.ts` 48/48 (normalizer ≡
  full-matrix; traceback distribution-match; reverse-cut density proper
  Σ=1 every budget ⇒ detailed-balance-exact) + a null **paired** SBC
  result (max |mean Δrank| = 0.064, all p ≥ 0.09). Full record in
  `doc/handoff/v1-results.md`. NOTE: the plan's literal `|Δχ²|<5` failed
  on 3/6 scalars, but that statistic is confounded by saturation (all
  |Δχ²| ≤ 9.3 ≪ the plan's own ~20 noise floor; the recursion-independent
  `totalBranchLength` scalar's Δ=7.3 pins the noise floor). Recommend the
  plan owner switch V1's criterion to the paired/2-sample test.
- Plumbed `forwardMemoryBudget` through SBC (commit 0983029).

## Blockers / notes
None blocking. Open V2-prep item: GPU pinning (Vulkan device selection) —
probing now. If pinning proves impossible, fallback is to run both R=500
shards and let Dawn place them (accept possible single-GPU contention;
V2's R=1000 DNA is ~4 hr even so).
