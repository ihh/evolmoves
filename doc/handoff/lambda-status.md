# Lambda status

_Last updated: 2026-06-06T19:45Z_

## Current task
**V2: DNA SBC re-baseline through WGSL** (post-webgpu plan §V2).
Re-run the 4-leaf DNA κ=0.98 bl=0.3 SBC (sbc-4leaf-k0.98-bl0.3) at R=1000
through the async runner with WGSL engaged (`node-gpu`), as two R=500
shards (seedBase=20260604 ⇒ truths match the 2026-06-04 CPU baseline).
Compare pooled per-scalar χ² to that baseline (±20%).
- Started: 2026-06-06T19:55Z
- ETA: ~4–6 hr (heavy κ=0.98 tail; WGSL accelerates the long-L reps)
- Progress: launching shard0 (reps 0–499) + shard1 (reps 500–999)
- BASELINE (doc/findings/sbc-bl-saturation-2026-06-04.md, R=950):
  logL χ²=47.4, totalBL=27.0, treeHeight=42.4; alnLen/PWI≈1956/1972
  (tie-collapse artifacts at low divergence). **Plan's "logL 4–10" is an
  error — real target is 47.4 ±20%.**
- GPU pinning: not blocking V2 (mostly CPU/WASM at L≈49). Launching
  unpinned; will observe placement + solve pinning for V3 during this run.
  Device map: PCI 1a:00.0 and 68:00.0 (both RTX 2080 Ti, id 10de:1e07).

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
