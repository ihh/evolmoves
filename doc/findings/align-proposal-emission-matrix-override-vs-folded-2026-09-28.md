# Alignment-proposal emission matrix: factor-override (base) vs folded (current) — Phase-2 unification note

**Date:** 2026-09-28
**Status:** Phase-1 = PARITY shipped (engine matches TS bit-for-bit). Phase-2 = OPEN (unify on sampled-params proposals).
**Context:** surfaced during the GY94 (Goldman-Yang codon) Rust-engine port (rust-port §18.1), from the codon
fast-path alignBranch parity residual.

## The observation

For a chain that **samples a substitution parameter**, the alignment PROPOSAL (AlignNodes / SplitAndAlign
emission profile, and the carried-CLV attach scorer) scores its emission using a substitution matrix. TS uses
two DIFFERENT conventions depending on HOW the substitution model is wired:

- **Folded models** (`gtr.*` GTR, `mix.*` C-mixture, `rates.*` +Γ/+I): the sampled params live in state
  SLOTS, and `tkf92ParamsFromState(currentExtra, config.params)` REBUILDS `params.sub` from them each
  iteration (`ts/tkf.ts`, `buildGtrRateMatrix` / `mixtureRateMatrixFromSlots`). The align move receives the
  folded `iterParams` (`ts/mcmc-runner.ts:4444`), so its proposal emission uses the **CURRENT** (sampled)
  generator.
- **Factor-override models** (GY94 `codon.omega`; also MutSel, RASER, branch-ω, branch-site, CAT, dynfield,
  MixFrag): the plugin replaces the TARGET likelihood FACTOR via `config.factorOverrides`
  (`'substitution-felsenstein'`), but does NOT touch `params.sub`. The align proposal reads `params.sub`, so
  it scores its emission at the **BASE** (initial, `config.params.sub`) generator — the sampled parameter
  (e.g. the current ω) never reaches the proposal.

## Why it is DB-correct either way

The proposal distribution is a FREE choice: the Metropolis-Hastings ratio and the target BOTH use the current
model, so detailed balance holds regardless of which matrix the *proposal* uses. So the override→base behavior
is a mild INEFFICIENCY (the proposal doesn't track the drifting parameter), not a correctness bug. For a Gibbs
alignBranch at full envelope the acceptance stays ~100% even with a stale proposal ω, so the practical cost is
small — but it is still an inconsistency (folded models get current-param proposals for free; override models
do not).

## The real separation-of-concerns (why the override→base path EXISTS)

Some overrides genuinely CANNOT be reduced to a single `params.sub` matrix for the proposal:
- **CAT** — a different Q per column (per-column class);
- **dynfield / branch-site** — per-column / per-branch latent structure;
- **MixFrag** — overrides the INDEL factor, not substitution.

For those, the align-proposal emission has no single matrix to use, so falling back to base `params.sub` is
NECESSARY. **That** is the principled reason the override seam leaves the proposal on base.

But GY94 (and MutSel, RASER) each expose a perfectly good SINGLE current Q — they use base for the proposal
only because they rode the general target-only override seam, not because they must.

## Phase-1 decision (SHIPPED): PARITY

The Rust engine matches TS exactly (`doc/plans/rust-port.md` Phase-1 mandate — bit-identity, no later-phase
work while Phase 1 is open):
- `engine.rs step()`: `prop_q = if gy94.is_some() { scorer_q (base) } else { q (current resident) }`, passed
  as the proposal/realign/attach scorer to `align_branch_move` / `align_node_move` / `align_subtree_move` /
  `prune_graft_move` / `reattach_mtm_move`. The TARGET (`new_ll = engine_likelihood`) always uses the current
  `q`. `scorer_q` = the fixed INPUT `params.sub` (base); the resident `q` tracks the current folded generator
  (rebuilt on GTR/ω accept).
- Result: GY94 align proposal ← base (matches the override); GTR/+Γ ← current (matches the fold). GY94
  fast-path parity = `0.00e+0` (was 5.7e-15–1.2e-14 before, driven by the base-vs-current ω gap that cancels
  in `log_h2 − log_h1` down to the last-ULP).

**Test-coverage caveat:** the `engine-gtr-align` gate is DEGENERATE for the base-vs-current distinction — a
Gibbs alignBranch has logHR ≈ 0 and rng-dominated sampled paths, so a small freq-driven emission change does
not move the bits; the gate passes with EITHER base or current. So GTR→current rests on the SPEC (the fold in
`tkf92ParamsFromState`) + the resident-`q` target gates, not on a discriminating align gate. The GY94
fast-path gate validates the override→base half non-degenerately (large ω drift 0.4→0.06). A stronger GTR
gate that exercises base≠current in the align emission would be a Phase-1 hardening nicety.

## Phase-2 proposal (OPEN): unify on sampled-params proposals

Make single-matrix override models (GY94, MutSel, RASER) ALSO score the align proposal at their CURRENT Q —
consistent with GTR/+Γ and slightly more efficient. Clean mechanism: let a `factorOverride` OPTIONALLY expose
its current single-matrix Q for proposals (e.g. `LikelihoodFactorOverride.proposalSub?: () => RateMatrix`);
the proposal machinery (AlignNodes / SplitAndAlign / makeCarriedCLVScorer / reattach realign) uses
`override.proposalSub?.() ?? params.sub`. Per-column overrides (CAT/dynfield/branch-site) simply don't provide
it and keep the base fallback (the separation-of-concerns above is preserved).

This is a TS-reference / spec-adjacent change:
1. Check `doc/tex/main.tex` (+ `substitution.tex`) whether the align-proposal emission matrix is specified;
   if so, propose a LaTeX amendment (proposal emission = the current effective single-matrix model).
2. Re-baselines the GY94 goldens (+ MutSel/RASER once they adopt the hook).
3. Then the Rust engine SIMPLIFIES: drop the `gy94 ? scorer_q : q` conditional and use `q` (current)
   uniformly for the proposal — because TS would then use current everywhere too.

Decision (Ian, 2026-09-28): do Phase-1 parity now, defer the unification to Phase 2.
