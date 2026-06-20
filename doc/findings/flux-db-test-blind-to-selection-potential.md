# The per-state flux DB test is blind to attachment-selection weighting

**Date:** 2026-06-19.  **Context:** building the `nn`/reach-d attachment policies for
the unified `reattachMTM` topology move.

## Claim

The project's main topology-move detailed-balance tool — the per-state flux test
`n(i→j) ≈ n(j→i)` (e.g. `_stat_db_reattach_mtm`, `_stat_db_mixed_moves`) — **cannot
detect a missing or wrong attachment-SELECTION factor** (the
`q(reverse)/q(forward)` Hastings term for which target branch a reattachment move
picks). It validates *reversibility*, not *which distribution* the chain is reversible
with respect to.

## Why

A Metropolis chain that drops a selection-count/weight factor `s(·)` does not stop
being reversible — it becomes reversible w.r.t. a *reweighted* law `μ ∝ π·s` instead
of `π`. The flux test checks `n(i→j) ≈ n(j→i)`, which holds at stationarity for the
chain's *own* law whatever that law is. So it passes for both the correct move and
the factor-omitting move; it sees no difference. The flux test **does** catch genuine
reversibility breaks (forward/reverse density mismatches, sign errors, NaNs that
break the `min(1,·)` structure) — but a missing *potential* multiplier is not such a
break.

## Evidence

`reattachMTM` with `attach:'nn'` (node-first NNI selection), 80–120k iters, on a
6-leaf fixture keyed by **unrooted topology only** (so genuine NNIs populate the flux
pairs; 105 states, 25 qualifying pairs):

| count-ratio term | maxDev |
|---|---|
| EXACT (`log|cands_fwd| − log|cands_rev|`) | 0.126 |
| OMITTED (legacy NNI `logHR = 0`)          | 0.155 |

Indistinguishable; both pass a `< 0.5` gate. The 4-leaf fixture was even more
degenerate (all `nn` moves are root-slides, `|S| ≡ 1`, so the omitting chain is
*exactly* reversible w.r.t. `π·|S| = π`) — `maxDev` 0.166 vs 0.162. Three fixtures,
no separation.

## Consequences

1. **Selection-term correctness must rest on the analytic M-H argument**, not the
   flux gate. The reach-d `Z`-ratio and gibbsSPR's importance weight are in the same
   boat: flux confirms they're *reversible*, not that they hit `π`.
2. **Target-level validation** (does the chain sample `π`?) requires an exact-posterior
   topology-marginal comparison or SBC-with-topology (task #75) — the flux gate is not
   a substitute.
3. This is *why* the historical NNI/NNIA node-first selection asymmetry went unnoticed:
   it is invisible to the tooling we point at topology moves.
4. **Design implication:** prefer move parameterizations with **no** selection factor.
   Symmetric NNI (edge-first / aunt-swap, enabled by Mode-1 degree-2 suppression) has
   `q(rev)/q(fwd) = 1` by construction, sidestepping a correctness question the flux
   test cannot answer. See `doc/proposals/mode1-degree2-suppression.md`.

## Not a refutation of the flux test

The flux test remains the right, cheap check for the reversibility class of bugs
(density mismatch, sign, NaN, envelope asymmetry). The lesson is narrow: **it does not
pin the target**, so it under-validates selection-weighted proposals. Pair it with a
target test for those.
