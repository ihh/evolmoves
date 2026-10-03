# Cross-family prior sum order — the engine's accept must use TS's full flat `sumPrior` (2026-10-02)

**Status:** FIXED, bit-identical (0.00e+0). Rust-port §P3 (native runner, inc2) / task #83.

## Symptom

A combined `--time-tree --sample-indel` chain (Mode-2 coalescent×UCLN clock + sampled indel
rates) run through `engine_move_chain` vs the real `runMCMC` showed a **~1e-14 residual in the
per-move accept `logHR`** (1.4e-14 DNA-4 / 2.8e-14 protein-6 / 8.5e-14 protein-8), even though:

- the indel slide ALONE (Mode-1, no mode2) is **0.00e+0** (P2 slice-4 gate), and
- every Mode-2 tree-prior/clock/dated-topology move ALONE is **0.00e+0** (§29 gates).

The residual appears ONLY when ≥2 prior families are simultaneously nonzero. It is a CANARY, not
float noise: a real accept-path divergence that, over a long chain, can flip an accept.

## Root cause

TS `runMCMC` scores EVERY move's accept as `newPrior − currentPrior` where both are the **full**
`sumPrior` (`ts/priors.ts:sumTermLogProbsTempered`, `ts/mcmc-runner.ts:4502`): a SINGLE flat
left-associative accumulation `s += term.logProb(state)` over `config.priorTerms` in CLI
registration order. `ts/run-analysis.ts` registers the substitution/indel param terms (gamma/pinv/
indel/gtr/gy94, ~l.595-630) BEFORE the Mode-2 tree prior (l.1326) and clock. So for a combined
chain TS computes:

```
sumPrior = ((( indelPrior + coalescent ) + clock ) + …)     // flat, param-family FIRST
```

A move in ONE family (e.g. a dated node-time slide) leaves the OTHER family's prior (indelPrior)
unchanged — but TS still carries it as the **accumulation seed**, and f64 addition is
**non-associative**, so the seed's rounding propagates into the running sum. The engine instead
computed each family's prior delta in ISOLATION (seeded from 0):

- dated/mode2 moves: `mode2_log_prior(m2)` = `(coal + clock + …)` from 0 — missing the indelPrior seed.
- param moves (indel slide): `engine_prior(params)` — missing the coalescent+clock tail.

`paramPrior + (coal + clock)` ≠ `((paramPrior + coal) + clock)` in the last ULP ⇒ the ~1e-14.
Analytically identical (the unchanged family cancels in the delta); numerically not.

This is the §74 "term-op Δprior must be the full sumPrior" class, extended across the
engine_prior ↔ mode2 boundary (the §74 fix had already made Mode-1 arms use `engine_prior + owner`).

## Fix

`rust/src/engine.rs`:

- `mode2_log_prior_onto(acc, m2, tree)` — the mode2 terms folded onto a running accumulator `acc`
  (was `mode2_log_prior`, which seeded from 0; the from-0 wrapper is retained for the accept-arm
  DELTA sites and §29 where `acc == 0` ⇒ bit-identical, `0.0 + x == x`).
- `full_prior_from_param(pp, mode2_opt, tree)` — folds mode2 onto a param subtotal `pp`; returns
  `pp` unchanged when `mode2 == None` ⇒ **every Mode-1 / §A0 arm is byte-identical** (inert).
- `run_move` computes `param_prior_resident = engine_prior + owner + mixdom` ONCE (the param
  subtotal, CONSTANT across a dated move) and:
  - every mode2 accept arm seeds its cur/new prior with it (`mode2_log_prior_onto(param_prior_resident, …)`);
  - every param accept arm (indel/+I/+Γ/GTR/gy94/raser/mutsel/cat/partition/cmixture/mixdom) wraps
    its cur/new prior in `full_prior_from_param(…, mode2.as_ref(), …)` so the (constant) mode2 is
    folded onto the CHANGING param subtotal.
- The dated helpers `time_valid_slide_move` (code 54/55) and `fbd_sa_toggle_move` (code 56) take a
  `param_prior` argument (passed `param_prior_resident`) and fold it into their `reattach_weight`
  candidate priors + home prior, so the MTM logSumExp carries the seed exactly as TS does.
- `log_prior_full` (the inc2 per-iteration recorded prior) folds mode2 onto the running param sum
  the same way (NOT a fresh subtotal), matching TS's recorded `currentPrior`.

The structural Mode-1 moves (`apply_score_accept`: treeScale/branchSlide/align/topology) are OFF in
Mode-2 ⇒ unreachable with mode2 present ⇒ no fold needed there.

## Gate

`engine-logsub-parity.test.ts` "combined Mode-2 coalescent×UCLN + sample-indel" (3 fixtures,
DNA-4/protein-6/protein-8): a genuinely combined `--time-tree --sample-indel` chain
(indelRatesPrior registered FIRST per CLI order, then coalescent+clock) vs runMCMC, N=120 —
**0 selection/accept mismatches, maxHRΔ = 0.00e+0, final ages/rates/Ne/branch-lengths/indel-rates
bit-identical, AND the inc2 logLikelihoods/logPriors series bit-identical**. Non-vacuous: the indel
rates move off the start, both prior families are nonzero, both move families fire (indel codes
2/3/4 + mode2 term-ops 18-24 + dated topology 54) in bit-identical selectMove interleaving.

The full engine-logsub-parity suite (all §29 Mode-2 increments + §A0 + Mode-1) stays green at
0.00e+0 — the fold is inert (`acc == 0`) in every single-family regime.

## Companion fix (same commit): `engine_prior` CLI-registration order (GTR+I+G)

The *within-`engine_prior`* substitution-prior fold had the SAME class of bug at a finer grain.
`engine_prior` folded `(β[invariable] + α[gamma]) + gtr`, but `ts/run-analysis.ts` registers the
substitution priors gtr(589) → gamma/α(595) → invariable/β(600) → indel(624) → gy94(723) →
bl(1159).  For a 3-substitution-family model — **GTR+I+G, the commonest empirical nucleotide model**
— `(β+α)+gtr` diverges ~1e-15 from the CLI's `(gtr+α)+β`.  The existing GTR×mixture gate MASKED it by
ordering its `priorTerms` in engine-order, so it validated engine-against-engine, not against a real
CLI run.  Fix: reorder `engine_prior`'s fold to the CLI order `gtr + α + β + indel + gy94 + bl` + reorder
the gate's `priorTerms` to `[gtr, gamma, invariable]` + add `assertSeriesParity` there (now 6/6 cases —
DNA/protein × +Γ/+I+Γ — maxHRΔ = maxLPΔ = 0.00e+0).  Bit-neutral for every ≤2-substitution-family config
(IEEE addition commutativity).

## FIXED (2026-10-03): owner ⊗ indel + owner + bl registration order

The initial fix (above) covered engine_prior ↔ mode2 but left TWO owner-family residuals, caught by a new
TDD gate (RASER owner + `--sample-indel` + `--bl-prior-rate`, 3 fixtures — the first owner×bl gate; the 5
pre-existing owner+bl gates were all 2-family ⇒ commutative ⇒ masked it): **owner ⊗ indel** — the indel
slide's accept omitted the (constant) substitution-owner prior (so `--sample-raser --sample-indel`, just
TWO features, diverged); and **owner + bl** — the CLI registers `bl` (exponentialBranchLength) AFTER the
substitution owner, but the arms folded `bl` INSIDE `engine_prior`, before the owner. The TDD gate
reproduced 1.78e-15 (DNA-4) / 7.11e-15 (protein-6) / 3.55e-15 (protein-8).

Fix (bit-neutral for every config lacking an active owner, by IEEE-add commutativity + `log_bl_prior(None)=0`):
`full_prior_from_param(pp_no_bl, bl_rate, h, mode2)` now appends `bl` to `pp_no_bl` (AFTER the owner that is
already in `pp_no_bl`) before folding mode2; the 21 owner-arm `e_prior` defs are bl-free (`engine_prior(bl=None)`);
the indel arm adds `+ owner_prior` to its `pp_no_bl`; and `param_prior_resident` / `apply_score_accept` /
`log_prior_full` assemble `engine_prior(bl=None) + owner + mixdom + log_bl_prior + [mode2]`.  Grep-verified:
`bl` now appears exactly once, after the owner, in every prior-assembly site; no double-count.  Gate (Mode-1)
now maxHRΔ = 0.00e+0 on all 3 fixtures; full engine-logsub-parity suite 467/467 (the ~30-site refactor is
bit-neutral everywhere else); 129 cargo tests green.

A read-only adversarial review (2026-10-03) then caught one more: the DIRECT-DELTA owner arms (site_omega
65/66, branch_site_omega, mutsel_sites — which compute `cur/new = e_prior + X_log_prior` and take the delta
manually) hand-rolled `+ log_bl_prior` but did NOT fold the Mode-2 dated terms, unlike their sibling owner
arms (cat/partition/cmixture/raser/mutsel-scalar/branch_omega) which route through `full_prior_from_param`
(which folds bl THEN mode2).  In a Mode-2 chain with one of those three owners (reachable — the CLI does not
refuse an owner + `--time-tree`), their delta would omit the constant dated block ⇒ the ~1e-13…1e-15 the fix
set out to kill.  FIXED by routing all three through `full_prior_from_param(e_prior + X_log_prior,
*bl_prior_rate, history, mode2.as_ref())` — identical to the sibling owner arms, bit-identical in Mode-1 (the
fold is inert when `mode2 == None`), and correct-by-construction in Mode-2 (`full_prior_from_param`'s
bl+mode2 fold is validated owner-agnostically by the Mode-2×indel gate — the owner is just part of the
`pp_no_bl` accumulator it folds onto).  So EVERY cross-family prior-order residual the engine can exhibit is
driven to exactly 0 — nothing deferred.

COVERAGE NOTE (not a residual): no gate yet runs a substitution OWNER in a Mode-2 chain end-to-end (the owner
family is Mode-1 in every existing gate), so the owner+mode2 fold is validated by construction, not by a
dedicated owner×Mode-2 chain gate.  Such a gate would ALSO be the first to exercise the owner-op vs
Mode-2-dated-op `selectMove` interleaving (a separate, pre-existing untested dimension).  Tracked as a
coverage increment (lesson: a cross-family gate must co-activate the owner with a 2nd sampled family).
