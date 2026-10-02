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

## DEFERRED-BY-NAME: owner + branch-length-prior registration order (obscure, untested)

The CLI registers `bl` (exponentialBranchLength, 1159) AFTER the substitution owners (cmixture/gy94/
site-ω/mutsel/mutsel-sites/partition/raser/branch-ω, 685-1134), but the accept arms' `param_prior_resident`
and the owner-arm `full_prior_from_param` sites fold `bl` INSIDE `engine_prior` (before the owner).  So a
chain with BOTH an owner plugin AND `--bl-prior-rate` active (e.g. `--sample-cat --sample-indel
--bl-prior-rate`) would diverge ~1e-15 (`((indel+bl)+owner)` vs the CLI's `((indel+owner)+bl)`).  This is
a REAL, reachable residual — NOT hypothetical — but it needs THREE opt-in features at once and is not in
the standard 4/6/8-taxon × DNA/protein matrix; adversarial review (2026-10-02) confirmed the 5 existing
owner+bl gates are all 2-family (owner + exponentialBranchLengthPrior, no 3rd term ⇒ commutative ⇒ exact),
so no gate exhibits it.  `bl`-before-owner is CONSISTENT across `log_prior_full` + every accept arm (no
internal divergence).  Fix when prioritized = move `bl` after the owner slot: `param_prior_resident` →
`engine_prior(bl=None) + owner + mixdom + log_bl_prior(h, rate)`, and the owner-arm `full_prior_from_param`
pp → `engine_prior(bl=None) + owner` with `bl` folded in the helper after the owner (bit-neutral for every
config lacking BOTH an owner AND `--bl-prior-rate`).  Tracked in task #83.
