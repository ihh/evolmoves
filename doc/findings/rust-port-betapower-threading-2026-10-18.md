# betaPower (F4.4 linear tempering) threading spec — for the Rust-engine port

**Date:** 2026-10-18. **Context:** porting `MCMCConfig.betaPower` (the F4.4 stepping-stone
power-posterior knob) to the native Rust engine, so the `marginal-likelihood` subcommand can run.

## What betaPower is

The chain targets `π_β(θ) ∝ p(D|θ)^β · p(θ)` — the LIKELIHOOD raised to power `β∈[0,1]`, the PRIOR
un-tempered. In TS `ts/mcmc-runner.ts` (~line 3818):

```
const evalLL = betaPower === 1 ? evalLLCore
             : betaPower === 0 ? (_h => 0)
             : (h => betaPower * await evalLLCore(h));
```

`evalLLCore` = `makeTargetLogLikelihood` = `logSub + logIndel + logTrait` (the TOTAL likelihood, NO
prior). Validation: `β∈[0,1]`; `β≠1` forbids non-trivial `temperatureSub`/`temperatureIndel`
(~line 3792 — one tempering mechanism at a time).

## The DECISIVE finding: betaPower touches ONLY three accept sites + the logL trace

`betaPower` does NOT appear anywhere in `ts/mcmc.ts`, `ts/moves/core-moves.ts`, or
`ts/reattach-marginal.ts` (grep is empty). It lives ONLY in `mcmc-runner.ts` via `evalLL`, and
`evalLL` is consumed at EXACTLY these sites:

1. **chain `currentLL`** (`mcmc-runner.ts:3967` init, `:4663` post-move refresh): `currentLL =
   await evalLL(current) = β·LL(current)`. This is what the per-iter logL trace records
   (`result.logLikelihoodThinned` = β·LL).
2. **treeScale** (`core-moves.ts:362-364`): `newLL = ctx.evalLL(h') = β·LL(h')`;
   `logAccept = hr + (newLL − currentLL) + (newPrior − currentPrior)` = `hr + (β·LL(h') − β·LL(h)) + Δprior`.
3. **branchSlide** (`core-moves.ts:382-384`): identical shape to treeScale.
4. **term-ops** (the param moves: GTR/+Γ/+I/indel/GY94/…, `mcmc-runner.ts:4497-4503`): `newLL`
   is β-scaled THE SAME WAY (`betaPower===1?LL : ===0?0 : β·LL`), then `logAccept = opLogHR +
   (newLL − currentLL) + (newPrior − currentPrior)` = `opLogHR + (β·LL(h') − β·LL(h)) + Δprior`.

**Every OTHER move — alignBranch / alignNode / alignSubtree / reattachMtm / pruneGraft /
pruneGraftAlign / nni / nniAlign / batchReattach / sliceBranch / slideNode / the CAT/MixDom/
branch-site repair arms — computes its OWN logHR with FRESH, UN-tempered new+old likelihood
(`buildAlignProposal` receives the move's already-assembled `logHR`; the move never reads
`currentLL`/`evalLL`).** So β does NOT scale any of them. (This makes betaPower+topology/align a
TS-"incoherent-but-documented" combination at β<1 — reproduce it, don't fix it. The stepping-stone
is normally run with only branch-length + param moves on a fixed tree/alignment, but the ML
subcommand's DEFAULT weights DO enable alignSubtree=5/SPRA=1/SPR=1; reattachMtm defaults to 0.)

Float note: TS computes `(β·newLL) − (β·curLL)` — each β-multiplied FIRST, then subtracted — NOT
`β·(newLL − curLL)`. These differ in IEEE754. The port MUST do `temper(β,new) − temper(β,cur)`.

The stepping-stone estimator (`ts/posterior/stepping-stone.ts:295-303`) reads the TEMPERED trace
`res.logLikelihoodThinned` (= β·LL) and divides β back out to recover the untempered LL; at β=0 it
re-evaluates the untempered LL on the sampled histories (can't divide by 0).

## The port plan (approach A — minimal, β=1 byte-identical by construction)

The engine keeps ONE resident `cur_ll` = `engine_likelihood(current)` **UN-tempered** (so the
align/reattach/repair arms' telescoped `new_ll − *cur_ll` stay correct AND unchanged — the whole
already-validated β=1 path is untouched). Add `beta_power: f64` (default 1.0) and a helper:

```rust
fn temper(beta: f64, ll: f64) -> f64 {
    if beta == 1.0 { ll } else if beta == 0.0 { 0.0 } else { beta * ll }
}
```

(The `β==0 ⇒ 0.0` literal is load-bearing: `0.0 * (−inf) = NaN`, but TS returns a literal 0.)

Scale by β at EXACTLY these native-runner sites, nowhere else:

- **treeScale accept**: `log_accept = hr + (temper(β,new_ll) − temper(β,cur_ll)) + (new_prior − cur_prior)`.
- **branchSlide accept**: same shape.
- **term-op accept** (`engine.rs:5591` `apply_score_accept`-style arm): `log_accept = op_log_hr +
  (temper(β,new_ll) − temper(β,*cur_ll)) + (new_prior − cur_prior)`.
- **the per-iter logL trace record** (`run_mcmc_native` `log_likelihoods.push(cur_ll)`): push
  `temper(β, cur_ll)` (so `log_likelihood_thinned` == TS `logLikelihoodThinned` = β·LL).

Everything else (align/reattach/repair/Mode-2 dated movers/the prior) is UNTOUCHED. `β=1 ⇒
temper(1,x)=x` exactly ⇒ byte-identical (why the ~65-min engine-logsub-parity backstop is the gate).

Threading: `beta_power` onto `NativeRunConfig` (default 1.0) + the resident runner state → the
three arms + the trace push. Add the `β≠1 × temperature*` validation at the consumer.

## Gates

- β=1 byte-identical: the full `engine-logsub-parity` backstop (~65 min) stays all-0.00e+0 +
  `native-cli-parity` 63/63 (temper(1,x)=x is a provable no-op, so this is confirmation not discovery).
- β<1 value gate: a native engine chain (treeScale+branchSlide+param moves, β=0.3/0.5/0.7) vs TS
  `runMCMC({betaPower})` — final state + per-iter logL trace (β·LL) bit-identical; a β=0 case
  (prior-only chain-target; align/reattach still un-tempered) + the `β≠1 × temperature` reject.

## Remaining item-2 pieces (after the knob)

- The stepping-stone ESTIMATOR (`runSteppingStone` + `ts/posterior/stepping-stone.ts` Xie-2011
  product + bootstrap SE) + the `marginal-likelihood` SUBCOMMAND (K-rung Beta(α,1) ladder, per-rung
  seed override, divide-β-back / β=0 re-eval).
- Replica MC³ (I2) — a DIFFERENT mechanism (`temperatureSub`/`temperatureIndel` per-component, NOT
  betaPower); its own cluster.

## IMPLEMENTED — item 2a (the knob), 2026-10-18

The betaPower KNOB is SHIPPED in the engine, bit-identical to `runMCMC({betaPower})`. Deltas vs the
spec above, found during implementation (the spec was reverse-engineered from a stale tree):

- **The term-op `(new_ll - *cur_ll)` site count is 42, not 31** — the engine grew ~11 term-op arms
  since the spec (BMTR, trait, RASER-per-site, MixFrag-sampling, MixDom ordering/freq/exch Gibbs, …).
  A blind `replace_all` of `(new_ll - *cur_ll)` still hits EXACTLY the right sites (41 in `run_move`
  + 1 in `fbd_sa_toggle_move`): the 3 align arms use the distinct telescoped `… + new_ll) - *cur_ll`
  shape and the topology movers `return` out as separate fns, so none collide. All 42 are TS TERM
  OPERATORS (verified: `evalLL` is consumed at EXACTLY `currentLL` + treeScale/branchSlide + the
  `terms.flatMap(t=>t.operators)` loop; `ctx.evalLL`/`ctx.currentLL` are read ONLY at core-moves.ts
  362/382 = treeScale/branchSlide; every other move builds a fresh UN-tempered logHR). The FBD-SA
  toggle and MixDom resampleOrdering ARE term operators ⇒ β-scaled.
- **Two ESJD sites beyond the spec's 33** (`engine.rs` `adapt_t_before` capture + the `dt` compute):
  TS's ESJD jump uses `_targetBefore = currentLL(β·LL) + currentPrior`, and β≠1 does NOT forbid
  `adaptMoveWeights`, so the Rust ESJD `dt` must use `temper(β, cur_ll) + prior` too. β=1 ⇒ no-op.
- **Approach A keeps the resident `cur_ll` UN-tempered** ⇒ the align/reattach/repair arms (telescoped
  `new_ll - *cur_ll`, CAT/MixDom base terms) stay un-tempered FOR FREE — exactly matching TS (those
  moves never read the β-scaled `currentLL`). The trace push records `temper(β, cur_ll)` (= β·LL, what
  the stepping-stone divides back out).
- **Wiring:** `temper(β,x)` helper; `beta_power` on `X5Cfg` (`#[serde(default)]` 1.0 — the wasm
  `engine_move_chain` path, folded into `x5_json` to avoid a new positional arg) + `NativeRunConfig`
  (native) + `EngineState`.

**Gate (`engine-logsub-parity` "P2 F4.4 — betaPower"):** treeScale+branchSlide+3 indel slides (hits
BOTH `apply_score_accept` AND the run_move term-op deltas), N=130 (σ adaptation fires), β∈{0.3,0.7,0}
× DNA-4/protein-6/protein-8 vs `runMCMC({betaPower})` — **mtMismatch=0, accMismatch=0, maxHRΔ=0.00e+0,
final [λ,μ,r] bit-identical (maxRateΔ=0.00e+0)**; non-vacuity: β=1 vs β=0.3 accept decisions differ
12–15/130; β=0 exercises the `temper(0,·)=0.0` literal (no `0·(−∞)=NaN`). β=1 stays byte-identical
(slice-4 + §I1-R1R2 re-run 0.00e+0; full backstop pending).

**Remaining item-2 (NOT the knob):** the stepping-stone ESTIMATOR + `marginal-likelihood` SUBCOMMAND
(2b); the native `--beta-power` CLI flag (currently hardcoded 1.0 in main.rs); replica MC³ (I2,
separate mechanism).
