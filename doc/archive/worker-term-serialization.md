# Plan: let parameter-sampling terms cross the replica worker boundary

## STATUS: SHIPPED 2026-06-23 (Phases 0–3; full suite 1048 green)

- **Phase 0** — `ts/term-codec.ts`: `LogTargetTermSpec` union + `buildTerm(spec, ctx)`
  registry; `ts/__tests__/term-codec.test.ts` (7) round-trips clone-safe ≡ factory.
- **Phase 1** — workers rebuild terms from specs + own/persist/swap `extra`; swap
  criterion computed in-worker; CLI emits specs and allows concurrent rungs with
  `--gtr`/`--sample-indel`.  Gate: `ts/experiments/diag-replica-param-parallel-equiv.ts`
  — parallel ≡ serial bit-for-bit (Δ logL 3.6e-15, identical swap + term-op counts).
  **The ~N× serial penalty is gone.**
- **Phase 2** (light, per Ian) — the 3 adaptive operators are CLASS instances with
  explicit adaptive-state fields, not closure `let`s.  Behaviour-preserving: freq
  block-Gibbs DB = 0.0009 (unchanged); 38 unit tests pass.  The heavier full
  StateSlot externalization was SKIPPED (its only payoff, adapt-firing bit-equivalence,
  never triggers at real swap intervals < `ADAPT_INTERVAL_ITERS`).
- **Phase 3** — replica snapshot persists per-chain sampled `extra`; resume restores
  it (`ts/__tests__/replica-mcmc.test.ts` #181).  finalTarget-spec deferred (no
  concrete consumer today).

Key reframing discovered en route: the closures never had to be flattened for the
concurrency goal — the worker rebuilds terms from plain specs, so the SPEC crosses
the boundary, not the closure.  Phase 2 became code-cleanliness, not a blocker.

---


## Why

Replica exchange runs `N` temperature rungs. With `--rung-concurrency > 1` each rung
runs in its own `worker_thread`, so the rungs advance in parallel (wall ≈ one rung).
But the config sent to a worker is serialized with the structured-clone algorithm,
which **cannot clone functions/closures**. The parameter-sampling priors (`--gtr`,
`--sample-indel`) are function-valued `LogTargetTerm` objects (live `logProb`,
`operators[].propose/adapt`, `likelihoodFactorOverrides`, an E-step cache), so the
runner rejects them for `rung-concurrency > 1` and falls back to **serial** rungs —
the ~N× slowdown that makes the `param`/`both` cells of the 2×2 experiment ~4× slower
than the `none`/`tree` cells.

Goal: make terms **reconstructable in a worker from plain serializable config**, so
param sampling runs on the concurrent path and the serial penalty disappears.

## Survey findings (read-only, 2026-06-23)

The closure-bearing surface: `LogTargetTerm.{logProb, logProbDecomposed?, sampleInitial,
sampleHistoryComponents?, isValidHistory?}`, `Operator.{propose, adapt?}`,
`likelihoodFactorOverrides`, and `PluggableFinalTarget.{substitutionLogL, indelLogL,
columnLogProb}`.

**Captured state, per term factory (11 total):**
- **10 of 11 terms capture only immutable plain-data config** (scalars, arrays, prior
  specs): `indelRatesPrior`, `gammaIidRateMixture`, `invariableSitesPrior`,
  `exponentialBranchLengthPrior`, `tabulatedLikelihoodApproximator`, and the five
  timetree terms (`timeTreeMovesTerm`, `timeTreeRateMovesTerm`, `constantCoalescentTerm`,
  `strictClockTerm`, `uclnClockTerm`). Each is trivially reconstructable from its `opts`.
- **`gtrBlockGibbsPrior` is the only fiddly one:** it captures `base: TKF92Params` (whose
  `.sub` is a `DenseRateMatrix`/`BlockyRateMatrix` class instance) and a `makeEStepCache()`
  LRU keyed by object identity. BUT `base` already has a serializer
  (`tkf-params-codec.ts`: `serializeTKF92Params` → `DenseRateMatrixSpec`/`BlockyRateMatrixSpec`),
  and the E-step cache is a pure performance cache that can rebuild empty in the worker.
  So even this term is reconstructable; it just needs the codec + an empty cache.

**Mutable state hiding in closures (the real "antipattern" instances):** only the
**adaptive operators** keep mutable `let` tuning state in closure scope —
`gtrBlockGibbsPrior` (block size `K`, Dirichlet concentration `S`, hill-climb counters
`nAdapt`/`kDir`/`lastTput`) and `indelRatesPrior` (slide widths `sigKappa`/`sigRate`/`sigR`).
`gamma`/`invariable` use a fixed `sigma` (no mutable state). Latent quirk: on the serial
path `config.priorTerms` is ONE object shared by every rung, so this adaptive state is
currently **entangled across all temperature rungs** — externalizing it per-rung is
strictly more correct.

**What already externalizes cleanly:** the sampled parameter VALUES live in
`ChainState.extra` (`Map<string,StateSlot>`), which already has a JSON-safe codec
(`serializeExtra`/`deserializeExtra` over `RealArray`/`IntegerArray`/`StringMap`/`RealMap`),
already persists across swap blocks on the serial path (#160 `chainExtras`), and already
swaps alongside the history. The worker boundary already transports the History (cigar)
and `TKF92Params` (codec). So the only mutable run-state still hiding in a closure is the
adaptive-operator tuning.

**Worker boundary today:** `replica-worker-pool.ts` ships a plain-data `blockConfig`
(`tkf-params-codec` spec + scalars); `replica-mcmc.ts` throws for `priorTerms`,
`finalTarget`, `proposeEnvCoords`, `adaptLadder`, `adaptMoveWeights` when
`rung-concurrency > 1`. The parallel path does NOT handle `extra` at all (it never had to).
Snapshots don't persist `extra` either.

## Architecture principle

The clean design is already 90% present: **a term = (immutable spec) + (behavior built
from the spec); ALL mutable run-state lives in externalized `StateSlot`s**, which have a
codec and travel on swaps. Closures should capture only the immutable spec. The only
violation is the adaptive operators' `let` tuning. So this is NOT a blanket "rewrite every
term as a class" job — most of the framework is already correct. Two targeted pieces close
the gap: (a) a term **spec + builder registry** so terms reconstruct anywhere; (b)
externalize the ~3 adaptive operators' mutable tuning into `StateSlot`s.

Prefer the existing **codec-module idiom** (`term-codec.ts`, mirroring `tkf-params-codec.ts`)
over an OO class hierarchy: same serialization benefit, far less churn, and it doesn't
touch the DB-validated factory bodies.

## Phased effort

**Phase 0 — term spec + builder registry (the cheap 80%).** ~1–2 days, LOW risk.
- `ts/term-codec.ts`: a `LogTargetTermSpec` discriminated union (one variant per term,
  plain config) + `buildTerm(spec, base?) → LogTargetTerm` that calls the existing factory.
- CLI builds **specs** (not live terms) for the replica path; the worker rebuilds via
  `buildTerm`. 10 terms are ~5–10 lines each; `gtrBlockGibbsPrior` reuses the TKF92 codec
  for `base` and rebuilds the E-step cache empty.
- Additive; existing factories unchanged; pattern already proven by `tkf-params-codec.ts`.

**Phase 1 — `extra` lifecycle in workers (sampled values cross + persist + swap).** ~1.5–2.5
days, MEDIUM risk.
- Worker owns its `extra` per position: `sampleInitial` on first block, persist across
  blocks, report `finalExtra`, follow the state on a swap-relabel (same model as History).
- Transport via the existing `serializeExtra`/`deserializeExtra` at pool init / `getStates`.
- Swap criterion computed in-worker: the worker has the reconstructed term, so it folds its
  `extra` through the term's `likelihoodFactorOverrides` locally (no cross-boundary function).
- **Correctness gate:** a parallel-vs-serial param-sampling equivalence test (same seed →
  same cold-chain trace) + the existing replica DB/parity suite stays green.

Phases 0+1 alone **deliver the goal** (param sampling on concurrent rungs; kill the ~N×).
Adaptive tuning would then live per-worker-position (fine — arguably better than today's
cross-rung entanglement); it just wouldn't ride along on a swap.

**Phase 2 — externalize adaptive-operator state (the literal "flatten closures").** ~2–3
days, MEDIUM–HIGH risk (touches DB-validated operators).
- Move `K, S, nAdapt, kDir, lastTput` (gtr) and `sigKappa/sigRate/sigR` (indel) out of
  closure `let`s into `StateSlot`s read/written by `propose`/`adapt`.
- DB-revalidate `freqBlockGibbs` (`_stat_hr_freqblock_db`) + indel SBC after externalization
  — the math must be bit-unchanged. The cost here is the revalidation, not the edit.
- Bonus: fixes the latent cross-rung tuning entanglement.

**Phase 3 — optional follow-ons.** ~1–2 days, LOW–MEDIUM risk.
- Same spec/registry for `PluggableFinalTarget` (separable extensibility surface).
- Persist `chainExtras` in the replica snapshot (orthogonal; today resume drops sampled
  state + tuning).

## Bottom line

- **Minimum to remove the serial penalty for param sampling: Phases 0 + 1 ≈ 3–4 days, MEDIUM risk.**
- **Full clean "no mutable state in closures": + Phase 2 ≈ 5–7 days.**
- **+ finalTarget & snapshot parity: + Phase 3 ≈ 6–9 days.**
- A blanket class rewrite is NOT recommended — it's higher churn for the same serialization
  benefit and would needlessly disturb DB-validated factory bodies. The targeted spec/registry
  + adaptive-state externalization is the right shape.

## Files touched (estimate)
`ts/term-codec.ts` (new) · `ts/replica-worker.ts` / `ts/replica-worker-pool.ts` (extra
lifecycle + term rebuild) · `ts/replica-mcmc.ts` (drop the priorTerms/​finalTarget throws on
the parallel path; thread specs) · `ts/cli/evolmoves.ts` (emit specs for replica) ·
`ts/substmodels/{gtr-blockgibbs,indel-rates}.ts` (Phase 2: adaptive state → slots) ·
new `ts/__tests__/replica-param-parallel-equivalence.test.ts` + DB re-runs.
