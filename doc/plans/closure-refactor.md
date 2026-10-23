# Closure refactor — de-bury all state/param-capturing stored closures (task #155)

**Directive (Ian, 2026-10-22):** closures that capture durable config/params or mutable state and are
**stored or returned** are FORBIDDEN (see the HARD RULE in `CLAUDE.md`). They defeat serialization
(checkpoint/ledger), engine marshalling (the TS↔Rust config boundary), and debugging. This rule + a
refactor were established once before on another machine and LOST (machine-local agent memory); the rule now
lives in the repo and this plan tracks eliminating the existing instances.

## Audit (2026-10-22, 6-agent parallel sweep): 87 findings — 47 flagship, 15 high, 23 medium, 2 low

| Subsystem | flagship | high | medium | low |
|---|---|---|---|---|
| substmodels | 21 | 0 | 0 | 0 |
| timetree-phylogeo | 18 | 12 | 2 | 1 |
| core-terms-runner | 5 | 2 | 4 | 0 |
| cluster | 3 | 1 | 1 | 0 |
| rest-of-ts | 0 | 0 | 16 | 1 |

**Two root shapes (≈62 of the findings):**
- **Shape A** — a `*Prior`/`*Term` factory returns a bare object whose `logProb`/`sampleInitial`/
  `onHistoryProposed`/override arrows close over the config consts (the `exponentialBranchLengthPrior(rate)`
  shape — `rate` is unreachable as a field).
- **Shape B** — a factory-local **mutable** object (per-run `ovCache`/prefels memos, `auxCaches`, resolved
  `fgSet`) buried in the closure — strictly worse (invisible stateful object behind a data-shaped interface).
- **Shape C** (smaller) — a term stores a **function** as config (`seqLogLik`, `orderedLogLik`, the marginal
  providers); these genuinely need tag+registry to be engine-marshallable.

**Confirmed clean (NOT findings):** all `Operator`/`Move` objects already hold config in `private readonly`
fields + `serializeState`. **The defect is purely in the TERM objects** — the operator layer is untouched.
`makeTargetLogLikelihood`/`makeTKFLogLikelihoodComponents` (bare functions over per-eval-reconstructed
params) are correctly not the anti-pattern.

## Pattern (Ian's choice: pure data + registry dispatch — the strictest, zero closures on terms)

- A term is **PURE DATA**: a `TermRecord = { kind, params, …plain-data fields }` — every parameter a
  readable field (serializable, marshallable, inspectable). No function members.
- Behaviour lives in a **registry of PURE functions keyed by `kind`** (`TermImpl`): `logProb(params, state)`,
  `operators(params)`, etc.
- The runner dispatches **by tag** via accessors (`termLogProb(t, state)` → `IMPLS[t.kind].logProb(t.params,
  state)`); it NEVER stores a closure over the params.
- Scaffolding: **`ts/term-registry.ts`** (`TermRecord`, `TermImpl`, `termImplRegistry`, `isTermRecord`, the
  dispatch accessors). During migration a term is EITHER a legacy `LogTargetTerm` (methods) OR a `TermRecord`;
  the accessors handle both, so terms convert one at a time. When all are records, drop the legacy branch +
  the `LogTargetTerm` method members, and `priorTerms` becomes pure data end-to-end.

## Gating (every increment is DB-CRITICAL — terms feed `logProb`/accept)

A pure-representational change (config moves closure→field; behaviour byte-identical). Each increment MUST
stay bit-identical: the fast suite (incl. the TS-trajectory goldens + `mcmc-resume-invariance`) green, the
relevant term-codec round-trip, and a **serialize→deserialize→marshal round-trip assertion on the converted
term** (the new gate the opacity defeated). The TS↔Rust `engine-logsub-parity` 0.00e+0 backstop confirms the
TS trajectory is unchanged (Rust is untouched by this TS-only refactor); run it batched per ~3-4 increments.

## Increment ladder (~13–16 increments; flagships that unblock marshalling + checkpoints first)

- **Inc 1a — scaffolding** (`ts/term-registry.ts`) — DONE.
- **Inc 1b — pattern template:** convert `exponentialBranchLengthPrior` → `TermRecord` + register its impl;
  widen `priorTerms`/`terms` to `TermLike[]`; route the ~5–8 consuming helpers (`sumTermLogProbs` + the
  sampleInitial/operator/sampleHistoryComponents aggregators) through the accessors; add the round-trip gate.
  Everything downstream copies this.
- **Inc 2–6 — substmodels engine-marshalled owners** (batched by Rust typed-config target, highest
  marshalling payoff): indel owners (`indelRatesPrior`/mixfrag → `IndelMoveCfg`); GTR (`gtrBlockGibbsPrior`/
  `nucleotideModelPrior` → `GtrModel`); rate mixtures (`gammaIidRateMixture`/`invariableSitesPrior`); codon
  (`goldmanYangKaKsPrior`/`mutSelPrior`/`mutSelSitesPrior`, + hoist `ovCache` to fields); the FUBAR/mixture
  substmodels (codon-site-ω, RASER(±per-site), branch(-site)-ω, partition, C-mixture — buried config AND
  mutable caches; split if large).
- **Inc 7 — MixDom** (owns both factors): `mixdomTarget`/`mixdomOrderedTarget`/`mixdomTrainTarget`.
- **Inc 8 — core aux seams (Shape C):** `withAncestralSeqs`, `withIndelOrdering`, `indelOrderingTerm`,
  `ancestralSequencesTerm` — `seqLogLik`/`orderedLogLik` → tag+registry; hoist `auxCaches`.
- **Inc 9 — cluster:** `catPoissonPrior`, `columnCRPCap2Prior`, `columnDynfieldPrior` + their models (declare
  the caches). (dynfield stays TS-only per directive, but is still the checkpoint surface.)
- **Inc 10–12 — timetree `ownsTreePrior` terms, by family** (coalescent/clock; BD family; structured+trait →
  `mode2_json`/`trait_json`), folding the `*TermFixed` siblings; then **retire the parallel
  `tree-prior-registry.ts buildSpec/build` duality** (the term is now self-describing).
- **Inc 13 (optional) — plugin-reports:** tagged `ReportSource` + pure extractors (prioritize the
  RNG-capturing sources for reproducibility).

## What NOT to refactor (the honest line)

Refactor where config feeds `logProb`/accept, is marshalled to the engine, or must round-trip a checkpoint.
LEAVE: all Operators/Moves (already fields + `serializeState`); `makeTargetLogLikelihood`/
`makeTKFLogLikelihoodComponents` (bare functions, per-eval params); the two AttachmentProposals (rebuilt
per-move from serializable `ReattachOpts.attach` — refactor only for kernel inspectability, lowest priority);
`rest-of-ts` checkpoint stores / `nn-trajectory-logger` / `model-finder BaseModelSpec` / `build-run
tolerantInput` (local side-effect sinks / single-sweep tooling / never-serialized — class-ify only if touched
incidentally); the summed-out demonstrators' `SeqLogLik` (`(History)=>Real` by design, no engine counterpart).
"All of them" literally includes the `fsCheckpointStore(path)` one-liners — those bury nothing durable; leave
them. **New code must already comply with the HARD RULE regardless.**

## Side benefit

Once priorTerms expose `{kind, params}` as data, the abandoned **INC-O0d transparent `runMCMC`→engine backend
switch** becomes feasible (it was shelved precisely because priorTerms were opaque closures): a generic
`kind`-keyed marshaller reads each term's config off `priorTerms[]` and emits the Rust typed owner config —
the backend becomes selectable at the `runMCMC` boundary, not only via the CLI's bespoke flag plumbing. The
direct-config `runMCMCViaEngine` driver (O0d-2) remains the fallback.
