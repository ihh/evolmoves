# Plan: tidy the plugin / kernel-extension surfaces

**Status:** proposal for review (no code yet).
**Author:** agent, 2026-06-24.
**Motivation:** building MixFrag (indel factor-override + cache + move-weight override,
`45f748f`/`9744268`/`ae95d67`) and scoping the C-mixture HR program (#193, P0–P4)
surfaced friction in the APIs a *target-likelihood plugin* author touches. Tidy these
**first**, so the C-mixture work — and the more demanding **TKF-DP sampler** after it
(`\secref{tkfdp}`, F2.5b) — land on clean surfaces rather than threading the rough ones.
The generic F5.5 plugin extensions A–G are already landed (2026-06-11); this plan is about
the surfaces *above* them, and about the two TKF-DP-specific surfaces that don't yet exist
(§"Preparing the TKF-DP sampler").

**Hard constraints (this is structure, not algorithm):**
- **No algorithm / LaTeX changes** — pure API/structure tidy.
- **Every refactor additive + bit-identical**, regression-pinned per `doc/migration-playbook.md`
  (a golden for any state/codec-touching change). Don't churn the kernel math, the move
  kernels, or the runner core loop.
- **Keep the surfaces that are already clean** — emulate, don't replace.

---

## 0. The surfaces a plugin author touches today (the map)

| Surface | Where | State |
|---|---|---|
| `LogTargetTerm` | `priors.ts:323` | **14 optional fields** — god-interface |
| `Operator` | `priors.ts:222` | clean (name/weight/kind/propose/adapt) — keep |
| Slots + codecs | `priors.ts` (`StateSlot`, `registerSlotCodec`) | clean — keep |
| Slot→params fold | `tkf.ts:146` `TKF92_SLOT_SPECS` + `tkf92ParamsFromState` | **closed registry** (TKF92-internal) |
| Factor-override registry | `priors.ts` `likelihoodFactorOverrides` + `collect*`/`validate*` | clean — **the blessed path** |
| `PluggableFinalTarget` | `mcmc.ts:750` | **redundant** with the above (already lowered to it) |
| `boundExtra` read | `mcmc.ts` (override reads sampled slots) | clean — keep |
| Term codec | `term-codec.ts` (`LogTargetTermSpec` + `buildTerm`) | **per-term boilerplate** |
| CLI wiring | `cli/evolmoves.ts` (flag + push + spec-push) | **per-term boilerplate** |
| Move-weight override | `priors.ts` `moveWeightOverrides` (new, `ae95d67`) | clean — keep |
| Tempering axes | `getTempAxis` / `temperatures` | clean — keep |

The clean surfaces (factor-override + `boundExtra`, `moveWeightOverrides`, `Operator`,
slot codecs, tempering axes) are the model to copy. The four rough ones are the targets
below.

---

## R1 — One blessed target-plugin entry point

**Problem.** Two ways to install a target factor: (a) a `LogTargetTerm` with
`likelihoodFactorOverrides` (the F5.5 registry — MixFrag uses this), and (b) a
`PluggableFinalTarget` with `substitutionLogL`/`indelLogL`/`columnLogProb` (#145B — the
geometric-gap test uses this). (b) is **already lowered** to (a) by
`finalTargetToFactorOverrides`/`finalTargetTerm`; its only genuine extra is the
`columnLogProb` + `perColumnCacheable` column-loop convenience (the #35 per-column memo).
An author faces two doors to the same room with no signpost.

**Change.** Bless (a) — *a term with `likelihoodFactorOverrides`* — as THE mechanism.
Reframe `PluggableFinalTarget` as a documented **thin convenience** that compiles to a
term, keeping `columnLogProb`+`perColumnCacheable` as an opt-in helper a term can use for
the column-cache win. Add a one-paragraph decision tree to the plugin guide. No behaviour
change (the lowering already exists); possibly a rename/re-export to make the relationship
obvious.

**Risk:** low (docs + maybe a re-export). **Validation:** the existing finalTarget +
override tests pass bit-identically.

---

## R2 — Document + open the "sampled-state → model" seam

**Problem.** Two coherent-but-undocumented fold patterns:
- **(i) registry fold** — `TKF92_SLOT_SPECS`/`tkf92ParamsFromState`: GTR exch/freq, +Γ, +I,
  indel-rates declare a slot and the registry folds it into the **built-in** `TKF92Params`
  the default likelihood reads.
- **(ii) override read** — MixFrag owns a slot and reads it from `boundExtra` inside its
  factor override (no fold into a shared params object).

Both are fine, but (i) is a **closed `const`** — a plugin that wants to retune *built-in*
params (e.g. a new sub-`Q` reparametrisation) cannot register a fold without editing
`tkf.ts`; and the author has no guidance on which pattern to use.

**Change.** (a) **Document the delineation**: *retuning built-in params* → registry fold;
*owning your own factor* → override + `boundExtra`. (b) **Open the registry**:
`registerSlotFold(name, spec)` so a plugin can add a slot→params fold without editing
`tkf.ts` (additive; existing folds unchanged). The C-mixture target, which retunes
`params.sub` (the `BlockyRateMatrix`), is the first beneficiary — it can fold via the
registry *or* read+rebuild in its override; the doc says which and why.

**Status (R2): (a) DONE** — the two-pattern delineation is documented in-code at the
`TKF92_SLOT_SPECS` contract (`tkf.ts`), where authors look.  **(b) DEFERRED (YAGNI)** —
investigation found that *none* of MixFrag / C-mixture / TKF-DP needs the open registry:
all read their sampled slot from `boundExtra` inside their factor override and never fold
into `TKF92Params`; only GTR/Γ/I (which retune the *built-in* likelihood) use the registry
fold.  Per the no-speculative-churn rule, `registerSlotFold` waits for a plugin that
actually retunes built-in params.

**Risk:** low (documentation only as shipped). **Validation:** comment-only; typecheck.

---

## R3 — `LogTargetTerm` → additive capability facets

**Problem.** A 14-field interface; an author meets all of it to write a 3-field term. The
fields cluster into capabilities: *state* (`stateSchema`+`operators`+`sampleInitial`),
*factor override* (`likelihoodFactorOverrides`), *move weighting* (`moveWeightOverrides`),
*history hooks* (`onHistoryProposed`/`isValidHistory`/`sampleHistoryComponents`),
*calibration* (`providesTimeCalibration`/`clockHyper`), *tempering* (`logProbDecomposed`).

**Change — ADDITIVE only (no field removed).** Define capability sub-interfaces +
type-guards (`isStateful`, `isFactorOverriding`, `isMoveWeighting`, `isHistoryHooking`,
`isCalibrating`); `LogTargetTerm` stays the union for back-compat. The runner narrows by
guard instead of optional-field probing; a new plugin implements only the facets it needs,
and the guide presents the facets, not the wall of fields. Keep it additive — a destructive
split of the interface is explicitly a **non-goal** (too much churn for the win).

**Risk:** low if additive (no removals); the runner's narrowing migrates incrementally.
**Validation:** every existing term still satisfies the union; runner behaviour
bit-identical.

---

## R4 — Cut the per-plugin boilerplate (codec + CLI)

**Problem.** Each new term touches **three files**: the factory (`substmodels/*.ts`), a
`LogTargetTermSpec` variant + `buildTerm` case (`term-codec.ts`), and a CLI flag + push +
spec-push (`cli/evolmoves.ts`). Easy to drift (e.g. forget the codec variant → the term
silently can't cross a worker boundary).

**Change.** A `registerTerm({ type, factory, optsSchema, cli? })` registry co-locating the
factory + codec spec + CLI metadata; `buildTerm` and the CLI spec dispatch read the
registry instead of hand-written switches. Each plugin registers once. (MixFrag, indel-rates,
GTR, etc. migrate to it as the proof.)

**Risk:** medium (touches the codec + CLI dispatch). **Validation:** existing terms
round-trip through the registry identically (codec round-trip + CLI smokes); do this
**after** R1–R3 settle the shapes.

---

## R5 — Polymorphism seam for the data-informed E-step (the HR bridge)

**Problem.** `holmesRubinEStep(history, sub: DenseRateMatrix)` is closed to mixtures — the
structural blocker for the C-mixture HR work (#195/HR-P1).

**Change.** Type the E-step over `RateMatrix` (or a small `EStepModel` seam); a mixture impl
loops classes × per-column responsibilities. This is the **first step of the C-mixture
program**, executed *after* R1–R4 so it lands on the tidied surfaces. (It overlaps HR-P1 and
is LaTeX-gated on the mixture-E-step amendment.)

**Risk:** medium (hot path, WASM-ported). **Validation:** the `DenseRateMatrix` path
bit-identical; WASM parity.

**Status: FOLD into HR-P1 (#195), not standalone.** A bare type-widening to
`RateMatrix` would be speculative — a `BlockyRateMatrix.getMatrix()` materialises the
augmented matrix, so the E-step genuinely needs *per-class* handling, not just a wider
signature. The seam is only meaningful once the mixture E-step exists (LaTeX-gated). Same
rationale as R4 → web-G: a "tidy" whose only consumer is a specific sampler is better built
*with* that sampler than as a speculative standalone step.

---

## R6 — Refresh the plugin-author guide

Fold the results — one blessed entry point (R1), the fold/override decision tree (R2), the
capability facets (R3), the term registry (R4) — into `doc/plugin-author-guide.md`, with a
worked end-to-end example (MixFrag as the canonical "own-factor" plugin; GTR as the
canonical "retune-built-in" plugin).

---

---

## Preparing the TKF-DP sampler (the A-coupled plugin)

TKF-DP (`\secref{tkfdp}`, F2.5b — `doc/archive/f25b-dp-column-clustering.md`) is the third
target plugin and the most demanding. It overrides `'substitution-felsenstein'` with a
cluster-aware column sum (singletons → `p_smarg`, covariant pairs → `p_pmarg` over a
`k²×k²` Potts CTMC), and — unlike MixFrag / C-mixture / GTR, whose sampled state is
*independent* of the alignment — its sampled state (the column **partition** `B`) is
**coupled to the alignment `A`**: a move that changes `A` must reinstantiate `B`
(f25b's `unpair → realign → repair` decomposition). That coupling is the new surface
stress; everything else rides surfaces already in place:

| TKF-DP need | Surface | Status |
|---|---|---|
| Override the substitution factor with a cluster sum | `likelihoodFactorOverrides['substitution-felsenstein']` | **ready** (R1) |
| Read the sampled partition `B` in the override | own a slot + `boundExtra` read | **ready** (the MixFrag pattern) |
| A `'coup'` (Potts) tempering axis | named tempering-axes registry (F5.5 A) | **ready** (landed) |
| Per-column-pair content cache | plugin-rolled cache (the MixFrag pattern) | **ready** (convention — R2 doc) |
| Partition `B` **reinstantiated when `A` moves** | `onHistoryProposed` term hook | **PARTIAL → R7** |
| Plugin-driven constrained realign (`unpair → [realign] → repair`) | a term hook to pin `AlignSubtree`'s envelope (Extension H) | **MISSING → R8** |

So beyond the landed F5.5 A–G extensions, TKF-DP needs exactly **two** framework surfaces
that don't fully exist — both additive, and both also serving **F3.4's relaxed clock**
(whose created-branch rates are likewise history-coupled). Preparing them now is the point
of this addendum. The TKF-DP *algorithm* (which columns to pin, the unpair/repair
acceptance, the Potts CTMC) stays its own spec; R7/R8 are only the framework hooks.

### R7 — Complete `onHistoryProposed` (Stage-2: adopt the term's extra-patch on accept)

**Problem.** The `onHistoryProposed` hook (a term patches its own slots when a
topology/alignment move proposes a new `History`) is only **Stage-1**: the runner threads a
`proposedExtra` for the canonical branch-length slot, but the *term hook's* `extraPatch` is
discarded, and `reattachMTM` does not invoke the hook at all (`mcmc-runner.ts:1761`). A
plugin whose sampled state is coupled to `A`/topology (TKF-DP's `B`, F3.4's per-branch
rates) therefore can't keep its state consistent across alignment/topology moves.

**Change.** Finish Stage-2: every history-changing move (PG/PGA/NNI/NNIA/AS, **including**
`reattachMTM`) runs `applyHistoryProposedHooks`, adopts the summed `extraPatch` into
`currentExtra` iff the move accepts, and folds the hook's `logHR` — with the rjMCMC
dimension-matching Hastings for auxiliary state the move *creates* vs *destroys* — into the
accept ratio. Additive (no term uses the hook today). Pin a bit-identical golden on the
existing chains.

**Risk:** medium (touches the accept path of every history move). **Validation:** existing
goldens bit-identical; a new DB test that a hook-owning term stays consistent across
alignment moves.

**Status (R7): the mechanism is ALREADY LIVE — the premise was a stale comment.**
Investigation found `reattachMTM` (the K=1 dispatch path for PG/PGA/NNI/NNIA/slide — the
moves that change topology/alignment) **already** fires `onHistoryProposed`, folds its
`logHR` into the accept ratio (`mcmc-runner.ts:2074`), and merges its extra-patch into the
accepted `proposedExtra` (`:2081`, adopted at `:2927`, snapshotted #181). The "Stage-1
discards extraPatch / Stage-2 will track extra" notes in `priors.ts` and `mcmc-runner.ts`
were **obsolete** — corrected. So R7 needed **no accept-path change** (and blindly
refactoring already-correct DB code was the real risk the golden-first caution guarded
against). The residual is consumer-specific and folds into the consumer (same as R4/R5):
the un-validated combinations — multi-try (K>1)+hook and dated/Mode-2+hook — deliberately
**THROW**, and the rjMCMC dimension-matching `logHR` correctness is the *term's*
responsibility (the runner only folds it), DB-validated when F3.4 clock / TKF-DP supplies a
real hooking term. The standalone tidy is therefore complete at R1–R3 + R6 + this R7 doc
correction; R4/R5/R7-residual/R8 all land with their consumers.

### R8 — Extension H: a term hook to pin the realignment envelope

**Problem.** TKF-DP's "realign between pinned covariant columns" is a *tested core
primitive* (`AlignSubtree` + `MCMCConfig.proposeEnvCoords`), but **there is no plugin hook
for a term to supply the envelope pins** (f25b R-2): `proposeEnvCoords` is a chain-config
option, not something a term can drive per-move. So a plugin can't compose
`unpair → [constrained realign] → repair`.

**Change.** Add an opt-in term hook — `proposeRealignAnchors?(state, rng) → EnvelopeCoordinates`
(name TBD) — threaded into the `AlignSubtree` realign step when the owning term drives it,
exposing the existing `proposeEnvCoords` machinery to terms; plus a narrow "invoke a kernel
realign sub-move from a term operator" seam (the `unpair`/`repair` `B`-moves stay TKF-DP's
own operators; only the realign is borrowed). Keep the seam narrow — it's the one place a
plugin reaches into alignment-move internals.

**Risk:** medium (exposes alignment-move internals — keep narrow). **Validation:** the
existing `proposeEnvCoords` path bit-identical; a smoke that a term can drive a pinned
realign.

**Status (R8): FOLD into TKF-DP** (Ian's call, 2026-06-24, consistent with R4/R5/R7-residual).
The additive threading (a `proposeRealignAnchors?` term hook → `AlignSubtree`'s envelope) is
safe in isolation, but its *correctness* — a term-pinned realign preserving detailed balance
— is only exercised/validated by TKF-DP's actual `unpair → [pinned realign] → repair`
decomposition. So build the hook there, where it can be DB-validated, rather than as a
speculative standalone prep step. **The standalone extension-surface tidy is therefore
COMPLETE at R1–R3 + R6 + the R7 doc correction.**

---

## Sequencing

1. **R1 + R2** (document + open the entry/fold surfaces) — low-risk, high-clarity; do first.
   They make "how do I write a target plugin?" answerable in one read, which directly
   de-risks both the C-mixture and TKF-DP targets.
2. **R3** (additive facets) + **R6** (guide) — anytime; pair them. R3's `HistoryHookingTerm`
   facet is the one R7 makes load-bearing, so do R3 just before / together with R7.
3. **R4** (term registry) — **fold into the web-readiness `OptionSpec`/G workstream**
   (it's the per-plugin half of the same registry; see §Intersection). Not a
   standalone step.
4. **R5** — **folds into HR-P1** (#195), not a standalone step (see R5 status); the C-mixture
   mixture-E-step builds the seam where it's actually used.
5. **R7 + R8** (history-proposed Stage-2 + Extension H) — the bridge into the **TKF-DP**
   sampler (and F3.4 relaxed clock); land after R3. These are the only two pieces TKF-DP
   needs that don't exist yet, so doing them here means F2.5b "week 0" is already paid.

Each is independently shippable + reverts cleanly; the only hard order is R7 after R3
(R7 fills in the history-hook facet) and R5/R7/R8 before their respective sampler programs.

## Intersection with the web-readiness plan (`doc/archive/web-readiness.md`, `f0ce4c4`)

The web plan and this tidy align, with one overlap to coordinate:

- **R4 (term registry) IS the per-plugin half of the web plan's §8 `OptionSpec`
  registry (workstream G).** §8 wants ONE declarative `OptionSpec` per option
  (type/default/choices/range/group/label) projected to CLI + manifest + form;
  R4 wants a plugin's term to register factory + codec + CLI-metadata once. Same
  surface — a plugin's term-registration should **contribute `OptionSpec`
  entries** to the shared registry, not a separate CLI-metadata format. →
  **Re-sequence: don't build R4 standalone — fold it into the web `OptionSpec`/G
  workstream** (one registry, not two). R1–R3 + R5–R8 are independent and proceed
  now.
- **Constraint (serves both):** the `OptionSpec` data lives in a browser-safe core
  module (`ts/options-spec.ts`, per §8.2 / the §2-E `web.ts` barrel) — it must NOT
  import `commander`. The commander generator and the form both *consume* it; the
  term factory + its OptionSpecs stay pure data, CLI wiring out of core.
- **Rest of the tidy is web-aligned, no conflict:** every refactor is additive +
  keeps core pure (no I/O) — exactly the web plan's §3 principle. Factor-override +
  `boundExtra` + env-guard patterns are browser-safe (the web plan cites MixFrag's
  `mixfrag.ts:393` guard and `term-codec.ts` as already-ready). R3 facets, R7
  history-hook, R8 realign-hook add no I/O and bundle cleanly.
- **`kind:'file'` inputs:** `--mixfrag <file>` (and `-i`/`-m`/`--tree`) become
  upload/paste widgets (§8.3) — already CLI-side (the read is in `cli/`, not core),
  so they fit the form model without core changes.

## Non-goals

- No restructuring of the kernel math, move kernels, or runner core loop.
- No destructive removal of `LogTargetTerm` fields (R3 is additive).
- No behaviour change anywhere — every step bit-identical, regression-pinned.
- **No sampler algorithms.** The C-mixture mixture-E-step math, and TKF-DP's
  unpair/repair `B`-moves + Potts CTMC, are the sampler programs (#193, F2.5b) — this plan
  delivers only the framework *surfaces* they sit on (R5 for C-mixture; R7/R8 for TKF-DP).

## Validation discipline (every refactor)

`npm run typecheck` clean · full fast suite green · a bit-identical golden for any
state/codec-touching change (`doc/migration-playbook.md`) · codec round-trip + a CLI smoke
for R4.

## Open questions for the reviewer

1. **R3 aggressiveness** — additive facets only (my recommendation, low churn), or a deeper
   restructure of how the runner consumes terms?
2. **R4 scope** — full term-registry now, or just co-locate the codec variant beside each
   term factory (a lighter "stop the drift" fix) and defer the CLI half?
3. **Sequencing vs the C-mixture program** — do all of R1–R4 before touching #194, or
   interleave (R1+R2+R5, then C-mixture, then R3/R4 as cleanup)?
4. **R7/R8 timing** — land them now as TKF-DP prep (my recommendation: small, additive, and
   they also unblock F3.4's relaxed clock), or defer to F2.5b "week 0"? R7 (history-hook
   Stage-2) is the riskiest item in the whole plan — it touches the accept path of every
   history move — so it wants its own commit + golden regardless of when.
