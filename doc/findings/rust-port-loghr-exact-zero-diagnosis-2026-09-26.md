# GTR block-Gibbs logHR ~1e-14 — exact-source diagnosis (2026-09-26)

**Question:** why is the engine-vs-`runMCMC` per-move logHR ~1e-14 (not 0) on the GTR block-Gibbs
moves — and, since the same floor appears on single-class GTR (shipped) and every substitution-param /
align / topology gate, on essentially every move?

**Answer (fully pinned + empirically confirmed):** two sources, **both pure floating-point
summation association** — no algorithmic, transcendental, or model difference. The per-term values
(logSub, gap probs, transition matrices, 2F1, logGammaPdf, the Holmes-Rubin E-step) are all
byte-identical between the tiers.

## Method

Instrumented both tiers to decompose each term-op's logHR into `op_log_hr / target_delta /
prior_delta` (+ the raw `new_full` / `cur_ll`), on a single-class GTR exch+freq chain with **no
branch-length moves** (so logIndel is constant and cannot enter via a BL change) and byte-identical
sampled params. Then compared `logSub` / `logIndel` directly, and swept `logSub` over 30 random
(exch, freq).

## Findings

| component | Δ | exact cause |
|---|---|---|
| `op_log_hr` (gammaBlockLogQ / freqSubSimplexLogQ / uniformizationAlpha) | **0.00e+0** | byte-identical |
| samplers (Gamma, Dirichlet), Holmes-Rubin E-step, `lgamma` | **0.00e+0** | byte-identical |
| `logSub` | **0.00e+0** | byte-identical — **swept 30 random (exch,freq), all 0** |
| **`logIndel`** | **3.553e-15** | **summation ORDER** |
| **GTR prior delta** | **2.22e-15** | **summation STRATEGY** |

### logIndel — summation ORDER (the dominant source)

`log_indel_history` (`rust/src/engine.rs`) iterates `h.pairwise.iter()` (an **`FxHashMap`** →
deterministic-but-arbitrary hash order) for the per-branch gap-prob sum, and
`get_tree_nodes(...).iter()` (an **`FxHashSet`** → hash order) for the per-node marginal-length sum.
TS `computeLogIndel` (`ts/mcmc.ts:1214`) iterates `history.pairwise` (an insertion-ordered `Map`) and
`GetTreeNodes` (an insertion-ordered `Set`). `logIndel += …` is order-dependent in f64.

**Confirmed:** summing the 6 per-branch gap-probs (DNA-4 fixture) in sorted-forward vs sorted-reverse
order differs by **7.105e-15** — larger than the observed logIndelΔ of 3.553e-15, so summation order
*alone* fully accounts for it.

Neither order is canonical: TS's insertion order is **build-history-dependent** (a latent
resume-safety defect, same class as `[[rust-port-child-order-byte-identity]]`), and `FxHashMap` order
is **not stable across hashbrown/rustc versions**.

### How 3.55e-15 becomes ~1.4e-14 in the logHR (catastrophic cancellation)

Every move's target is `logSub + logIndel ≈ −69` (dominated by the two ≈ −31 / −37 terms). The
logHR's likelihood term is computed as `new_full − cur_ll` — a **(big − big)** subtraction. When the
delta is **small** (|Δ| ≲ 1, e.g. a freq move at 0.97), the sub-ULP logIndel-order difference (which
rounds `logSub+logIndel` to *adjacent doubles* on the two tiers) surfaces as ~1 ULP-of-69 ≈ 1.4e-14
and fails to cancel; when the delta is **large** (move 6, −18.8), it's absorbed → dTgt = 0. That
size-dependence is the proof.

### GTR prior — summation STRATEGY

Appears only on **exch** moves (0 on freq). Engine (`engine.rs` exch arm):
`prior_delta = Σ_block [ log_gamma_pdf(new_e) − log_gamma_pdf(old_e) ]` (per-element delta). TS
(`mcmc-runner.ts:4503`): `newPrior − currentPrior = sumPrior(proposed) − sumPrior(current) =
(Σ_all log_gamma_pdf(new)) − (Σ_all log_gamma_pdf(old))` (sum-then-subtract; the freq/Dirichlet part
cancels exactly). Same math, different f64 association. The engine's per-element form is both more
natural *and* more numerically stable (avoids near-equal-sum cancellation).

## Fix (scheduled after the safe re-baseline wins)

Impose a **canonical, content-derived summation order** (sorted branch-key for the gap sum, sorted
node-id for the marginal sum, sorted index for the exch prior) on **both** tiers, and unify the prior
delta to the per-element `Σ(new−old)` form. This is *correct*, not a parity hack: deterministic,
version-stable, resume-safe, and byte-identical. Decision-preserving golden re-baseline (same math,
different f64). Sequenced (per the 2026-09-26 plan) AFTER the audit's Theme F hygiene + the
align→probspace switch. See `doc/findings/rust-parity-awkwardness-audit-2026-09-26.md`.

## Note

The ~1e-14 floor on *all* the parity gates is the same phenomenon (non-canonical summation order in
the shared indel/target path). Canonicalizing it should collapse the logIndel-dominated gates toward
exact 0. The align/topology moves also carry the align-density machine-precision (~1e-13, the
ReversibleExp eigensolve), a separate item.

## UPDATE 2026-09-26 — RESOLVED for the param-move class (commit 561a9256)

Two Phase-1 fixes landed, both bit-neutral to accepts (185/185 parity + full fast suite 3106 green):

1. **Prior-grouping accept restructure.** `engine_full_target` folded the prior into the likelihood
   target, so a param move computed `(L+P)_new − (L+P)_cur` and lost ~1e-14 to catastrophic
   cancellation. Split into `engine_likelihood` (carried as `cur_ll`) + `engine_prior` (recomputed per
   move); every move now assembles `logHR = op + (newLL − curLL) + (newPrior − curPrior)` exactly like
   the runner (`mcmc-runner.ts:4503`). Align moves skip the prior delta (provably 0), topology moves
   already scored bl_prior via `reattach_weight`. Drove **engine-indel 5.7e-14→0.00e+0**,
   **engine-subparam/gtr-exch/gtr-freq/gtr-mix ~1e-14→0.00e+0 on protein-6/8**.

2. **bl-prior summation order.** `log_bl_prior` / `exponentialBranchLengthPrior` summed in map-iteration
   order (Rust FxHashMap arbitrary, TS Map insertion-order — neither canonical), the same class as the
   logIndel fix (a840f559). Canonicalized both to sorted-BranchKey order → **engine-blprior
   1.4e-14→0.00e+0 on all fixtures**. (Also resume-stable, per the checkpoint-resume-safety class.)

**Remaining residuals (every gate still passes at <1e-9):**

1. **★ `align_nodes` probspace conversion — SHIPPED 2026-09-26 (Ian's probspace-vs-log hypothesis was
   right); the eigensolve was NEVER the cause.** Earlier mislabeled "the ReversibleExp eigensolve" (WRONG —
   the eigensolve users `log_history_root_pswm`/`log_sub_history` are exactly `0.00e+0`). The non-zero
   components were the align-density SMIDE forward reads. **Measured with the SINGLE-CLASS component gate**
   (`engine_align_nodes == TS AlignNodes`, per branch × both orientations): the engine's OLD log-space
   `new_blocky` gave `maxFwdΔ` (`align_nodes`'s marginal) = 3.55–7.11e-15 and `revΔ` (`log_align_nodes_prob`'s
   `get_log_f`) = 1.78e-15 vs TS's PROBSPACE forward (`smide_probspace_forward_full_wasm`, the production
   default). **FIX (SHIPPED):** `align_nodes` + `log_align_nodes_prob` now build the probspace matrix
   (`build_probspace_forward_matrix`) and read its `get_log_f`/`get_log_forward`; the traceback is the SAME
   `smide_traceback`, now parameterized by a `get_log_f` closure so it walks the probspace cells (NO new
   traceback needed — my earlier worry about a Hirschberg-convention full-matrix probspace traceback was
   unfounded; the existing traceback algorithm is cell-source-agnostic). Added a shared
   `ProbspaceForwardMatrix::{get_log_f,get_log_forward}` (lifted from the WASM wrapper, which now delegates —
   one source of truth). **Result:** component gate `pathMismatch=0, maxProbΔ=0.00e+0, maxFwdΔ=0.00e+0,
   revΔ=0.00e+0` (bit-identical to TS on DNA-4/protein-6/8). The residual `selfΔ(rev==sampler)=1.78e-15` is
   NOT an engine inconsistency — it is **TS's OWN** rev-vs-sampler difference (its odds-emission
   `logAlignNodesProb` decomposition vs its traceback accumulation), now faithfully reproduced: since the
   engine matches TS on both rev (0) and sampler (0), `engine_selfΔ = |tsRev − tsLogProb|`. (The OLD log-space
   engine had `selfΔ=0` — a self-consistency TS does NOT have — while differing from TS by 1e-15: strictly
   *less* faithful.) Gates: full `engine-logsub-parity` 185/185, probspace-WASM-traceback + `mcmc.test`
   126/126 (the WASM `get_log_f` delegation is byte-identical ⇒ TS production align unchanged). **My interim
   "REFUTED" was a MEASUREMENT ERROR** — I'd read only the +Γ *chain* gate (dominated by the separate floor
   below), not the single-class *component* gate.
## The align/topology/treeScale/branchSlide CHAIN floor — ROOT CAUSE FOUND + FIXED (2026-09-26)

**The chain-logHR floor was NOT in the align proposal machinery at all — it was the TS runner's `evalLL`
using a different summation ASSOCIATION than the engine's likelihood.** A systematic per-move decomposition
(after two wrong guesses — the align-logHR-assembly association [changed, no effect] and an `exp(logAlpha)`
transcendental mismatch [refuted: treeScale-only final branch lengths were bit-identical, maxULP=0]):

- The floor appeared on **treeScale AND branchSlide** (not just align moves) when the chain started from an
  evolved/realigned history — but the pure movechain from the INITIAL history was `0.00e+0`.
- `engine_log_sub`, `engine_log_indel`, `align_nodes`, `SamplePaths`, and the treeScale Jacobian `hr` were
  ALL bit-identical per history. Yet the move's `logHR = hr + (newLL − curLL)` differed by 2.842e-14 —
  impossible unless a summand differed.
- **The decisive measurement:** `makeTargetLogLikelihood(h) − (computeLogSub(h) + computeLogIndel(h)) =
  2.842e-14` on evolved histories. TS's runner uses `evalLL = makeTargetLogLikelihood`, which accumulated
  indel gap terms (per branch), marginal terms (per node), AND substitution column terms into ONE
  interleaved running accumulator. `computeLogSub + computeLogIndel` (and the engine's `engine_likelihood =
  log_sub_history + log_indel_history`) accumulate two SEPARATE sums added at the end. Same summands,
  different association ⇒ ~1e-14 on evolved histories where the two `≈−69` partial sums round differently.
  Within TS this meant `evalLL` disagreed with `computeLogSub+computeLogIndel` by ~1e-14 — a latent
  inconsistency; the interleaved indel loops were ALSO non-canonical (Map/Set insertion order, a
  resume-safety smell the `computeLogIndel` fix had already addressed in ITS copy but not here).

**FIX (`ts/mcmc.ts makeTargetLogLikelihood`, Ian-approved 2026-09-26):** split the single accumulator into
separate `logSub` / `logIndel` / `logTrait` sums, canonicalize the base indel gap/marginal loops to sorted
order (matching `computeLogIndel`), and return `logSub + logIndel + logTrait`. At T=1/no-override/no-trait
this is EXACTLY `computeLogSub + computeLogIndel` (`makeTargetLogLikelihood − (computeLogSub+computeLogIndel)
= 0.00e+0`), so the engine is now bit-identical to the runner. Hot-rung tempering (per-transition indel)
is preserved. Decision-preserving golden re-baseline: branch-length-migration (30 records, 0 moveType/0
accept mismatch, 6 logHR_bits shifted) + attachment-proposal (40 records, 0/0, 4 shifted).

**Result** (`engine-logsub-parity` 185/185, full fast suite green): the SINGLE-CLASS chains
(treeScale/branchSlide/alignBranch/gtr-align protein) → `0.00e+0`; the +Γ align/topology protein chains
(alignBranch/reattachMtm/pruneGraft/nni) → `0.00e+0` (were 2.8–8.5e-14).

**Follow-on (same commit family): alignNode + alignSubtree logHR re-association.** After the LL fix,
alignNode/alignSubtree +Γ still showed 3.5e-15–1.07e-14 — NOT the SplitAndAlign midpoint density (my first
guess) but the SAME logHR-assembly association alignBranch had: the engine used
`log_proposal_ratio + log_rev − log_fwd + (new_ll − cur_ll)` while TS's AlignSubtree assembles
`log_proposal_ratio + (((log_rev − log_fwd) + new_ll) − cur_ll)`. Re-associating both (engine.rs) drove
alignNode + alignSubtree **+Γ AND +I+Γ protein → `0.00e+0`** (and alignSubtree +Γ DNA → `0.00e+0`).

**Residual that REMAINS** (all pass <1e-9, task #36 / item 2): the **DNA-4 small-tree logSub/logIndel ULP**
(1.4–4.3e-14) — a per-fixture logSumExp/summation-association boundary on the 4-taxon tree, present
single-class (gtr-align DNA) AND under mixtures. It does NOT mask the align machinery (which is now
bit-identical). Full record: rust-port.md §18.
2. **DNA-4 small-tree, mixture-logSub gates (~1.4–2.8e-14):** the mixture `logSumExp` reduction hits a ULP
   boundary on that one fixture where protein does not — possibly an association-order match, possibly
   irreducible. Lower priority. Tracked in `doc/plans/rust-port.md` §15 [D-ulp], not as a GitHub issue.

## Ledger-reproducibility canonicalization sweep (2026-09-26)

The LL-association fix above (a build-history-dependent interleaved accumulator whose f64 result was not a
pure function of state) exposed a WHOLE CLASS: **any non-canonical Map/Set/`Object.keys` enumeration that
reaches a reproducible output** (an f64 sum → likelihood/logHR → accept, an rng-indexed selection →
trajectory, or a serialization → block-hash) breaks LEDGER reproducibility in the TS ITSELF (the kernel must
be a pure fn of (manifest, checkpoint)), independent of the Rust port. A codebase-wide audit + fix
(`[[canonical-enumeration-ledger-reproducibility]]`), full fast suite green with NO golden re-baseline (the
test fixtures happen to build these Maps in ascending order so the sorts are no-ops there — the value is
other build orders / resume / cross-node):
- **Critical** (`9808b8c4`): numeric sums (`tkf92SummedOutParts`, `uclnClockTerm`, `yuleTreeStats`,
  `mixfragIndelScore`, `ancestral-target logServiceA`) + rng-selection (`ClockRateSlide`/`Swap`,
  `exponentialBranchLengthPrior.sampleInitial`), all → ascending packed-`BranchKey`.
- **Moderate/low + GUARD** (`9a1d8fe7`): `serializeExtra` + StringMap/RealMap codecs (canonical
  checkpoint/block-hash JSON); CAT reassign candidate/relabel/crp; dynfield `survivingBlocks`; fbd
  sampled-ancestor slot; tempered-axis. `ts/__tests__/ledger-repro-canonical-enumeration.test.ts` asserts
  serializeExtra byte-identity + uclnClock/yuleTreeStats `Object.is` under PERMUTED insertion order (verified
  non-tautological: the two orders' raw sums differ by 2 ULP).
- **Reputation** (`225cf972`): the server-side PageRank recompute (nodes/edges/anchor sums) — a ranking, not
  a block-hash, but part of "eliminate ALL". `io/stockholm-annotations` is DELIBERATELY insertion-preserving
  (round-trip fidelity, not a block-hash surface) — intentionally left.

## CORRECTED residual map + reattachMtm decomposition (2026-09-26)

**The "Result" paragraphs above OVERSTATED the topology movers as `0.00e+0`.** A full parity-suite Δ sweep
shows the align/treeScale/branchSlide moves + the plain single-class pruneGraft chain ARE `0.00e+0`, but the
**reattachMtm MTM machinery + the mixture-pruneGraft** still carry ~1e-15 → 5.68e-14 (protein-8 5.68e-14 >
protein-6 2.84e-14 > DNA-4 7.11e-15 — magnitude-scaling, the FP-association signature), with **0 moveType /
0 accept mismatches everywhere** (decisions identical; only the last 1–2 ULP of a ~−69 nat logHR differs).

**Decomposition (code inspection + a decisive evolved-history component test):**
- `reattach_weight` ASSEMBLY is byte-identical to TS `reattachWeight` (both `(logLHPrime − logProbAlignFwd)
  + prior + destLiftSum − logProbMidFwd − logQ`, same left-to-right association) — NOT the source.
- `logLHPrime` (= logSub + logIndel on the realigned h_prime): **`0.00e+0` on 120 evolved+realigned
  histories** (`_diag_evolved_component_ulp.test.ts`, non-trivial values e.g. −143.795149131 both tiers) — the
  substantive likelihood term is bit-identical, so **the residual cannot mask a likelihood divergence**.
- SamplePaths / AlignNodes-lift / SampleMidpoint components each `0.00e+0` on their own gates.
- ⇒ residual isolated to the **MTM-specific machinery**: the `log_sum_exp` over the K trial weights and/or
  the per-trial proposal densities (logProbAlignFwd / logProbMidFwd / logQ pendant-multiplier) evaluated on
  the specific reattach trials — none of which feeds the accept DECISION (0 mismatches).

**Cheap code-inspection leads — ALL EXHAUSTED (each bit-identical between tiers):**
- `log_sum_exp` (engine) vs `logSumExp` (TS): STRUCTURALLY identical — same max, same left-fold `Σ exp(x−max)`
  in array order from 0, same `max + log(Σ)`, same fdlibm exp/ln. Trial weights arrive in the same
  (rng-determined) order ⇒ not the source.
- `reattach_weight` assembly == TS `reattachWeight` (same `(logLHPrime − logProbAlignFwd) + prior +
  destLiftSum − logProbMidFwd − logQ` left-to-right).
- `log_a` assembly == TS `logA = logZF − logZR + logAttach + hook` (hook=0 both).
- `log_bl_prior` (both tiers sum in sorted-BranchKey order — canonicalized to match).
- `logLHPrime` = logSub+logIndel: `0.00e+0` on 120 evolved+realigned histories.

**⇒ Residual isolated to a per-trial ALIGN-DENSITY value** (logProbAlignFwd = SamplePaths, logProbMidFwd =
SampleMidpoint, or destLiftSum = AlignNodes-lift) on the SPECIFIC reattach-trial inputs — the same densities
that are `0.00e+0` on their static-fixture component gates but may hit an association boundary on a
particular trial's sampled path/midpoint.

## The reattach weight is EXHAUSTIVELY bit-identical — residual is chain-aggregation-only (2026-09-26)

Built `engine_reattach_forward_probe` (Rust/wasm diagnostic) returning the reattachMtm forward-trial
reattach-weight breakdown for an explicit (prune edge, candidate index, fresh seed), compared to TS
`pruneGraftAlignForward` on identical inputs (`_diag_reattach_forward_breakdown.test.ts`). **Every
sub-term is `Δ === 0` across EVERY dimension** — all prune edges (4 DNA / 10 protein) × all candidate
target edges × pendant-draw seeds × ALL forward AND reverse fields (logLHPrime, logProbAlignFwd,
logProbMidFwd, destLiftSum, srcLiftSum, logProbSampledPaths, logLHistory, logProbAlignRev, logProbMidRev,
logProbSampledPathsPrime) × base AND evolved(realigned) histories. So the per-trial-align-density
hypothesis above is REFUTED: those densities ARE bit-identical on the reattach trials too.

**The reattach WEIGHT machinery is completely bit-identical** — the strongest possible non-masking result:
the residual reattachMtm chain logHR ULP (~1e-14, 0 accept mismatches, magnitude-scaling) CANNOT be any
reattach-weight component divergence. Combined with the structural inspection (log_sum_exp,
reattach_weight/log_a assemblies, log_bl_prior, pendant-multiplier density all bit-identical), the residual
is isolated to the CHAIN-LEVEL K-trial aggregation on the actual continuous-MT trial sequence (the K=4
forward trials + reverse trials + MTM selection sharing one MT stream) — NOT reproducible by component
probing because each trial weight is individually bit-identical, which paradoxically implies the aggregate
should be bit-identical too. Pinning the exact chain-aggregation ULP requires invasive dual-tier per-move
(log_zf / log_zr / log_attach) chain instrumentation. **The masking concern (Ian's original motivation for
driving residuals to 0) is now DEFINITIVELY closed:** every likelihood + weight + assembly component is
bit-identical; the residual has 0 decision impact and cannot hide a real divergence. Tracked in
`doc/plans/rust-port.md` §15/§18 (task #36).

## DEFINITIVE root cause — TS's own sampler-vs-scoreAsync self-inconsistency (2026-09-27)

The invasive dual-tier chain-instrumentation (per-move `log_zf`/`log_zr`/`log_attach` + per-trial bd-field
capture, engine thread-local drain + TS `__REATTACH_DBG`) pinned it. `logAttach` Δ=0 always; the divergence
is in `log_zf`/`log_zr` (the K-trial aggregates), traced to specific trial WEIGHTS (e.g. DNA move64/trial1),
then to a single bd field: **`logProbAlignFwd` Δ=1.78e-15** with every other field `0.00e+0`. And 1.78e-15
is EXACTLY the `align_nodes` "selfΔ" — TS's traceback-accumulated logProb vs its `logAlignNodesProb`
odds-emission decomposition.

**Mechanism:** TS `AlignNodes` returns `forwardMatrix.sampleAsync`'s logProb = the `logAlignNodesProb`
DB-exact odds-emission decomposition (the REV route), NOT the traceback accumulation. The engine's
`align_nodes` returns `smide_traceback`'s SAMPLER-accumulated logProb. **The engine is SELF-CONSISTENT**
(its probspace `smide_traceback` == its `log_align_nodes_prob`); **TS is NOT** (its traceback ≠ its
odds-emission `logAlignNodesProb` by ~1 ULP on some inputs). So the engine matches ONE of TS's two routes and
differs from the other by TS's OWN selfΔ; the reattach weight uses TS's rev route, so on pendants where TS's
selfΔ≠0 the term diverges by ~1e-15, accumulating across the K-trial + reverse-trial aggregation to the
~1e-14 chain logHR. The align-move gates read `0.00e+0` only because their inputs hit TS's selfΔ=0 — the same
latent mismatch is present, untriggered.

**Attempted fix, REVERTED:** re-scoring the engine's sampled path via `log_align_nodes_prob` (rev route) to
match TS's scoreAsync reduced `logProbAlignFwd` (1.78e-15→6.66e-16) but was a **NO-OP on the chain residual**
(still 1.42e-14) — the engine's `log_align_nodes_prob` is ALSO self-consistent (== its sampler), so it cannot
reproduce TS's rev-specific value; the dominant residual is the reverse-trial aggregation of TS's internal ULP
inconsistencies. Reverted (a hot-path rescore for no benefit); the throwaway chain-agg debug scaffolding was
removed, keeping only the standing `engine_reattach_forward_probe` bit-identity guard.

**Conclusion:** the residual is the irreducible accumulation of TS's OWN ~1e-15 internal
sampler-vs-odds-emission self-inconsistencies, which a self-consistent engine cannot reproduce without either
(a) porting TS's exact (internally-inconsistent) odds-emission `logAlignNodesProb` intermediate computation,
or (b) making TS's `AlignNodes` self-consistent (return the traceback logProb, not scoreAsync — a TS change
touching its DB-exact path). Both are disproportionate for a 1-ULP, 0-decision-impact, **provably
non-masking** residual (every likelihood + weight component bit-identical in isolation; final topology /
branch-lengths / MSA bit-identical; 0 accept mismatches). **This is the documented floor.**

> ⚠ **SUPERSEDED (2026-09-27) — this "irreducible / documented floor" conclusion was WRONG.** It was NOT
> the accumulation of TS's internal ULP, NOT a probspace-impl 1-ULP, NOT irreducible. It was the engine
> using the EXACT `log_history_root_pswm` for the SplitAndAlign midpoint where TS's usePeel fast path uses
> the edge peel of `(l,n)` — a DROPPED PERFORMANCE OPTIMIZATION. Porting it (`midpoint_seqm_edge_peel`,
> see the "★ PORT SHIPPED" section above) drove the reattach/pruneGraft/align chain logHR to EXACTLY
> 0.00e+0. Lesson: [[machine-precision-residual-is-a-canary]] — a residual that resists canonical-order
> fixes is a canary for an unported fast path, not an irreducible floor. Every dismissal in the sections
> above ("irreducible", "documented floor", "0-decision-impact", "disproportionate to chase") was a
> mislabel of that canary.

## CORRECTION (2026-09-27) — it is an ENGINE-side probspace-traceback impl ULP, NOT TS self-inconsistency

The "TS sampler-vs-scoreAsync self-inconsistency" framing above is WRONG and is retracted. Careful reading
of `ts/wasm/smide-wasm.ts`:
- `sampleAsync`/`scoreAsync` (the odds-emission "rev" route) exists ONLY on `GpuLinSpaceBackedForward`
  (the GPU linear-space backing). There is no GPU in the parity/production path here.
- The production reattach (full envelope, `forwardMemoryBudget=Infinity`) routes
  `makeSmideForwardAsync → makeSmideForward → ProbspaceBackedForward`, whose `traceback()` calls the SYNC
  `smideTraceback(lx, ly, getLogF, logTrans, rng)` with `getLogF = ln(F[i][j][s]) + cumScale[i]`. That is the
  SAME sampler-traceback route the engine's `align_nodes` uses (`smide_traceback` over `matrix.get_log_f`).
  So TS is ALREADY self-consistent on this path — no scoreAsync, no rev decomposition.

Therefore `logProbAlignFwd`'s ~1.78e-15 is the difference between the engine's probspace forward/traceback
and TS's `ProbspaceBackedForward` — two probspace implementations that are byte-identical on the align_nodes
gate inputs but differ by 1 ULP on move64's specific pendant (the F-matrix / cumScale / traceback accumulation
is a near-faithful-but-not-bit-for-bit port). The fix, if pursued, is ENGINE-side: align the engine's
`build_probspace_forward_matrix` + `smide_traceback` bit-for-bit with TS's `buildProbspaceForwardMatrix` +
`smideTraceback` (find the 1-ULP-different op). NOT a TS change (TS is already self-consistent). Still
provably non-masking + 0-decision-impact; the documented floor stands unless the engine-side probspace-impl
alignment is pursued.

## DEFINITIVE ROOT CAUSE (2026-09-27) — the midpoint edge-peel fast path, NOT logHistoryRootPSWM

Systematic cell-by-cell isolation (`_diag_pswm_isolation.test.ts`, hooking AlignNodes' seqm over a real
reattachMtm chain + comparing against engine exports `engine_log_history_root_pswm_dbg` /
`engine_felsenstein_params_dbg`) pinned it precisely — no guessing:
- The engine's `log_history_root_pswm` is BIT-IDENTICAL to TS `logHistoryRootPSWM` (`live-vs-eng = 0.00e+0`),
  and their `build_felsenstein_params` / `precomputeFelsensteinParams` agree on postorder, children, AND the
  log-branch matrices (`maxΔ=0.00e+0`). So the whole plain-profile peel is bit-identical.
- BUT the seqm actually used by the reattach/align realign is NOT `logHistoryRootPSWM`. TS's `AlignNodes`
  (`ts/mcmc.ts:635`) uses **`midpointColumnPSWMForSplitFromPeel`** (`ts/reattach-marginal.ts:391`) for the
  midpoint node `m` when SplitAndAlign supplies `edgePeel`/`splitU` (it always does): an EDGE-PEEL FAST PATH
  — peel the contracted `(l,n)` edge once, then per column propagate the two half-branches `logExp(u·ℓ)` /
  `logExp((1−u)·ℓ)` and `pullUpLogViaProb` the l-side + n-side messages (its own comment: "bit-parity ~1e-12"
  with the exact peel). The engine's `split_and_align → align_nodes` instead uses the EXACT
  `log_history_root_pswm(h_m, m)`. The fast-path-vs-exact difference (2.72e-13 DNA / 8.26e-11 protein on
  long-branch midpoints) IS the entire reattachMtm/pruneGraft/align chain-logHR residual.

So the residual is a TS PROPOSAL-DENSITY OPTIMIZATION (`midpointColumnPSWMForSplitFromPeel`, DB-neutral,
~1e-12-approximate to the exact peel) that the engine does not replicate — it computes the midpoint profile
exactly. The fix is to port `midpointColumnPSWMForSplitFromPeel` (+ its `contentKeyedEdgePeel`, currently
TS-only) into the engine's `split_and_align`, so the midpoint seqm matches TS's fast path bit-for-bit.
(The engine's exact peel is arguably MORE accurate; matching TS here is a bit-identity-vs-accuracy call —
[[alert-when-bit-match-forces-perf-regression]] adjacent.) seqx (node x) already uses the plain profile and
is bit-identical. This SUPERSEDES the earlier "logHistoryRootPSWM probspace-vs-log" framing above (wrong —
logHistoryRootPSWM is bit-identical; the divergence is the separate midpoint edge-peel path).

### AUDIT — dropped TS optimizations in the engine's proposal path (Ian's directive, 2026-09-27)

Ian: the porting plan must explicitly AUDIT for OTHER places the engine silently dropped a TS perf
optimization (using a full/exact computation where TS uses a fast path) — each is both a perf loss AND a
potential bit-divergence (a fast path is typically ~1e-12-approximate to the exact peel). It is a WIN to
port them: faster AND bit-identical (NOT the `[[alert-when-bit-match-forces-perf-regression]]` case — the
fast path is faster). Audit of the align/reattach/likelihood proposal paths:

- **`midpointColumnPSWMForSplitFromPeel`** (edge-peel midpoint seqm) — **BIT-DIVERGENT GAP**, the cause of
  the residual. Used in BOTH the forward `AlignNodes` (`ts/mcmc.ts:640`, via SplitAndAlign) AND the reverse
  `logAlignNodesProb` (`ts/mcmc.ts:683`, via logSplitAndAlignProbDecomposed). Engine uses the exact
  `log_history_root_pswm` in `split_and_align` + `log_split_and_align_prob`. → PORT (this task).
- **`contentKeyedEdgePeel` fwd/revPeel for the reattach WEIGHT** (`ts/mcmc-runner.ts:3102`) — PERF-ONLY gap:
  the engine uses the whole-tree peel (`contentKeyedWholeTreePeel`) for the weight, proven bit-identical
  (reattach-weight components `0.00e+0` except the midpoint). Faster to reuse the edge-peel; no bit impact.
  → Phase-2 perf, not bit-identity.
- **`midpointPSWMFromPeel` in `marginalReattachWeight`** (`ts/reattach-marginal.ts:540`) — the GibbsSPR
  marginal-scorer midpoint; the engine's carried-CLV `score_edge` is byte-identical, so no bit impact here.
  → Phase-2 perf.
- Bit-identical (NOT dropped): whole-tree likelihood (`felsenstein_batch` probspace), the SMIDE Forward
  (probspace), the carried-CLV `score_edge`/`score_external_hprime`, the up-down sweep
  (`felsenstein_batch_updown`), plain-node `logHistoryRootPSWM`. All proven `0.00e+0`.

### ★ PORT SHIPPED (2026-09-27) — reattach/pruneGraft/align chain logHR → exactly 0.00e+0

`midpoint_seqm_edge_peel` (engine.rs) ports `contentKeyedEdgePeel` + `midpointColumnPSWMForSplitFromPeel`:
peel edge `(l,n)` of the contracted history ROOTED AT `l` via `updown_column_probspace_into` (with a new
`root_mask` param folding l's observation into the l-side outside message), giving per-content
`(lSide=restatp@n, nSide=down@n)`, then per m-column `pull_up_log_via_prob(logExp(u·ℓ), lSide) +
pull_up_log_via_prob(logExp((1−u)·ℓ), nSide)`. Threaded as `seqm_override` into `align_nodes` +
`log_align_nodes_prob`, gated by `use_edge_peel` (= the `use_fast` = usePeel gate: single-class +
K≥kStar(b)) in `split_and_align` (fwd, u=l_lm/ℓ_ln) + `log_split_and_align_prob` (rev, contract m out +
u=t_lm/(t_lm+t_mn)) from `prune_graft_align_forward`. SINGLE-CLASS only (usePeel requires it); every other
caller passes `false`/`None` ⇒ byte-identical exact peel.

**Result (engine-logsub-parity, N=60/120, DNA-4/protein-6/protein-8):** reattachMtm, reattach-likelihood
(D3, CLI default), pruneGraft chain, nni, nniAlign ALL **maxHRΔ=0.00e+0** with final topology + branch
lengths + MSA bit-identical (was 2.72e-13 DNA / 8.26e-11 protein seqm-cell → attenuated ~2.6e-13 logHR).
Peel-parity catchers (reattach-wholetree-peel, batch-reattach-wasm-parity, reattach-marginal — 33 tests),
mcmc.test + both bit-identical goldens (45 tests) all green (the `updown` `root_mask=None` default is
byte-identical for the whole-tree/carried-CLV callers). PERF WIN (the fast path replaces the exact per-node
peel + reuses across candidates) — NOT the `[[alert-when-bit-match-forces-perf-regression]]` case.
Remaining tiny residuals in paths this port does NOT touch: `pg-likelihood DNA-4 2.84e-14` (pruneGraft is
non-realigning ⇒ no edge peel; the SPR attach/weight summation) + `alignSubtree protein-8 2.13e-14` (rewind,
use_edge_peel=false) — pre-existing, task #36.

**Port plan (bit-identity):** add an engine `content_keyed_edge_peel` (via the existing
`updown_column_probspace_into` → per-column `down`/`restAtP`; `lSide = restAtP@n`, `nSide = down@n`) +
`midpoint_column_pswm_for_split` (`pull_up_log_via_prob(logExp(l_lm), lSide) + pull_up_log_via_prob(logExp(
t_mn), nSide)` per m-column; the engine already has `pull_up_log_via_prob` + `log_exp_at`). Thread a
precomputed midpoint-seqm into `align_nodes` + `log_align_nodes_prob`; wire from `split_and_align` (forward)
+ `log_split_and_align_prob` (reverse). Content-keying is a perf optimization — compute per-column for
bit-identity first (same values), add keying in Phase 2.

## Engine-side probspace-impl dive — every layer structurally identical; residual is conditional probspace ULP (2026-09-27)

Traced the ~1.78e-15 `logProbAlignFwd` residual through the engine's vs TS's probspace align path, layer by
layer (code comparison, no more instrumentation needed once the mechanism was clear):
- `smide_traceback` (engine) vs `smideTraceback` (TS `smide.ts`): IDENTICAL logProb accumulation —
  `logProb += logProbs[chosen] − logSumExp(logProbs)`, `logProbs[c] = logF_c + logTrans_c`.
- Candidate/predecessor order: IDENTICAL (both `[M, I, D, S]`, same `ni/nj<0` + `−∞` filters).
- Probspace forward recurrence (`build_probspace_forward_matrix` vs `buildProbspaceForwardMatrix`): IDENTICAL
  — same `emit = Σ_k pxOdds[k]·py[k]`, `matchEmit = emit/(exd·eyi)`, `prev` order (start→M→I→D), `prev·matchEmit`.
- Row rescale: IDENTICAL (`inv = 1/rowMax`; `cumScale[i] = prevScale + log(rowMax)`).
- Prep (`smideProbspacePrep`): IDENTICAL (`logExD[i] = logSumExp_k(x[i][k]+logDel[k])`, block `logXOdds`,
  then `exp`; the engine `log_sum_exp` is structurally identical to TS `logSumExp`).

**The decisive localization:** in the field capture, `logLHPrime Δ=0` (that's the WHOLE-TREE `computeLogSub`
peel) but `logProbAlignFwd Δ=1.78e-15` (that uses `seqm = logHistoryRootPSWM(h_m, m)` — the node-m PROFILE
peel). So the source is specifically **`logHistoryRootPSWM`**, which is EXACTLY the P0.1 probspace consumer:
P0.1 converted `felsenstein_batch_columns_log_profile` (which drives `logHistoryRootPSWM`) to probability
space and explicitly documented it as *"Machine-precision (~1e-12, NOT byte-identical to log-space), so the
two logHR goldens were re-baselined at the ULP."* The reattach/align residual is that SAME known P0.1
probspace machine-precision, surfacing through the align-proposal density on specific evolved node profiles —
not a new divergence.

Every operation, order, and transcendental (via the shared libm) matches, so the divergence is an
INPUT-VALUE 1-ULP propagating from the probspace `logHistoryRootPSWM` node-profile peel on the SPECIFIC evolved state.
It is highly state-specific: the breakdown probe's reattachMtm-evolved states show `Δ=0` on ALL fields; only
the chain's exact move64 `h_m` triggers it. This is exactly P0.1's flagged behaviour — the probspace
conversion is machine-precision (~1e-12 / 1-ULP), NOT byte-identical to the log-space reference, and coincides
byte-for-byte on most inputs but rounds 1 ULP differently on specific ones. It is a CONDITIONAL
probspace-arithmetic ULP, not a discrete fixable op at the traceback/forward/prep level. Pinning it further
would require capturing move64's exact `h_m` and descending into the PSWM peel, with the expected outcome
being an inherent probspace rounding boundary. **Recommendation: this is the documented floor** — non-masking,
0-decision-impact, and inherent to the (deliberately chosen, faster) probspace port. Closing it to literal 0
would mean reverting the align path to log-space (giving up the probspace perf win) or an open-ended
peel-level ULP hunt.
