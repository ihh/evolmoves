# BMTR realign-marginal / defer-pendant: the "matched residues not through to L" DB question

**Date:** 2026-07-08
**Scope:** correctness audit only — NO production code was changed.
**Question (Ian, verbatim):** for BMTR's realign-marginal / defer-pendant reattachment,
"unless the matched residues are present all the way through to L, that doesn't satisfy
detailed balance. So what happens then? Move rejected? Or not attempted in the first place
(this is what Ian believes is correct)? Or DB just silently violated (this would be BAD)?"

## Verdict

**NOT (c). No silent DB violation.** The code is DB-correct. It is a combination of Ian's
(a) and (b), and the two-level breakdown is:

- **Level 1 — an alignment within a candidate that "can't reach the end" (residues not
  through to L):** this can only arise under a **confining envelope** (finite `--band-width`
  or a local env-coords window). When it does, the reverse (and forward) alignment density
  is scored **−∞ (density 0)** by the envelope-membership guard in `logAlignNodesProb`
  (`ts/mcmc.ts:684-693`), applied **identically on the forward and reverse sides** (both build
  the SAME `MakeEnvelope`). ⇒ **answer (a): proposed then given a −∞/guarded weight**, which
  is DB-correct by the support-restriction lemma. Under the **default full envelope**
  (`--band-width Infinity`, and the deferred/marginal path which is *hardcoded* to
  `FullEnvelope`), the scenario **cannot arise at all** — the Forward at the corner `(Lx,Ly)`
  marginalises over every complete alignment, so there is nothing to exclude and the marginal
  is exactly normalised.

- **Level 2 — a whole candidate branch that is infeasible / zero-probability**
  (`NoTracebackPathError`, invalid `h_prime`, or a non-finite weight): the candidate is
  **enumerated (proposed) into the trial set but assigned `logW = −Infinity`** (zero weight).
  It contributes nothing to `logZF = logSumExp(logWs)` and can never be selected
  (`k* ∝ W`). The reverse reference set uses the **same** weight function with the **same**
  `−Infinity` handling, and the home stratum is always included (`homeIdx < 0 ⇒ reject`).
  ⇒ **answer (a), symmetric ⇒ DB-preserving.** A zero-weight enumerated trial is
  mathematically equivalent to Ian's (b) "not attempted," provided the zero-weighting is
  symmetric — which it is.

So Ian's expected answer (b) "not attempted in the first place" is realised in the code as
**(a) "enumerated then −∞-weighted, symmetrically forward and reverse"** — the DB-correct
equivalent. There is **no path where an out-of-envelope / can't-reach-L configuration is
silently kept with a mis-normalised weight** in the acceptance.

## Evidence (file:line)

### The realign-marginal weight uses a FULL envelope (Level 1 cannot arise on the marginal path)
- `ts/reattach-marginal.ts:232` and `:304` — the pendant marginal Forward is built with
  `FullEnvelope(seqm.length, seqx.length, nStates)`, tagged `[[no-band-for-hard-alignments]]`.
  `getLogForward()` reads the corner cell `(Lx, Ly)` = the exact sum over all alignments that
  consume both full sequences. There is no band and no local window ⇒ no confinement ⇒ every
  alignment "reaches L" ⇒ the marginal is complete and exactly normalised.
- This is the weight that enters the BMTR MTM acceptance for the deferred-pendant path
  (`deferPendant:true`): `ts/mcmc-runner.ts:2515-2519` (forward `tgtFwd`, reverse `tgtHome`
  both via `deferredReattachWeightFromSplit` → `batchedDeferredWeights` → `FullEnvelope`),
  and the batched block `:2684-2694` (forward `tgts`/`homeDw`) with the reverse reference set
  `:2748-2765` also routing through `reattachWeight`→deferred (FullEnvelope). Symmetric.

### The envelope-membership guard (the DB firewall when a confining envelope IS used)
- `ts/mcmc.ts:673-694` — `logAlignNodesProb` documents Ian's exact hazard and its fix:
  > for a matched-reverse path that exits a *confining* envelope (local env-coords OR finite
  > band) [the bare formula] instead returns weight > Z_box (a positive, over-stated
  > log-density — probability > 1), breaking detailed balance. Returning −∞ (density 0)
  > makes the whole-matrix scorer meet the spec… No-op for the full envelope.
  The guard: `if (envcoords !== null || K !== Infinity) { … if (!Venv.visits(gx,gy,st)) return -Infinity; }`.
- The sampled-pendant realign path (`pruneGraftAlignForward`, `ts/mcmc.ts:2489-2501`) routes
  **both** its forward `SplitAndAlign` and its reverse `logSplitAndAlignProbDecomposed`
  (→ `logAlignNodesProb`, `ts/mcmc.ts:1990`) through this ONE guard, with `envcoords = null`
  (line `2485`) and the runner's `bandWidth`. Same `MakeEnvelope` construction ⇒ the guard
  fires symmetrically on forward and reverse.

### Candidate enumeration is purely topological (no asymmetric feasibility pre-filter)
- `ts/mcmc-runner.ts:174-198` — `enumerateAttachmentCandidates` enumerates all non-`j`,
  reachable-side branches. It applies **no** alignment/envelope/likelihood feasibility filter;
  trial-set membership is a deterministic function of the tree topology, identical rules on
  the forward tree (`history.tree`) and the reverse tree (`hPrime.tree`). Feasibility is
  handled downstream by the weight (`−Infinity`), never by dropping a candidate from the
  enumeration on one side only.
- The reach filter (`bmtrReach`) and the Extension-I `candidateFilter` are the only
  set-restrictions, and both are documented + implemented to fire identically forward and
  reverse (`ts/mcmc-runner.ts:2957-2959`, and the reverse filter at `:2844-2855`). They are
  the support-restriction lemma of `\secref{pluggableattach}` — orthogonal to the
  residues-through-to-L question.

### Finiteness guards feeding the acceptance (symmetric)
- `ts/mcmc-runner.ts:2505` (`NoTracebackPathError ⇒ logW = logWHome = −Infinity`),
  `:2508` (`!bd.valid || !isValidHistory ⇒ −Infinity`),
  `:2529-2530` (`Number.isFinite(w) ? w : −Infinity`), applied to BOTH `logW` and `logWHome`.
- Batched block: `:2680` (catch `NoTracebackPathError`, `bd=null`), `:2691` (missing target
  ⇒ `−Infinity`), `:2705` (`!Number.isFinite(logZF) ⇒ reject`), `:2767`
  (`!Number.isFinite(logZR) ⇒ reject`). All identical machinery on the reverse reference set.

## Spec cross-check
- `doc/tex/batch-reattach.tex` `\secref{batchweight}` / `\eqnref{batchaccept}`:
  `A = min(1, Σ_k W_k / Σ_k W̃_k)` with all `N` marginal Forwards evaluated at each candidate
  midpoint; "Detailed balance is inherited verbatim from `\algoref{prunegraftalign}`… never
  the augmented-target weight… or the acceptance." `\secref{deferredpendant}`: the pendant
  marginal is the Forward `Σ_{φ_mx} Pr(φ_mx)` and "select k* … sample the concrete φ_mx for
  the selected candidate alone, with no change to the weight or the acceptance." The spec does
  **not** call out the confining-envelope support restriction explicitly — it is a
  code-level DB obligation carried by the shared `logAlignNodesProb` guard.

## Test coverage — where Ian's scenario is (and isn't) directly exercised

**Directly covered:**
- `ts/__tests__/alignnodesprob-envelope-guard.test.ts` (#229) is *exactly* Ian's scenario.
  It drives a real chain under a **confining envelope** and checks the model-free invariant
  that no forward/reverse alignment log-density may exceed 0. **Pre-fix ~4-8% of reverse
  densities were POSITIVE (probability > 1) — that WAS a live (c) DB break; it is now fixed to
  the −∞ guard.** It covers BOTH a finite band (`bandWidth: 3`) AND a local envelope, and its
  docstring notes "one guard in `logAlignNodesProb` covers all of them… the PGA/PG/reattachMTM
  path." So the mechanism that answers Ian's question is regression-pinned — via the shared
  `logAlignNodesProb`, though the driving move there is `alignSubtree`, not BMTR.

**Coverage gaps (flagged — not correctness holes, but worth closing):**
1. **The BMTR DB gates run only at `bandWidth = Infinity`.** `_stat_db_batch_reattach.test.ts`
   and `_stat_db_batch_reattach_dated.test.ts` call `batchReattachMTM(…, Infinity, …)`, and
   `_stat_db_deferred_reattach.test.ts` likewise (`…, Infinity, …`). So **no BMTR/reattachMTM
   DB gate exercises a finite band** — i.e. the envelope-guard's forward/reverse symmetry is
   never independently flux-validated *through the BMTR reverse-reference-set code path*. It is
   validated through the shared `logAlignNodesProb` guard (which BMTR reuses verbatim) + the
   AlignSubtree chain in `alignnodesprob-envelope-guard.test.ts`. Low risk (shared code), but a
   BMTR gate at `bandWidth = 3` (or a local envelope) would close it directly.

2. **Deferred-pendant scoring-vs-sampling envelope mismatch (a named consistency caveat, only
   under a NON-default finite band).** The deferred path SCORES candidates with a
   **`FullEnvelope`** marginal (`ts/reattach-marginal.ts:232/304`), but the winner's *actual*
   pendant alignment is then drawn by `sampleDeferredWinnerPendant`
   (`ts/mcmc.ts:2617-2628`) through `AlignNodes(…, bandWidth, envcoords_mx, …)` using the
   runner's `bandWidth` (envcoords is `null` there — line `2625`). If a user sets a finite
   `--band-width` **and** `--bmtr-defer-pendant`, the selection weight (full marginal) and the
   instantiated pendant (banded conditional) use **different** envelopes.
   - This does **NOT** break the MTM topology acceptance: the acceptance `logZF − logZR` is
     computed entirely from the FullEnvelope marginal, symmetric forward/reverse. The winner's
     pendant draw is an outside-the-acceptance Rao-Blackwell / conditional refresh
     (`\secref{deferredpendant}` "with no change to the weight or the acceptance").
   - It is the standard banded-realign approximation on the pendant refresh, **exact at the
     default `--band-width Infinity`** (where scoring and sampling envelopes coincide). It is a
     scoring-vs-sampling envelope inconsistency, **not** an asymmetric-weight DB violation, so
     it is (c)-adjacent only in the loose sense that the composed (topology, pendant-alignment)
     law would inherit the ordinary banded-realign support restriction on the pendant.
   - **Recommendation (no code changed here):** either (i) document that `--bmtr-defer-pendant`
     assumes `--band-width Infinity` for the pendant refresh, or (ii) make
     `sampleDeferredWinnerPendant` use a `FullEnvelope` (matching the scoring), or (iii) band
     the deferred scoring to match. Cheapest correct option is (ii); the deferred marginal is
     already full, so the winner's pendant should be drawn full to stay consistent with the
     weight that selected it.

## Bottom line
The realign-marginal / defer-pendant reattachment does **not** silently violate detailed
balance. Configurations where "matched residues don't span to L" either (a) cannot arise
because the marginal Forward uses a full envelope and reads the corner cell (the default and
the entire deferred/marginal path), or (b)/(a) are handled by a **symmetric −∞ envelope-guard**
(`logAlignNodesProb`, mcmc.ts:684-693) when a confining band/window is deliberately enabled,
and infeasible whole candidates are enumerated-then-zero-weighted symmetrically on both sides.
Ian's expected answer (b) is the operative outcome, implemented as a symmetric (a). The one
item worth acting on is the deferred-pendant scoring(full)-vs-sampling(band) envelope mismatch
under a non-default finite band (caveat #2 above) and the absence of a finite-band BMTR DB gate
(caveat #1).
