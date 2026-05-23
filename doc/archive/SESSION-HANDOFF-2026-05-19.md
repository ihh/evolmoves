# Session handoff — AlignSubtree H-R debugging + envelope refactor proposal

**Status as of 2026-05-19.** Reading this when you return.

## 1. How we got here

### Bugs fixed earlier this session (committed to main)

In rough chronological order:

1. **`\statepath` ambiguity in `\alignsubtreerewind`** (commit `d102d5d`).
   LaTeX assigned `\statepath \gets \statepath_{mx}` each iteration —
   so `\statepath` was a single (m,x) path, but `\sampledpathsprob` at
   line 2694 iterated over multiple branches.  Approved your
   clarification: `\statepath` accumulates as a multi-branch path set
   (`\cup`).  TS had to be patched correspondingly:
   - `AlignSubtreeRewindSplits` now returns a `BranchPaths`
     (`postRebuildPaths`) accumulated over rewind iterations.
   - `AlignSubtree`'s H-R uses `postRebuildPaths` (not `sampledPaths`
     = ψ) for the reverse Q-density, and **subtracts** the forward
     Q-density `logProbSampledPathsFwd` that was previously discarded
     with `_` prefix.

   Result: median bias dropped from ~−1.78 nats to a much smaller
   residual on the SBC/oracle tests.  Empirical evidence that the
   pre-fix logHR put positive (impossible) values in
   `logP(ψ|h_prime)` 53% of the time.

2. **Tempering / replica-MCMC machinery removed** (commit `d102d5d`).
   Per your directive after testing showed tempering as I'd
   implemented it didn't help.  Files removed: `ts/replica-mcmc.ts`
   and several diagnostic test files.  `temperature` field stripped
   from `TKF92Params` and helpers.  ~700 lines of churn deleted.
   Reference impl is now clean of tempering.

3. **AlignSubtree degenerate-case (|sibs|=0) guidepair** (commit
   `7a6db15`, Discrepancy 2).  TS rewind passed `a_mx` (original
   peel-stored alignment) as guidepair to `logAlignNodesProb`; LaTeX
   `\alignsubtreerewind` line 2752 prescribes
   `\statepathtopairalign(\statepath_{mx})` (alignment from the
   freshly-sampled path).  TS now uses
   `StatePathToPairAlign(jointHMM_mx, phi_mx)`.

4. **`\samplemidpointpathprob` LaTeX fix** (commit `7a6db15`).  You
   proposed removing the spurious σ derivation from
   `\pairwise_{lm} \compose \pairwise_{mn}` (which encoded an
   arbitrary I/D ordering not specified by the match-pair coords) and
   replacing the body with the equivalent path-form.  Applied per
   your instruction.

5. **LaTeX typo `\ell_{lm} \gets \branch_{\canonical{ln}}`** (commit
   pending — this commit).  Should be `\canonical{lm}`.  Fixed per
   your approval.

6. **Anchor-set discussion paragraph in LaTeX (line 1747-1750).**
   Your local edit — preserved as-is in commit `7a6db15`.  Not mine.

### Bugs identified but NOT fixed (awaiting decision)

1. **Discrepancy 1: `BuildMSA(history_prime)` vs
   `BuildMSA(history'')`.**  TS rewind passes the pre-step state's
   MSA; LaTeX `\alignsubtreerewind` line 2747 prescribes the
   post-step state's MSA (= `h_mx`).  Empirically confirmed to NOT
   cause the residual bias on the test fixture.  Still a real
   LaTeX-vs-TS discrepancy.  Flagged for your decision.

2. **The 0.227-nat residual bias in `rewindLogHR`** is the main
   unresolved issue.  See §5 below.

### Test status

**Production suite** (`npx jest`, excluding `_`-prefix diagnostics):
- **419 passed, 1 skipped, 0 failed.**
- The skipped test is `sbc.test.ts` — the full SBC test for the
  4-leaf AlignSubtree-only chain.  It's `describe.skip`'d because
  the AlignSubtree kernel has a residual bias on spread posteriors
  that makes SBC fail.  See `_mcmc_vs_oracle.test.ts` for the
  detailed measurement.

**Diagnostic suite** (`_`-prefix files; live under `ts/__tests__/`,
they DO run in `npx jest` but assert weakly so they pass — they
exist primarily for their console output):

| Test | Purpose | Runtime |
|---|---|---|
| `_alignsubtree_hr_consistency.test.ts` | Pins kernel `logHR == LaTeX-spec formula` to 1e-9.  Run after any AlignSubtree edit. | ~15 s |
| `_breakdown_diagnostic.test.ts` | Per-component logHR breakdown (rewind vs outer Q-density vs target ratio) for cross-cell transitions on 01v10v1 fixture.  Localizes bias to `rewindLogHR`. | ~8 min |
| `_db_diagnostic.test.ts` | Empirical detailed-balance tally per transition on 01v10v1 fixture. | ~7 min |
| `_mcmc_vs_oracle.test.ts` | MCMC chain's empirical marginal vs Rust phylo-HMM exact posterior.  Currently shows TV=0.15 on 01v10v1 (residual bias). | ~10 min |
| `_involution_check.test.ts` | Sanity check: forward+reverse logHR sums to 0 on a round-trip within the same scalar manifold.  Confirmed = 0.0000 on a symmetric fixture. | ~2 min |
| `_kernel_q_density_check.test.ts` | NEW.  Three measurements: (1) empirical Q_kernel(h'|h) vs claimed; (2) SamplePaths empirical vs analytic Gibbs (paths sampler); (3) SampleMidpoint empirical vs `logSampledMidpointPathProb`. | ~10 min |

**Other tests of interest:**
- `oracle-stationarity.test.ts` (in production suite, passes): uses
  the EXACT alignment sampler (not MCMC) to verify against Rust
  oracle.  Confirms underlying probability calculations are correct
  (the bias must come from the MCMC composition, not the
  per-branch densities).

**To run after any production code change:**
- `npx jest` (full suite — confirms no regressions)
- `npx jest ts/__tests__/_alignsubtree_hr_consistency.test.ts` (1e-9
  regression check)
- `npx jest ts/__tests__/_mcmc_vs_oracle.test.ts` (does the bias
  change?)

### Investigation log files (existing)

- `doc/plans/alignsubtree-residual-bias.md` — full investigation log
  for the residual 0.227-nat bias.  Includes the σ-mismatch
  hypothesis.
- `doc/agent-debugging-guide.md` — your standing methodology for
  agents debugging probability bugs.  Codifies the "don't churn
  production code" rule.

## 2. Why I proposed the envelope refactor

While tracing the bias, I claimed the guidepair was the cause; you
correctly pushed back, and empirically I confirmed it's NOT
(bit-identical bias with `bandWidth = Infinity`).

But the analysis surfaced a real structural concern: **the alignment
envelope IS auxiliary-dependent in general** (even though it's not
the cause of the current observed bias).  Specifically:

- `MakePairGuide` reads `history.pairwise(m, k)` — the (m, k)
  pairwise alignment in the input history.
- In the forward direction (`SplitAndAlign` at `ts/mcmc.ts:925`),
  this `history` is `h_m`, the freshly-built post-midpoint state
  whose (m, k) alignment depends on the just-sampled paths.
- In the reverse direction (`logSplitAndAlignProb` at
  `ts/mcmc.ts:974`), this is `history_0`, the pre-peel forward
  state whose (m, k) alignment depends on the originally-sampled
  ψ paths.

So forward and reverse construct **different guidepairs** from
**different sampled paths**.  The downstream envelope (banded or
local) inherits this auxiliary-dependence.  An agent's analysis
(see `_kernel_q_density_check` task) concluded:

> "The envelope is a hard support constraint, not a sampled
> auxiliary.  Forward and reverse normalise their proposal over
> DIFFERENT supports.  Partition functions Z_fwd and Z_rev differ,
> and the Q-ratio doesn't telescope into a closed form that cancels
> with target ratios."

The proposal-density (Q) framework requires the envelope to be EITHER
(i) deterministic in both directions, OR (ii) sampled as an explicit
auxiliary with its own proposal density included in the H-R.  The
current `\proposeEnvCoords` machinery does (ii) for `\envcoords`, but
NOT for the guidepair-derived band center.

You said: "is it possible to make the envelopes NOT depend on the
auxiliaries — leaf-to-leaf alignments are the things to use."  Hence
the refactor proposal.

**Important caveat: this refactor does NOT fix the observed 0.227-nat
bias.**  The bias is in `rewindLogHR` composition (likely the
σ-mismatch issue, see `_kernel_q_density_check` writeup in
conversation history).  The envelope refactor is a separate structural
fix to a separate correctness concern that the K=∞ workaround
currently masks but doesn't formally address.

## 3. How I planned to do it

High-level: precompute (m, x) envelopes at the top of `\alignsubtree`
from leaf-leaf alignments in the guide MSA (deterministic from
source).  Pass them down through `\alignsubtreerewind`,
`\splitandalign`, `\splitandalignprob`, `\alignnodes`,
`\alignnodesprob`.

Specifically:

1. **Add envelope precomputation at the top of `\alignsubtree`.**
   After `\guidemsa \gets \buildmsa(\history)` and the envcoords
   sampling block, add a loop over each leaf x ∈ leafset' that
   computes an envelope basis from the leaf-leaf alignment
   `\getpair_{yx}(\guidemsa)` where `y = \anchorleaf(x, \tree')`.

2. **Define a new helper `\anchorleaf(x, \tree')`** that picks the
   subtree-closest other leaf y to x (the leaf that shares the most
   recent ancestor with x in `\tree'`, with branch-length tie-break).

3. **Modify `\alignsubtreerewind` signature** to take `\envelopes`
   (a per-leaf dict) instead of `\guidemsa`.

4. **Modify `\splitandalign` and `\splitandalignprob`** to take a
   precomputed `\guidepair` (= `\envelopes_x` from above) instead of
   `\guidemsa`.  Remove the internal `\makepairguide` call.

5. **Modify `\alignnodes` and `\alignnodesprob`** to take the
   precomputed envelope directly (skipping `\makepairguide`).

6. **Remove `\makepairguide`** from the LaTeX entirely — its sole
   purpose was to derive the guidepair from auxiliary-dependent
   history data, which the refactor eliminates.

## 4. Complications I encountered while planning

Three substantive issues I flagged in conversation, awaiting your
decision:

### Complication A: coordinate-space mismatch

The (m, x) DP runs over an (Lm, Lx) grid.  Lm is the freshly-sampled
midpoint sequence length — **still auxiliary-dependent**, even with
the precomputed envelope.  The leaf-leaf alignment α^(yx) is over
(Ly, Lx), not (Lm, Lx).

Two ways to resolve:

- **(a) Approximation:** Treat α^(yx) as the band center directly,
  as if "m ≈ y for envelope purposes."  Simple, but the band's
  alignment to actual (m, x) coordinates is fuzzy.  For K wide
  enough (or K = ∞), structurally equivalent to FullEnvelope.

- **(b) Rigorous projection:** Define a precise mapping from
  (y, x) coordinates to (m, x) coordinates using the tree topology
  (e.g., m's position interpolates between l and y given branch
  lengths).  More principled, but requires careful definition.

I leaned (a) for simplicity but flagged this for your decision.

### Complication B: API change — envelope object vs (guidepair, K, envcoords)

Currently `\alignnodes` and `\makeenvelope` take `(\guidepair, K,
\envcoords)` and build the envelope internally.  With precomputed
envelopes, the cleanest API would pass an already-constructed
envelope OBJECT.  That's a bigger surgery: `\makeenvelope` gets
called at the TOP, not inside the per-step routines.

This is a bigger LaTeX restructuring — several algorithm signatures
change.  But it's cleaner than passing a "raw guidepair" that
behaves differently from before.

### Complication C: `\envcoords` (local envelope) projection

The current `\makepairguide` projects `\envcoords` (MSA-coordinate
envelope) into pairwise (m, x) coordinates using
`\alignedpos_{km}(\envcoords, \msa)` — where `\msa = \buildmsa(\history)`.
This depends on the history's MSA, which is auxiliary-dependent.

If we precompute the (m, x) `\envcoords^{(mx)}` at the top of
`\alignsubtree`, we need an alternative projection — likely via
leaf-leaf alignments in the source `\guidemsa`.  But the original
`\envcoords` is in column-coords of the source MSA, which doesn't
have m yet.  Possible workarounds:

- Project `\envcoords` to (y, x) leaf-leaf-pairwise coordinates,
  then use those as the local envelope basis.
- Skip local envcoords entirely in the refactor (treat as a
  global-only kernel).

This piece I left under-specified in the proposal, awaiting your
direction.

## 5. What I want you to review / decide

In rough priority order:

1. **Is this refactor the right next step at all?** It's a structural
   cleanup for a real correctness concern, but it does NOT fix the
   observed 0.227-nat residual bias.  The bias is in `rewindLogHR`
   composition (σ-mismatch).  Should we:
   - (i) Do the envelope refactor FIRST (clean structural fix), then
     tackle the bias separately?
   - (ii) Tackle the bias FIRST and revisit the envelope refactor
     after?
   - (iii) Do both in parallel via separate threads?

2. **Resolution for Complication A** (approximation vs rigorous
   projection from (y, x) to (m, x) coords)?

3. **Resolution for Complication B** (API change — envelope object
   vs raw guidepair).  How comfortable are you with the surgery on
   `\alignnodes`, `\splitandalign`, `\splitandalignprob`,
   `\alignnodesprob`?

4. **Resolution for Complication C** (local `\envcoords`
   projection).  Is global-only-envelope acceptable?  Or do you
   want me to design the leaf-leaf-based local-envelope projection?

5. **`\anchorleaf` definition** — is "closest leaf in `\leafset'`
   by tree path, branch-length tie-break" the right choice?
   Alternatives: leaf with shortest direct path; leaf at the same
   level in the tree; etc.

6. **The σ-mismatch hypothesis for the actual 0.227 nat bias** is
   still unresolved.  See `doc/plans/alignsubtree-residual-bias.md`
   §"Deep-dive root cause analysis" and the `_kernel_q_density_check`
   agent writeup.  The hypothesis: in `\samplemidpointpathprob`, the
   reverse-direction density is evaluated at the FORWARD direction's
   σ (path-derived from ψ-composed-path), not at what would be the
   reverse direction's natural σ (path-derived from
   freshly-sampled-composed-path).  Two independent kernel-internal
   estimates of `log Q(h|h') / log Q(h'|h)` differ by ~0.18 nats.
   This needs its own dedicated investigation thread — please flag
   if you'd like that prioritized.

## Reminder about your standing rules

(Saved in memory + at `doc/agent-debugging-guide.md`):

- LaTeX is primal.  Ask before editing.
- Don't churn production code on speculation.
- Verify hypotheses theoretically + via oracles before patching.
- Write test code under `ts/__tests__/_*.test.ts`, not production
  code changes, during investigation.
