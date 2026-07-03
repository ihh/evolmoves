# LaTeX-amendment proposal — learned additive residual on the attachment policy, `\secref{pluggableattach}`

**Status:** APPLIED to the NN-kernel appendix under the **Amendment Waiver** (Ian, 2026-07-02;
`[[amendment-waiver]]`), approval-taken-as-read pending Ian's end-of-program LaTeX read. The residual
spec lives in the NEW quarantined appendix **`doc/tex/nn-kernel.tex`** (`\seclabel{nnresidual}`,
`\input` by `main.tex`), which REFERENCES `\secref{pluggableattach}` rather than editing it — the
main-body section is UNCHANGED, honouring the waiver's "no core-DP / no main-body edits" condition.
This markdown remains the design record; the appendix is the live spec.

> **Original framing (superseded by the waiver):** this was drafted as a MAIN-BODY amendment to
> `\secref{pluggableattach}` requiring explicit per-change approval. The waiver reroutes it to the
> appendix (like the substitution / phylodynamics exemptions), so §1 below describes the appendix
> placement actually used; the §2 paragraph text was adapted (not inserted verbatim into the main body)
> as the "It generalises the support filter" + "Invariance…" + "canonical-history invariance" paragraphs
> of `\secref{nnresidual}`.

**Why now (spec-first).** EvolPlans-execution-plan §0D open decision (11) and `nn-kernel-kickoff.md`
both call for this amendment to be *proposed before landing the neural attachment net*. The 0D
groundwork is already shipped always-off (the `attachmentPolicy.candidateScorer` seam in
`ts/priors.ts`, the canonical featurizer `ts/nn-features.ts`, the bit-identical gate
`candidate-scorer-bit-identical.test.ts`, the invariance gate `nn-features-invariance.test.ts`). The
CLI trajectory-logging flag (`--nn-log-trajectories`, this session) begins banking training data. This
amendment writes the seam's contract into the definitive spec so the net (P1/P2) wires to an
already-specified interface, not a code-first one.

## 1. Insertion point

In `doc/tex/main.tex`, subsection `\subsubsection{Pluggable and support-restricted policies}`
(`\seclabel{pluggableattach}`, currently lines ~3599–3636). The section already contains two
paragraphs:

- **`\paragraph{Arbitrary weights affect mixing, not correctness.}`** — which already proves
  $\targetdistribution$-invariance for *any* strictly-positive candidate weight, and already names
  "the output of a learned network" as an admissible weight.
- **`\paragraph{Support restriction preserves detailed balance.}`** — the `candidateFilter`'s
  `{feasible, infeasible}` indicator, applied identically forward and reverse.

The amendment INSERTS one new `\paragraph` **immediately after the "Support restriction" paragraph**
(i.e. after the current line 3636, before `\subsubsection{Slice sampling ...}`). It changes no
existing text; it is a pure addition that ties the two existing paragraphs together (the learned
residual is the real-valued generalisation of the filter's `{0,−∞}` log-mask, DB by the
arbitrary-weights lemma) and states the ONE new obligation the learned piece owes: canonical-history
invariance of the featuriser.

## 2. New paragraph text (house style, verbatim to insert)

```latex
\paragraph{A learned additive residual generalises the support filter.}
The support indicator of the previous paragraph is the special case of an {\em additive log-weight}.
Write each candidate's selection weight as
\[
  \proposal_{\rm att}(c\mid\history)
   = \exp\!\big(\beta\log L_{\rm sub}(\history_c) + f_\theta(c\mid\history)\big),
\]
a real-valued residual $f_\theta$ added to the log of the data-informed weight of
\secref{pluggableattach}.  The feasibility filter is then the two-valued case
$f_\theta\in\{0,-\infty\}$ (feasible / infeasible), and a learned network supplies a general
real-valued $f_\theta$.  By the arbitrary-weights argument above, $\targetdistribution$ is invariant
for {\em any} such $f_\theta$: the residual enters the acceptance (\eqnref{pgamtmweight}) only through
the exactly-computed ratio of forward and reverse selection normalisers, into which it is folded
{\em identically} on both sides.  At $f_\theta\equiv 0$ the policy is the base likelihood-weighted
policy unchanged, so a learned scorer at worst recovers --- and never corrupts --- the hand-designed
proposal.  The one obligation the residual owes is that $f_\theta(c\mid\history)$ be a {\em
deterministic function of the canonical history}: invariant under the arbitrary child ordering at each
internal node and under a consistent relabelling of the leaves, so that the forward selection
$\proposal_{\rm att}(c\mid\history)$ and the reverse $\proposal_{\rm att}(c'\mid\history')$ assign the
{\em same} weight to the corresponding candidate.  Were the featurisation non-canonical, the forward
and reverse normalisers would be computed from different feature vectors and the selection ratio ---
hence the acceptance --- would be silently wrong.  This canonical-invariance is the sole correctness
requirement on the learned piece: the per-state flux/reversibility diagnostics are blind to a
miscalibrated selection weight (it perturbs the proposal density, not the per-state detailed-balance
flux), so invariance must be established directly, not inferred from a passing flux test.
```

## 3. `refs.bib`

**No new citations.** This amendment is a within-project generalisation of the existing pluggable-policy
seam (the additive-residual form of an already-specified arbitrary-weight policy); it introduces no new
external algorithm. The RL training method that *produces* $f_\theta$ (REINFORCE on a windowed-MSD
reward with a sibling-LOO/RLOO baseline) carries its own external citations, which will accompany the
training-side spec when the net lands (P2) — deliberately deferred here so this amendment stays scoped
to the correctness-bearing seam contract, not the (correctness-irrelevant) trainer.

## 4. Why this is necessary (not merely nice-to-have)

1. **It records the load-bearing invariant.** The "arbitrary weights" paragraph proves invariance
   *assuming the weight is a well-defined function of the state*. For a weight read from a **featurised**
   candidate, "well-defined function of the state" is exactly the canonical-invariance obligation — and
   that obligation is NOT self-evident (node ids, child order, and leaf labels are all present in the
   in-memory history but must not leak into the weight). The amendment makes the spec state the
   requirement the code's sole correctness gate (`nn-features-invariance.test.ts`) enforces.
2. **It closes the "silent DB break" gap in writing.** The project's flux/DB diagnostics cannot catch a
   non-canonical scorer (memory `flux-db-blind-to-selection-potential`). The spec should say so, so a
   future implementer does not mistake a passing flux test for licence to feed a non-canonical feature.
3. **It unifies the two existing paragraphs.** The filter (`{0,−∞}`) and the learned residual (real
   $f_\theta$) are one mechanism at two resolutions; the spec currently states only the endpoints.

## 5. TypeScript / tests / docs already consistent with this text (no code change required)

The code was written to this contract (0D groundwork); the amendment documents the shipped seam, it
does not request a code change:

- **`ts/priors.ts`** — `AttachScorerCtx` + `attachmentPolicy.candidateScorer?: (ctx) => Real`, with the
  doc-comment "CORRECTNESS OBLIGATION: `candidateScorer` must be a deterministic function of the
  CANONICAL history … the featurizer invariance test is the sole correctness gate; flux DB is blind to
  selection-weight bugs." (Matches §2 verbatim in intent.)
- **`ts/mcmc-runner.ts`** — `likelihoodWeightedAttachmentProposal(params, beta, candidateScorers)` folds
  `withResidual(base, …) = base + Σ f_θ` into BOTH the forward `sample` normaliser and the reverse
  `logHRContribution` normaliser (the "identically on both sides" clause).
- **`ts/nn-features.ts`** — `extractCandidateFeatures` returns only order-free branch lengths, leaf
  counts, and the β-less `sSubst`; `FEATURE_SCHEMA_VERSION = 1` frozen.
- **Gates** — `candidate-scorer-bit-identical.test.ts` (the `f_θ ≡ 0` bit-identical clause) and
  `nn-features-invariance.test.ts` (the canonical-invariance obligation).

## 6. Post-approval checklist

1. Apply the §2 paragraph to `doc/tex/main.tex` after `\secref{pluggableattach}`'s support-restriction
   paragraph; rebuild (`cd doc/tex && make`) with zero new warnings.
2. Add the LaTeX↔TS cross-reference row (CLAUDE.md) mapping `\secref{pluggableattach}` additive residual
   → `attachmentPolicy.candidateScorer` / `likelihoodWeightedAttachmentProposal`.
3. Move this proposal to `doc/archive/proposals/` on approval (per the doc-hierarchy discipline).
