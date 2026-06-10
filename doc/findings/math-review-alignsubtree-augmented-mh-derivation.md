# Math review: augmented-MH Hastings ratio for `\alignsubtree` (realign-subtree)

_2026-06-09. Independent, first-principles mathematical review of
`doc/findings/alignsubtree-augmented-mh-derivation.md` (the "target")._
_Reviewer mandate: find mathematical errors. Read-only; no reviewed file was
edited. Spec of record: `doc/tex/main.tex`._

Verification sources actually read:
- LaTeX algorithm bodies: `\samplepaths`/`\sampledpathsprob` (main.tex 2859–2899),
  `\samplemidpoint`/`\samplemidpointpathprob` (2903–2945), `\alignnodes`/
  `\alignnodesprob` (3066–3109), `\splitandalign`/`\splitandalignprob`
  (3153–3185), `\samplesubtree` (2799–2827), `\alignsubtree` (3311–3338),
  `\alignsubtreerecord` (3362–3389), `\alignsubtreerewind` (3391–3417), and the
  augmented-MH / matched-reverse / σ-invariance prose (3206–3309).
- TS grounding: `ts/mcmc.ts` `SampleSubtree` (25), `SamplePaths` (296),
  `logSampledPathsProb` (339), `SampleMidpoint` (390), `logSampledMidpointPathProb`
  (496), `SplitAndAlign` (1519), `logSplitAndAlignProb`/`…Decomposed` (1539/1553),
  `rewindIterStd` (1566), `rewindIterDeg` (1596), `AlignSubtreeRewindSplits`
  (1630), `AlignSubtree` (1749), `AlignSubtreeRecordSplits` (1264);
  `ts/tree.ts` `SubtreeBranches` (336).
- Empirical corroboration (assertions, not just prints):
  `ts/__tests__/_stat_alignsubtree_mh_vs_exact.test.ts` (AS-only chain vs exact
  oracle posterior, `TV<0.10`, `maxDev<0.03`),
  `_stat_alignsubtree_db_visit_ratio.test.ts` (visit ratios vs target ratios,
  zero violations), `_stat_alignsubtree_hr_consistency.test.ts` (kernel = LaTeX
  formula to 1e-9).
- Cross-check: the sister review
  `doc/findings/math-review-spra-augmented-mh-verification-target.md`;
  `doc/findings/math-review-alignbranch-hr-v2.md` (independent single-branch
  reduction).

---

## Summary

The target document's **central conclusion is CORRECT**: `\alignsubtree`'s
augmented-MH Hastings ratio (★) is the right object, its reduction to (A)/(B) is
algebraically sound, the per-iteration density identifications in §2 are exact,
conditions (A)/(B) genuinely hold, and there is **no analogue of the PGA
single-branch-lift omission** — because `\samplepaths` (line 3320) and
`\sampledpathsprob` (line 3331) range over the **same** `\tree'`, so every branch
lift is covered on both sides (in PGA the forward and reverse `\samplepaths`
trees differ, which is exactly why two lifts were dropped there). I reproduced
the involution, the reduction, and the per-iteration bookkeeping from scratch,
and the conclusion is independently corroborated by an AlignSubtree-only chain
converging to the exact alignment posterior (`mh_vs_exact`) and by the visit-ratio
DB test.

However, the target contains **one real ERROR** and **two imprecisions** in its
§4 justification (not in its conclusion):

- **ERROR (§4, ¶"(1)").** The claimed precondition "`\tree'` is a proper binary
  subtree, i.e. no degree-2 `\nodeset'` internal nodes — which `\samplesubtree`
  produces" is **false**. `\samplesubtree` followed by `\subtreeBranches`
  (vertex-induced subgraph) routinely yields a `\tree'` with degree-2 internal
  nodes. The conclusion (DEG-first; clean cover) nonetheless **holds**, via a
  corrected argument that does not need the false precondition (degree-2 nodes are
  never peeled). Details and the fix below.
- **WARNING/imprecision (§4 ¶"(2)" and §5(A)).** "the replay chain covers every
  `\tree'` branch exactly once" is over-stated: the replay covers every **peeled**
  branch exactly once; un-peeled spine branches are covered **zero** times by the
  rewind, and their (unchanged) densities cancel in `p_1/p_2`. The corrected
  statement is needed for the (A)/(B) argument to be literally true.
- **STYLE.** §0's `⊥` "new pseudocode convention, to be defined in the spec" is in
  fact already in the live spec (main.tex 3381–3382, 3401–3409).

Verdicts (one line each; full justification below):

| Q | Topic | Verdict |
|---|---|---|
| 1 | (★) and its reduction to (A)/(B) | **CONFIRMED-CORRECT** |
| 2 | §2 per-iteration `h_1`/`h_2` identifications + fwd-φ/rev-ψ asymmetry | **CONFIRMED-CORRECT** |
| 3 | §4 DEG-first + once-over cover; is it a `\samplesubtree` precondition? | **ERROR-FOUND** (claim true; stated precondition false; correct reason supplied) |
| 4 | §5 (A)/(B) hold; no missing/double-counted factor | **CONFIRMED-CORRECT** |
| 5 | Any PGA-style omission? | **CONFIRMED-CORRECT** (none; whole-subtree lifts cover both sides) |

---

## The framework I verified against

Augmented-MH on `(\history, u)` with a deterministic involution `Φ` (Tierney
auxiliary-variable MH = Green's involutive MCMC). Discrete combinatorial history +
finite state-path auxiliaries ⇒ **Jacobian = 1**. Acceptance

```
α = min(1, [ π(\history') · Q(reverse-aux | \history') ] / [ π(\history) · Q(forward-aux | \history) ]).
```

I require and verified: (i) `Φ` is an involution with both legs (paths→alignments)
deterministic; (ii) unit Jacobian; (iii) each per-direction proposal density is the
**exact** conditional density of the randomness that direction consumes. The
load-bearing structural fact is **σ-invariance**: `\samplemidpoint` conditions on
`\strippath(\statepath^{(ln)})`, invariant under the m-attribution it samples, so
`\statepath^{(lm)} \compose \statepath^{(mn)} = \statepath^{(ln)}` on every sample
(verified in TS: `SampleMidpoint` strips `phi_ln` at mcmc.ts:412;
`logSampledMidpointPathProb` ignores `phi_ln` entirely — `void phi_ln`, mcmc.ts:506
— and uses the composite as the unique implied `(l,n)` path).

---

## Q1 — (★) and the reduction to (A)/(B): **CONFIRMED-CORRECT**

(★) `h = [Q(ψ,φ|\history')·π']/[Q(ψ,φ|\history)·π]` is the correct augmented-MH ratio
for the involution `Φ(\history,ψ,φ)=(\history',φ,ψ)`. Both legs are deterministic
(`\statepathtopairalign` reads alignments off either path set), `Φ∘Φ=id` (swap
ψ↔φ twice), discrete ⇒ unit Jacobian. ✓

The reduction is **definitional, hence exact**. The decompositions
`Q(ψ,φ|\history)=P(ψ|\history)·P(φ|ψ,\history)` and
`Q(ψ,φ|\history')=P(φ|\history')·P(ψ|φ,\history')` are the chain rule of
probability — true for *any* joint Q. The algorithm sets `p_2=P(ψ|\history)`
(`\samplepaths`, line 3320), `p_1=P(φ|\history')` (`\sampledpathsprob`, line 3331),
and `h_rewind=∏(h_2/h_1)`. Substituting into (★), it equals
`(∏h_2/∏h_1)·(p_1/p_2)·(π'/π)` **iff** `∏h_1=P(φ|ψ,\history)` and
`∏h_2=P(ψ|φ,\history')`. The target states exactly this; it is correct. The only
real content is whether the *numbers the code computes* as `∏h_1`, `∏h_2` equal
those genuine conditionals — addressed in Q2/Q4.

I verified the TS assembles (★) faithfully (`AlignSubtree`, mcmc.ts:1781–1810):
`logHR = logProposalRatio (=∑(log h_2 − log h_1)) + logSampledPathsProbRev_usingPostRebuild (=log p_1) − logProbSampledPathsFwd (=log p_2) + logTargetHistoryPrime − logTargetHistory`. Crucially it uses
`postRebuildPaths` (= `\pathset'`) for `p_1` — matching line 3331 — not the buggy
`usingPsi` variant (kept only for the diagnostic). The hr-consistency test pins
`kernelLogHR == deriveLaTeXCorrectLogHR` to 1e-9.

(Out of scope, correctly: the local-envelope `\proposal_\envcoords` correction
(lines 3328–3329) and the fact that for the kernel's use `\tree'` equals the
starting tree so no continuous RJ branch-length Jacobian arises — `\alignsubtree`
does not change branch lengths.)

## Q2 — §2 per-iteration `h_1`/`h_2` identifications and the fwd/rev asymmetry: **CONFIRMED-CORRECT**

**STD branch.** `h_1 = \splitandalign = \samplemidpoint · \alignnodes`
(line 3163 comment; TS `SplitAndAlign` returns `logProbMid+logProbAlign`,
mcmc.ts:1534). `\samplemidpoint` returns the **pure path-split** density
`P(φ_lm,φ_mn|φ_ln)` (LaTeX 2920; no emission factor — the midpoint conserves
residues), and `\alignnodes` returns `P(φ_mx|S_m,S_x)` (LaTeX 3079, the joint pair
HMM Forward traceback density, emissions included). Product
`= P(φ_lm,φ_mn,φ_mx | S_l,S_n,S_x, φ_ln)`. ✓ Exactly the target's §2.
`h_2 = \splitandalignprob = \samplemidpointpathprob · \alignnodesprob` is the same
density on the source paths conditioned on `ψ_ln` (LaTeX 3181; TS
`logSplitAndAlignProbDecomposed`, mcmc.ts:1547–1548). ✓

**DEG branch.** `h_1=\alignnodes=P(φ_mx|S_m,S_x)`, `h_2=\alignnodesprob=P(ψ_mx|S_m,S_x)`
(LaTeX 3407–3408; TS `rewindIterDeg`, mcmc.ts:1610–1616). ✓

**The asymmetry (the crux the target flags and asks about in Q2).** Forward `h_1`
conditions on the **destination** path `\pathset'_{ln}` (the running, rewind-built
path — LaTeX line 3403 passes `\pathset'_{ln}`; TS passes
`postRebuildPaths.get(l,n)`, mcmc.ts:1675,1583). Reverse `h_2` conditions on the
**source** composite `\pathset_{ln}=\pathset_{lm}\compose\pathset_{mn}` (LaTeX line
3404 passes `\pathset`; TS passes `sampledPaths.get(l,n)`, mcmc.ts:1587). This is
**correct augmented-MH bookkeeping, not a σ-mismatch**: the forward direction
builds `φ` from φ-context, the reverse builds `ψ` from ψ-context; each direction's
density is over the auxiliaries it samples, evaluated on that direction's running
state. This is the same "old paths in forward, new paths in reverse" rule the
sister SPRA review confirms (its Q4.3). I reconciled this with the LaTeX prose
(3281–3294), which warns that the *forward* rewind's realised
`φ_lm\compose φ_mn` need not equal the peel-time `\pathset_{ln}` (true — the
forward rewind conditions on the destination-accumulated `φ_ln`); that prose and
the target's framing describe the **same** correct object and do not conflict.

## Q3 — §4 DEG-first and once-over cover; precondition: **ERROR-FOUND** (claim true; the stated precondition is false; correct reasoning supplied)

**(1) "The last-peeled leaf is always DEG."** Conclusion **TRUE**; the supporting
precondition is **FALSE as stated**.

The target asserts `\samplesubtree` produces a "proper binary subtree (no degree-2
`\nodeset'` internal nodes)" and uses this to argue every internal `\nodeset'`
node is "merged out as the m of a STD step." That precondition does **not** hold.
`\samplesubtree` (main.tex 2822; TS `SampleSubtree` mcmc.ts:78–84) takes the
**vertex-induced** subgraph `\subtreeBranches(\nodeset',\tree)` (TS `SubtreeBranches`,
tree.ts:336–343: keep branch iff both endpoints ∈ `\nodeset'`). A connected
Bernoulli expansion that includes two adjacent **internal** host nodes but only one
leaf-child of each yields, e.g., the induced path `L1–A–B–L3` with `A,B` internal of
**degree 2** in `\tree'`. So degree-2 internal `\tree'` nodes exist.

But the conclusion survives, by the argument the target *should* have made:

> **A degree-2 internal node of `\tree'` is never peeled.** The peel only pops
> members of `\leafset'`, and `\leafset' = E \ {\rootnode}` where `E` is
> `\samplesubtree`'s peripheral set. `E` retains a node `v` only if the expansion
> from `v` added no children (`C=∅` kept `v`; any added `C` deleted `v`, LaTeX
> 2815–2816 / mcmc.ts:71–72). If `v` was kept, its host-neighbors that were *not*
> added are ∉ `\nodeset'`, so `v` has exactly **one** `\tree'`-neighbor (its chain
> parent) ⇒ `v` is a genuine **degree-1** leaf of `\tree'`. Hence `E` contains only
> degree-1 `\tree'`-leaves; degree-2 internal nodes are never in `\leafset'` and are
> never popped.

With that, the original DEG-first argument goes through on the *peeled* set: a
sibling must be a `\nodeset'` node off the last leaf's root-spine; every
`\tree'`-leaf sibling was popped earlier (`\deletebranch` removed it), and every
internal `\nodeset'` node that **is** peeled-through is merged out as the `m` of a
STD step during the peel of its own subtree. So when the last leaf `x` is popped,
`|\sibs|=0` ⇒ DEG. ✓ **The honest answer to the target's own Q3 ("is it a
precondition `\samplesubtree` must guarantee?") is: NO — `\samplesubtree` does not
guarantee a degree-2-free subtree, and the move does not need it.** This should
replace the parenthetical "(which `\samplesubtree` produces; it should be stated as
a precondition)."

**(2) "The replay covers every `\tree'` branch exactly once."** Conclusion needs a
**one-word correction**: the replay covers every **peeled** branch exactly once.
Un-peeled spine branches (e.g. `(L1,A)`, `(A,B)` in the degree-2 example) are
visited **zero** times by `\alignsubtreerewind`. They are not lost: their entries
in `\pathset'` are inherited unchanged from `\pathset` (TS initializes
`postRebuildPaths` from `sampledPaths`, mcmc.ts:1644–1647), and their alignments are
identical in `\history` and `\history'` (the peel didn't touch them), so they
contribute factor `1` to `p_1/p_2`. The "exactly once" bijection the target needs
in §5 is onto the **peeled** branches, plus an exact cancellation on the spine.
With this correction the cover argument is valid (and is genuinely the inverse of
the peel: later peel-merges are undone first, restoring `(l,n)` before the step that
re-splits it, so `\pathset'_{ln}` is always populated — LaTeX 3396).

## Q4 — §5 (A)/(B) hold; no missing or double-counted factor: **CONFIRMED-CORRECT**

**(A) `∏h_1 = P(φ|ψ,\history)`.** The rewind is *literally* a sequential sampler of
`φ=\pathset'` from `\history^\flat`: each STD/DEG iteration draws its new branch
paths conditioned on the running `(\history',\pathset')`, and `h_1` is by
construction the exact conditional density of that sub-draw. Hence
`∏h_1 = P(φ | \history^\flat)`. `\history^\flat` is a **deterministic** function of
`(\history,ψ)` — the peel's merges and composites `\pathset_{ln}=\pathset_{lm}\compose\pathset_{mn}`
consume **no** randomness (composition is a function; σ-invariance makes it unique).
The rewind reads only `\history^\flat`, the `\splits` records, and
`\guidemsa=\buildmsa(\history)` — all functions of `(\history,ψ)` — so
`∏h_1 = P(φ|ψ,\history)`. ✓ (This needs the corrected §4: the chain is a bijection
onto the **peeled** branches; spine branches are absorbed into `\history^\flat`.)

**(B) `∏h_2 = P(ψ|φ,\history')`.** By the ψ↔φ symmetry of `Φ`, the same argument
runs in reverse: `∏h_2` is the reverse rewind's exact conditional density of
producing `ψ` from `\history'^\flat`. The one subtle point — and the place a σ-bug
*could* hide — is that the forward-computed `h_2` conditions on the **peel-time**
`\pathset_{ln}`, whereas the reverse rewind's *running* `ψ_ln` is whatever its
previous reverse iteration accumulated. **These coincide by σ-invariance:** the
reverse rewind reconstructs exactly `\pathset`, so its earlier step outputs
`(\pathset_{lm},\pathset_{mn})`, whose unique composite is `\pathset_{ln}`. So
conditioning on the peel-time composite (what `h_2` does) returns the same number
as conditioning on the reverse-accumulated path. ✓

**No missing factor.**
- *Peel-time merge density:* none exists — `\mergebranches` + composition are
  deterministic. Nothing to account for beyond `p_2`.
- *`\history^\flat` root-spine paths:* appear in **both** `p_2` (`\samplepaths`) and
  `p_1` (`\sampledpathsprob` over `\pathset'`, which inherits them unchanged) and
  **cancel** in `p_1/p_2`. Not omitted; contribute `1`.
- *No double-count:* each peeled branch's path is sampled once forward (in some
  `h_1`) and scored once reverse (in the matching `h_2`); `p_1`/`p_2` lift the full
  `\tree'` once each.

**Independent corroboration.** (i) `math-review-alignbranch-hr-v2.md` proved, for
the single-branch (pure-DEG) reduction, that the four path-transition terms cancel
exactly — `(h_2−h_1)+(p_1−p_2)=oddsEmit(ψ)−oddsEmit(φ)+gapProb(a)−gapProb(a')` — so
the auxiliary-path machinery contributes **0** to the residual and the move is
DB-valid (the only defect there is the odds-DP row-sum *efficiency* issue, which is
DB-neutral: forward sampler and reverse density use the same estimator). (ii) The
**multi-branch** `_stat_alignsubtree_mh_vs_exact` test asserts an AlignSubtree-only
chain converges to the **exact** alignment posterior (`TV<0.10`, `maxDev<0.03`)
against a Machine-Boss oracle — which it could not do if (★)/(A)/(B) were missing a
term. (iii) `_stat_alignsubtree_db_visit_ratio` asserts visit/target-ratio agreement
with zero violations. The target's "no Hastings-ratio bug in `\alignsubtree`"
conclusion is sound.

## Q5 — Any analogue of the PGA omission? **CONFIRMED-CORRECT (none)**

The sister review found PGA/SPRA omit two single-branch lift densities,
`P(ψ_ln|a_ln)` (forward) and `P(φ_ik|a_ik)` (reverse), because PGA's forward
`\samplepaths` ranges over `{(i,j),(j,k),(j,x)}` and its reverse `\sampledpathsprob`
over `{(l,m),(m,n),(m,x)}` — **disjoint** branch sets that each miss the other
direction's merged target branch. `\alignsubtree` has **no such gap**: its forward
`\samplepaths(\tree',…)` (line 3320) and reverse `\sampledpathsprob(\tree',…)`
(line 3331) range over the **identical** `\tree'`. Every branch lift — including the
merged `(l,n)` branches — is therefore present on **both** sides (it is in `\pathset`
for `p_2` and in `\pathset'` for `p_1`). The peel's `\pathset_{ln}` composites are
not separately "lifted from an alignment"; they are deterministic compositions, and
their endpoints' branches are already covered by the whole-`\tree'` `\samplepaths`/
`\sampledpathsprob`. So **no lift density is computed-but-dropped, and none is never
computed**. The target's §1 ("unlike `\prunegraft`/`\prunegraftalign` there is no
missing single-branch-lift term at this outer level") and Q5 reasoning are correct.

---

## Errors

- **ERROR (§4 ¶"(1)", precondition statement).** "full binary subtree ⇒ two
  `\tree'`-children … This relies on `\tree'` being a proper binary subtree, i.e.
  no degree-2 `\nodeset'` internal nodes — which `\samplesubtree` produces; it
  should be stated as a precondition." This is **false**: `\samplesubtree`
  (main.tex 2822) returns the vertex-induced `\subtreeBranches(\nodeset',\tree)`
  (TS `SubtreeBranches`, tree.ts:336), which can have degree-2 internal `\tree'`
  nodes (e.g. induced path `L1–A–B–L3`). **Fix:** drop the false precondition. The
  correct supporting lemma is *"a degree-2 internal node of `\tree'` is never in
  `\leafset'`, hence never peeled"* (because `\samplesubtree`'s peripheral set `E`
  retains only genuine degree-1 `\tree'`-leaves: a retained node's un-added
  host-neighbors are ∉ `\nodeset'`, leaving it one `\tree'`-neighbor). With that
  lemma, DEG-first holds on the peeled set without any binary-subtree assumption,
  and the honest answer to the document's own Q3 is *"no, `\samplesubtree` does not
  guarantee it and the move does not need it."* The numerical conclusion
  (DB-exactness) is unaffected.

## Warnings

- **WARNING (§4 ¶"(2)" / §5(A): "covers every `\tree'` branch exactly once").**
  Over-stated. The replay covers every **peeled** branch exactly once; un-peeled
  spine branches (present when `\tree'` has degree-2 internal nodes) are covered
  **zero** times by the rewind. They cancel in `p_1/p_2` because their alignments
  and `\pathset/\pathset'` entries are identical in `\history` and `\history'`. The
  (A)/(B) bijection should be stated as "onto the peeled branches, with an exact
  cancellation on the un-peeled spine." Without this qualifier the literal claim is
  false on a non-empty class of subtrees that `\samplesubtree` actually produces;
  with it, the argument is correct.

- **WARNING (scope, same as the sister review).** I verified the **acceptance-ratio
  algebra** of the augmented-MH construction (involution, unit Jacobian, (A)/(B)
  reduction, per-iteration densities, branch-cover). I did **not** re-derive the
  Tierney/Green marginalisation theorem that the so-induced marginal chain targets
  `\targetdistribution`; I take it as given (and the `mh_vs_exact` convergence test
  is the empirical belt-and-suspenders). I also did not independently re-verify the
  internals of `\samplemidpoint`/`\alignnodes` density formulae beyond confirming
  their LaTeX↔TS correspondence and their use here.

## Style

- **STYLE (§0).** The `⊥` sentinel is described as "new pseudocode convention, to
  be defined in the spec." It is **already** in the live spec: `\alignsubtreerecord`
  emits `(\bot,m,\bot,x,…)` for `|\sibs|=0` (main.tex 3381–3382) and
  `\alignsubtreerewind` branches on `n\neq\bot` (3402–3409). The note can be deleted
  or rephrased as "already in the spec."

- **STYLE (§5).** The target's §5 prose ("σ-invariance … is what keeps each
  composite consistent") is right but compressed at exactly the load-bearing step
  for condition (B) — that the forward-computed `h_2`'s conditioning on the
  *peel-time* `\pathset_{ln}` equals the reverse rewind's *running* `ψ_ln`. One
  explicit sentence ("by σ-invariance the reverse rewind's accumulated `ψ_ln`
  equals the peel-time composite `\pathset_{lm}\compose\pathset_{mn}`, so `h_2`'s
  peel-time conditioning is the reverse sampler's actual conditioning") would close
  the only place a σ-mismatch could otherwise be suspected.

---

### Bottom line

The target's conclusion — `\alignsubtree`'s augmented-MH H-R (★) is DB-exact with no
missing or double-counted term, and no PGA-style single-branch-lift omission — is
**mathematically sound** and independently corroborated (single-branch algebra +
multi-branch exact-posterior convergence + visit-ratio DB). The one genuine **error**
is the false "no degree-2 internal nodes / `\samplesubtree` produces a proper binary
subtree" precondition in §4; the property it is invoked to support nevertheless holds,
for the corrected reason that degree-2 internal nodes are never peeled. Adopt §4's
conclusions with the corrected lemma and the "peeled branches only" qualifier on the
cover claim.
