# Proposal: dynfield LaTeX — correct the "exact likelihood" claim + the class-marginalise wording

**Status: awaiting Ian's approval** (the kernel-MH-moves paragraph + Lemey section landed in
`d20988f`; this is the *separate*, deeper amendment flagged in that commit message).

The MCMC-kernel field-parameter-move paragraph I added to `\secref{tkfdp-dynfield}` is consistent
with the surrounding text, but two pre-existing claims in that section have diverged from the
production code. Per the LaTeX-is-definitive rule I have **not** edited these; here is the proposal.

## Divergence 1 — "exact marginal likelihood, no ELBO"

**Current LaTeX** (`doc/tex/main.tex`, `\secref{tkfdp-dynfield}`, the paragraph after
`\eqref{eq:dynfield-block-4case}`):

> This is an \emph{exact} marginal likelihood --- there is no ELBO or variational bound (the
> variational bound of \cite{LargeHolmes2026tkfdp} applies only to the Potts coupled-CTMC bridge,
> which the field construction does not use).

**The code.** The production block scorer is `makeLatentFieldModel` →
`dynfieldHistoryBlockLogLikMM` (`ts/cluster/dynfield-emission.ts`): the **moment-matching
variational ELBO**, a single post-order sweep, **linear** in cluster size. The exact augmented-state
recursion (`dynfieldHistoryBlockLogLik`, the `(θ, r_1..r_m)` joint pruning) is **exponential in tree
depth** and is retained only as a test/validation **oracle** + for small clusters. This was the
mid-development resolution (`~/tkf-dp docs/dynfield_variational_elbo.md`): the exact form's per-node
CLV "rank-1 + scalar" structure is preserved by edge propagation but **not** by the internal-node
combine (it squares the rank per node), so the exact tree likelihood is intractable beyond depth-1.

So the "no ELBO" claim is now false for the production scorer.

**Proposed amendment** (replace the quoted sentence):

> The block likelihood is computed exactly on depth-1 topologies (cherries and stars, the cap-2
> training regime) and in the field-frozen / field-saturated limits ($\fieldrate \to 0, \infty$); on
> deeper trees the exact augmented-state recursion (over the joint $(\fieldsym, r_1, \ldots,
> r_{\clusize})$) is exponential in tree depth, so production uses a single-sweep **moment-matching
> variational approximation** that preserves the per-(node, field) ``rank-1 + scalar'' CLV form
> (matching per-site marginals and total mass at each internal-node combine, with an exact root
> marginalisation), at cost \emph{linear} in $\clusize$. This is exact at cap-2 cherries and the
> $\fieldrate$ limits and a controlled approximation ($\sim 10^{-3}$ nat at depth 2–3 in our gates)
> deeper; the exact recursion is retained as a validation oracle.

(`~/tkf-dp` `prop:hier-fels` should likewise be restricted to depth-1, per the memory note.)

## Divergence 2 — per-column site-classes are sampled, not marginalised

The original section marginalises the per-column class over $K_{\mathrm{cls}}^{\clusize}$ tuples.
The production model **samples** the per-column site-classes (the marginalise-vs-sample decision you
and I settled — identifiability + `piClass` is the anticorrelation lever, and the cheap exact class
marginal does not survive the field-coupled ELBO). The kernel-moves paragraph I added already states
this ("the MCMC kernel … samples the per-column site-classes $\siteclass_s$"), and the block scorer
(`makeLatentFieldModel`) conditions on `PrepareScoringOpts.siteClass`. If the block-emission
equations elsewhere in the section still read as a class marginal, they should be qualified to
"conditional on the sampled site-classes $\{\siteclass_s\}$" with the marginal noted as the
trainer's imputation step.

**Proposed:** a one-line note at the block-emission equation that the per-column classes
$\{\siteclass_s\}$ are conditioned on (sampled in the kernel, imputed in the trainer), not summed
out, and `piClass` is their prior.

## TS / tests affected

None require changes — the code already implements the corrected description; this amendment makes
the LaTeX match the code (the normal direction is the reverse, but here the algorithm change was
made + validated mid-development and the spec lagged). The validation oracle vs ELBO relationship is
pinned by `ts/__tests__/dynfield-emission-parity.test.ts` (MM == exact at cherries + limits, ~1e-3
deeper).
