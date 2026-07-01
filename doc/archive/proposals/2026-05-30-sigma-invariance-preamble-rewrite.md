# Proposed amendment: σ-invariance preamble for AlignSubtree

Status: APPLIED 2026-05-30 (folded into the broader LaTeX refactor; see
`2026-05-30-latex-refactor-debugging.md`).
Author note: this is the cleanup the AS-bias investigation closed on
2026-05-30 showed to be overdue.  The current preamble paints a picture
that the algorithm body does not actually realize and (as the multi-
session debugging confirmed) mis-directed at least one prior
investigation.

In this document, an "iteration of the rewind loop" (or "rewind
iteration") refers to a single pass through the `\For` loop body of
`\algoref{alignsubtreerewind}` — i.e. one `(l, m, n, x, ...)` tuple
drawn from $\splits$, which either invokes `\splitandalign` (in the
standard branch, $n \neq \bot$) or `\alignnodes` (in the degenerate
branch, $n = \bot$).  "Auxiliary" without further qualification refers
to an auxiliary trajectory in the augmented-MH sense (the per-rewind-
iteration random variable $\pi_i$ or $\sigma_i$ in the preamble's
existing notation).

## Context

The current preamble to `\algoref{alignsubtreerewind}` (lines 2722–
2761 of `doc/tex/main.tex`) — see exact text quoted in §"Current text"
below — asserts that "both directions feed `\samplemidpoint` the same
σ" and that `\statepath_{lm}\compose\statepath_{mn} = \statepath_{ln}`
holds "by construction for every sampled $(\statepath_{lm},
\statepath_{mn})$".

This is false in general.  In the standard-branch of
`\algoref{alignsubtreerewind}` (the `$n \neq \bot$` case), the
`\splitandalign` invocation samples $(\statepath_{lm},\statepath_{mn},
\statepath_{mx})$ freely from `\splitandalign`'s distribution; the
resulting composition $\statepath_{lm}\compose\statepath_{mn}$ does
not generally equal the peel-time $\psi_{ln}$.  The chain explores
non-σ-form decompositions and detailed balance is recovered by the
per-rewind-iteration matched-reverse construction of
`\splitandalignprob` / `\alignnodesprob`, not by σ-form invariance of
the composition.

The `\statepath_{ln}` argument that the `\splitandalign` invocation
in the standard branch of `\algoref{alignsubtreerewind}` reads is
the corresponding entry of the accumulating output set $\statepath$
— populated by the previous rewind iteration (which sampled
$\statepath_{mx}$ for the branch the prior peel created, becoming
the current iteration's $\statepath_{ln}$ when its $(m, x)$
relabels to $(l, n)$).  The TypeScript implementation since commit
7a6db4d agrees with this reading; the prior preamble's σ-form
identity does not describe what the algorithm or the code do.

## Current text (lines 2722–2761 of `doc/tex/main.tex`, quoted verbatim)

```
\paragraph{Matched reverse-direction inputs.}
The move is a multi-step proposal: state paths are sampled along
the realigned branches, used to peel $\history$ into disjoint
subtrees in a fixed sequence, then those subtrees are reattached
in reverse order to reach the destination $\history'$.  The
Hastings ratio includes a reverse (destination $\to$ source) term
$h_2$ from each step --- the probability that the reverse
direction's matched proposal, unwinding $\history'$ via the same
sequence, would at the corresponding step reattach the corresponding
leaf to yield the source-side partial state $\history^0$.

Although the forward and matched-reverse directions traverse
different intermediate states, $\splitandalignprob$ /
$\alignnodesprob$ consult only a {\em subset} of those states,
and that subset is invariant under the move:
\begin{itemize}
\item The {\tt history} argument $\history^0$ supplies the subtree
around $x_i$ --- branches $(l,m)$, $(m,n)$, $(m,x)$ with their
lengths and pairwise alignments --- which is identical in
$\history^0$ and in the state the reverse direction reaches just
after reattaching $x_i$, because matched reverse inputs are
$\psi$-paths whose pairwise alignments equal $\history$'s.

\item The $\guidemsa$ argument $\buildmsa(\history'')$ supplies
$\getpair_{kx}$, the $(k,x)$ pairwise alignment.  That subalignment
is determined by the just-sampled $(k,m)$ and $(m,x)$ paths and is
identical in $\buildmsa(\history'')$ and in the reverse direction's
outer $\buildmsa(\history')$.  At $K \to \infty$ the envelope is
full and the guide is inert; at finite $K$ this choice preserves
reverse-direction symmetry.

\item $\samplemidpoint$'s input $\statepath_{ln}$ is identical in
both directions: $\samplemidpoint$ samples only the $m$-attribution
of indels (which side of $m$ they fall on, and which phantom
$m$-only ID states exist), preserving the $(l,n)$ state path.  Thus
$\statepath_{lm}\compose\statepath_{mn} = \statepath_{ln}$ holds by
construction for every sampled $(\statepath_{lm},\statepath_{mn})$
--- both directions feed $\samplemidpoint$ the same $\sigma$
(\sigmainvariance).
\end{itemize}
```

## Problems with the current text

1.  **The third bullet's identity is false.**  $\statepath_{lm}\compose
    \statepath_{mn} = \statepath_{ln}$ does NOT hold "by construction".
    The standard-branch of `\algoref{alignsubtreerewind}` samples
    $(\statepath_{lm},\statepath_{mn},\statepath_{mx})$ from
    `\splitandalign`'s distribution; that distribution generally
    produces compositions $\statepath_{lm}\compose\statepath_{mn}$
    that do not equal the peel-time $\psi_{ln}$.

2.  **The first bullet's "matched reverse inputs are $\psi$-paths
    whose pairwise alignments equal $\history$'s" is misleading.**
    The matched-reverse direction's inputs at a given rewind iteration
    are derived from the previous iteration's sampling output (which
    populated the accumulating $\statepath$ entries); these generally
    have pairwise alignments that differ from $\history$'s.

3.  **σ-invariance is being invoked at the wrong granularity.**  The
    σ-invariance that actually holds is per-rewind-iteration: for any
    auxiliary trajectory $\pi$ that the iteration samples from
    `\alignnodes` or `\splitandalign`, the matched-reverse auxiliary
    trajectory $F(\pi)$ (constructed deterministically from $\pi$ by
    the corresponding `\alignnodesprob` / `\splitandalignprob`
    machinery) satisfies $\log h_1(\pi) + \log h_2(F(\pi)) = 0$.
    This is a property of an involution $F$ on auxiliary trajectories
    --- not of σ-form composition of `\statepath` entries.

4.  **Practical consequence.**  The inconsistency between this
    preamble and the algorithm body of `\algoref{alignsubtreerewind}`
    masked a one-line TypeScript-vs-LaTeX divergence (peel-time
    composed `\psi_{ln}` passed where the algorithm body wanted the
    accumulating $\statepath_{ln}$).  See `project_as_split_align_bug_
    resolved_2026_05_30` memory for the full investigation that
    pinned this down.

## Proposed replacement

(Exact wording is a starting point; refinement on review encouraged.)

```latex
\paragraph{Augmented detailed balance.}
The move is a multi-step proposal.  State paths are sampled along the
realigned branches (the peel phase, $\samplepaths$), used to
deconstruct $\history$ into disjoint subtrees in a fixed sequence;
those subtrees are then reattached in reverse order to reach the
destination $\history'$ (the rewind phase, the loop of
$\algoref{alignsubtreerewind}$).  At each iteration of the rewind
loop, the kernel samples an auxiliary trajectory from $\alignnodes$
(standard branch, $n \neq \bot$) or $\splitandalign$ (degenerate
branch, $n = \bot$).  Denote the trajectory sampled by the $i$th
iteration $\pi_i$.

The kernel reports a per-iteration forward-density contribution
$\prob{\pi_i \mid \text{forward inputs}_i}$ and a matched-reverse
contribution $\prob{\sigma_i \mid \text{reverse inputs}_i}$, where
$\sigma_i = F(\pi_i)$ denotes the trajectory that the reverse
direction's analogous iteration would sample to undo $\pi_i$'s
effect.  The mapping $F$ is deterministic and is an involution on
the auxiliary-trajectory space: $F(F(\pi)) = \pi$ for every
trajectory $\pi$.  The per-iteration $\sigmainvariance$ identity
\[
  \log \prob{\pi_i \mid \text{forward inputs}_i}
  + \log \prob{F(\pi_i) \mid \text{reverse inputs}_i}
  \;=\; 0
\]
combined with the involutive bijection on trajectories is what makes
the augmented chain detail-balance.

The per-iteration matched-reverse trajectory $\sigma_i$ is generally
{\em not} the peel-time $\psi$-chunk on the corresponding branches.
The chain freely samples $\pi_i$ from $\alignnodes / \splitandalign$;
consequently the composition $\statepath_{lm} \compose \statepath_{mn}$
realized by the chain need not equal the peel-time $\psi_{ln}$.  The
$\statepath_{ln}$ that the standard-branch step of
$\algoref{alignsubtreerewind}$ consumes is the corresponding entry
of the accumulating output set $\statepath$ --- populated by the
previous rewind iteration when it sampled the $(m, x)$ branch that
this iteration now relabels as $(l, n)$.  In short,
$\sigmainvariance$ is a per-iteration property of an involution on
auxiliary trajectories; it does not promote to a $\statepath$-level
composition identity.

The $\guidemsa$ argument inside each iteration's $\alignnodes$ or
$\splitandalign$ call is determined by the just-rewinded subtree and
is identical in the forward and matched-reverse directions; this is
what makes the involution $F$ well-defined.
```

## TypeScript changes required if approved

None.  The TypeScript implementation matches the algorithm body of
`\algoref{alignsubtreerewind}` since commit 7a6db4d.  This amendment
only fixes the preamble.

## Tests required if approved

None.  The existing per-iter density tests (`_alignnodes_sample_vs_
density.test.ts`, `_samplepaths_sample_vs_density.test.ts`,
`_stat_kernel_q_density_bimodal.test.ts`) and the new visit-ratio
regression test (`_stat_alignsubtree_db_visit_ratio.test.ts`)
together pin the kernel's behavior, which is what the new preamble
describes.

## Sign-off

- [ ] Approve replacement preamble text (or request specific revisions)
- [ ] Approve removing the false σ-form composition claim
