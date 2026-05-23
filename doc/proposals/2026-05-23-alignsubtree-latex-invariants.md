# LaTeX clarification proposal: AlignSubtree augmented-MH invariants

**Date:** 2026-05-23
**Status:** awaiting approval
**Affects:** `doc/tex/main.tex`, `\alignsubtree` and `\alignsubtreerewind`
algorithms (lines 2651–2762)

## Rationale

The recent investigation into the AlignSubtree kernel established (via
extensive DB diagnostics and an involution-check test) that the H-R
formula in `\alignsubtree` IS correct as a special case of augmented
Metropolis-Hastings. The kernel satisfies detailed balance at the
marginal and per-rootNode levels, including under a banded envelope
(K=2, K=4, K=∞ all behave identically).

The reason the formula is correct is **not obvious from the existing
LaTeX**. In particular:

1. The H-R formula's `\splitandalignprob` call at iter `i` uses
   `\history^0` — the pre-peel state of `x_i` from the forward direction
   — as its `history` argument. This is correct because `\history^0` is
   structurally equivalent (in tree, alignments, and branch lengths) to
   the **matched reverse direction's state-at-end-of-iter**, which is
   what the reverse direction would naturally use to evaluate that
   per-iter density. The LaTeX never states this equivalence, so the
   choice of `\history^0` looks arbitrary. It's not — it's the design
   invariant that makes the augmented-MH bookkeeping work.

2. Similarly, the `\buildmsa(\history'')` argument (= the MSA of the
   forward direction's post-iter state) is used as the `\guidemsa` arg
   inside `\splitandalignprob`. This matches the matched reverse
   direction's intermediate MSA at this iter. Again, the LaTeX doesn't
   state why this isn't `\guidemsa` (the outer guide).

3. The role of σ-invariance: `\statepath_{ln}` derived from
   `\psi_{lm}\compose\psi_{mn}` (forward direction's composed peel
   path) equals `\statepath_{lm}\compose\statepath_{mn}` (the matched
   reverse's composed peel of `\statepath` = `postRebuildPaths`).
   This is what makes the SampleMidpoint input σ agree between
   forward and matched-reverse directions, and is what guarantees the
   involution maps `(\history,\psi,\pi_*) \leftrightarrow
   (\history',\statepath,\psi\text{-chunks})` cleanly. This identity
   isn't stated explicitly anywhere.

4. The empirical signature of detailed balance: at chain stationary,
   `N(i \to j \text{ accepted}) \approx N(j \to i \text{ accepted})`
   per state pair (and per matched augmented-MH auxiliary). The LaTeX
   should document this as the validation invariant for the kernel,
   so that future readers know what `_stat_db_*.test.ts` is checking.

These four invariants together make the kernel's correctness legible.
Without them, future refactors are at risk of breaking one without
realizing.

## Proposed amendments

### Amendment 1: prose preamble before `\alignsubtree` (around line 2664)

Before the existing line:

> The pseudocode to realign the subtree is in \algoref{alignsubtree},
> and an algorithm to generate a subtree to realign is in \algoref{samplesubtree}.

**Insert** a new paragraph stating the augmented-MH framework + key
invariants:

```latex
\paragraph{Augmented Metropolis-Hastings.}
The move samples auxiliary variables $(\psi,\pi_1,\ldots,\pi_K)$ in
addition to the proposed history $\history'$: $\psi$ is sampled by
$\samplepaths$, and $\pi_i$ is the proposal-density output of the
$i$th rewind iteration.  The reverse direction would correspondingly
sample auxiliaries $(\statepath,\sigma_1,\ldots,\sigma_K)$, where
$\statepath = \texttt{postRebuildPaths}$ is the multi-branch path set
that the rewind produces and $\sigma_i$ are the ``$\psi$-chunks''
corresponding to branches the $i$th iter creates.  The kernel
implements the augmented-MH ratio
\[
\alpha
\;=\; \min\!\left(1,\
  \frac{\targetdistribution(\history')\,
        \prob{\statepath\mid\history'}\,
        \prod_i \prob{\sigma_i\mid \text{rev-inputs}_i}}
       {\targetdistribution(\history)\,
        \prob{\psi\mid\history}\,
        \prod_i \prob{\pi_i\mid \text{fwd-inputs}_i}}
\right)
\]
returned by \algoref{alignsubtree} as $h$.  Detailed balance at the
augmented level implies detailed balance at the marginal, so the
chain marginally targets $\targetdistribution$.

\paragraph{Matched reverse-direction inputs.}
At iter $i$ in the forward rewind, $\splitandalignprob$ must be
evaluated at the {\em reverse direction's natural inputs} for the
matched iter.  Three design choices make this work:
\begin{itemize}
\item The \texttt{history} argument is $\history^0$ (the pre-peel
state of $x_i$ in the forward record).  This state is structurally
equivalent (tree topology, branch lengths, and pairwise alignments)
to the matched reverse direction's state-at-end-of-iter: the
matched reverse iter starts at $\history^\flat$, samples
$(\statepath_{lm}, \statepath_{mn}, \statepath_{mx}) = (\psi_{lm},
\psi_{mn}, \psi_{mx})$, and arrives at a state whose pairwise
alignments equal $\history$'s (because $\psi$ paths reproduce
$\history$'s alignments via $\statepathtopairalign$).  See
$\statepathtopairalign$.

\item The $\guidemsa$ argument is $\buildmsa(\history'')$ (the MSA
of the {\em forward direction's} post-iter state), not the outer
$\guidemsa = \buildmsa(\history)$.  Again, $\buildmsa(\history'')$
equals $\buildmsa$ of the matched reverse iter's
state-at-end-of-iter.  At $K \to \infty$ the envelope is full and
the guide is inert, so the choice of $\guidemsa$ here is invisible;
at finite $K$ this is the choice that respects the
matched-reverse-direction symmetry.

\item The midpoint-sampling input $\statepath_{ln}$ (= $\psi_{ln}$,
the composed peel path) is invariant under direction reversal:
$\psi_{lm}\compose\psi_{mn} = \statepath_{lm}\compose\statepath_{mn}$
as $\smide$ state paths, because $\composesmidestate$ contracts
each $(\matchstate,\insertstate,\deletestate,\fin)$ sequence to the
same anchor-string regardless of the underlying insert/delete
ordering (see $\sigmainvariance$).  This identity is empirically
verified by \texttt{\_sigma\_invariance.test.ts}.
\end{itemize}

\paragraph{Empirical correctness signature.}
At chain stationary $\pi$ satisfying detailed balance,
\[
N(i \to j \text{ accepted}) \;\approx\; N(j \to i \text{ accepted})
\]
for any pair of states $(i,j)$, regardless of $\pi(i)$ or $\pi(j)$
(because each side is $\approx N \cdot \pi(i) \cdot
P_{\text{kernel}}(i \to j)$ which DB equates).  This is the
canonical regression test for the kernel and is implemented in
\texttt{\_stat\_db\_3leaf\_Kinf.test.ts} and
\texttt{\_stat\_db\_3leaf\_finiteK.test.ts}.
```

### Amendment 2: inline comments in `\alignsubtreerewind` (algorithm body)

The `\splitandalignprob` and `\alignnodesprob` lines (2747, 2752)
should have an inline `\Comment` explaining the matched-reverse-direction
invariant:

Existing line 2747:
> `\State $h_2 \gets \splitandalignprob(l,m,n,x,\history^0,\psi,\buildmsa(\history''),K,\envcoords,\params)$`

**Replace with**:
```latex
\State $h_2 \gets \splitandalignprob(l,m,n,x,\history^0,\psi,\buildmsa(\history''),K,\envcoords,\params)$
\Comment{$\history^0$ is the matched reverse direction's state-at-end-of-iter, and $\buildmsa(\history'')$ is its MSA; see preamble for the augmented-MH invariants.}
```

Existing line 2752:
> `\State $h_2 \gets \alignnodesprob(m,x,\history^0,\psi_{mx},\statepathtopairalign(\statepath_{mx}),K,\envcoords,\params)$`

**Replace with**:
```latex
\State $h_2 \gets \alignnodesprob(m,x,\history^0,\psi_{mx},\statepathtopairalign(\statepath_{mx}),K,\envcoords,\params)$
\Comment{$\statepath_{mx}$ is the freshly-sampled path from line above; $\statepathtopairalign(\statepath_{mx})$ is the matched reverse direction's guidepair.}
```

### Amendment 3: state path notation clarification (around line 2741)

The accumulator $\statepath$ in `\alignsubtreerewind` is described as
"each iteration adds entries for the branches it creates" but the
relation to the SamplePaths arg `\statepath` at line 2691 isn't stated
explicitly.

Existing comment at line 2741:
> `\Comment{Initially empty path set; each iteration adds entries for the branches it creates.  At loop exit, $\statepath$ covers every branch in $\tree'$, matching the iteration domain of $\sampledpathsprob$.}`

**Append** (after the existing comment text):

> `Equivalently, $\statepath$ is the \texttt{postRebuildPaths} from the implementation: a single path per branch of $\tree'$, suitable as the second argument to $\sampledpathsprob$ in line 2691 of \alignsubtree.`

### Amendment 4: macro for σ-invariance (around line 200)

Add a new macro near the existing `\compose` and `\composesmidestate`
macros:

```latex
\newcommand\sigmainvariance{$\sigma$-invariance}
```

So that the preamble (Amendment 1) can refer to it as
`\sigmainvariance` and link to the empirical test.

(This is a pure macro addition; no algorithm changes.)

## Verification

The proposed amendments are pure prose / commentary additions plus one
macro definition. They do not change any algorithm step. The
TypeScript implementation already matches what the LaTeX (with these
amendments) would say, so no production-code changes are needed.

The empirical tests `_stat_db_3leaf_Kinf.test.ts` and
`_stat_db_3leaf_finiteK.test.ts` verify the invariants stated in
Amendment 1's "Empirical correctness signature" paragraph.

## Files to update if approved

- `doc/tex/main.tex` (amendments 1–4).
- `CLAUDE.md` cross-reference table: add `\sigmainvariance` macro entry.

## Asking for approval

Per CLAUDE.md, I am proposing these LaTeX changes for your review and
will not edit `doc/tex/main.tex` until approved on a per-change basis.
If approved, please indicate which amendments to apply (1, 2, 3, 4,
or any subset). I can then apply them, rebuild the PDF, and verify
no downstream documentation is affected.
