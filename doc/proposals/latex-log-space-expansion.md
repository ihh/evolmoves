# Proposal: expand §"Calculations in log space" into a full subsection

## Motivation

The current §"Calculations in log space" in `doc/tex/main.tex` is 13
lines and says, paraphrased: "DP recursions should be in log space"
and "the construction of $\bf t^{\mbox{TKF92}}$ in §tkftriad also
requires log space."  This was sufficient when the implementation
stored real-form transition matrices and only the path products were
in log space.

It is no longer sufficient.  Per commit `bfd13cf` (2026-06-02), every
Pair HMM in the codebase has been refactored to store transitions and
emissions in log space; the real-form storage was removed.  This was
not an arbitrary style preference — it was forced by the LONG-iter
detailed-balance test: at extreme branch lengths
($t \sim 10^{-15}$, reachable via accepted `branchSlide` moves on
mostly-match alignments) the M$\to$D entry of the TKF92 joint pair HMM
has factor $(1 - \alpha) \approx \mu t$, which is subnormal in real
space but representable in log space ($\log(1 - \alpha) \approx
\log\mu + \log t \approx -34$).  Similarly the triad Rule 3 (combined
$Y + Z$) entries are products of TKF91 joint and conditional
transitions, both real-form-subnormal at small $t$, but
representable as sums in log space.

The current LaTeX hints at this but provides none of the closed-form
log-space identities a re-implementer would need.  This proposal
expands the subsection into a self-contained block of $\sim 1.5$
pages covering (i) the log-space TKF91 probability identities, (ii)
the log-space construction of the joint pair HMM and triad transition
matrices, and (iii) the log-space form of the null-state-elimination
geometric sum.  Per the project's standing rule "LaTeX is reference
not implementation", no source-file or test-file paths appear in the
proposed text.

## Where to insert

Replace the existing §"Calculations in log space" (currently the
short paragraph near line 1999-2011) with the expanded version below.

## Proposed new content

````latex
\subsection{Calculations in log space}
\seclabel{logspace}

All probability-product computations in this document must be carried
out in log space.  The reason is twofold: dynamic-programming
recursions naturally accumulate path products whose magnitude vanishes
faster than double-precision floating-point can represent (the
familiar argument), and several individual matrix entries that appear
inside those products are themselves subnormal in real-form
floating-point at the branch lengths the MCMC kernel routinely
visits.  Computing those entries via $\log(\text{real form})$ loses
all precision; they must be computed directly from log-space
identities.

\paragraph{TKF91 probabilities (\tkfprobabilities).}  The base
probabilities $\alpha, \beta, \gamma$ derived in
\secref{tkftransitions} have the following log-space identities,
valid for all $t \geq 0$:

\begin{align*}
  \log \alpha       &= -\mu t \\
  \log (1 - \alpha) &= \log\bigl(-\expm\bigl(-\mu t\bigr)\bigr)
                       \quad (= \mbox{\tt log1mexp}(\mu t)) \\
  \log \beta        &= \log \insrate \;+\; \log\bigl(-\expm\bigl(-(\delrate - \insrate) t\bigr)\bigr)
                       \;-\; \log\bigl( (\delrate - \insrate) + \insrate \cdot (-\expm(-(\delrate - \insrate) t)) \bigr) \\
  \log (1 - \beta)  &= \log(\delrate - \insrate) - \log\bigl( (\delrate - \insrate) + \insrate \cdot (-\expm(-(\delrate - \insrate) t)) \bigr) \\
  \log \gamma       &= \begin{cases}
                        \log\bigl( 1 - (\mu \beta) / (\lambda (1 - \alpha)) \bigr)^{-1}_{\text{(see below)}} & \mu t \geq 10^{-8} \\
                        \log \insrate + \log t - \log 2 & \mu t < 10^{-8}
                       \end{cases} \\
  \log (1 - \gamma) &= \begin{cases}
                        \log\bigl( 1 - \gamma \bigr) & \mu t \geq 10^{-8} \\
                        -\insrate \cdot t / 2 & \mu t < 10^{-8}
                       \end{cases}
\end{align*}

The Taylor regime for $\gamma$ and $1{-}\gamma$ at $\mu t < 10^{-8}$
is necessary because the real-form $\gamma = 1 - \mu \beta / (\insrate
(1 - \alpha))$ suffers catastrophic cancellation when both $\beta$
and $1 - \alpha$ are small: numerator and denominator each lose
roughly $\log_{10}(\mu t)$ digits of significance, and the difference
$1 - \gamma$ can become numerical noise.  The small-$t$ Taylor
expansion of the GGI generator gives $\gamma \to \insrate t / 2$ and
$1 - \gamma \to 1 - \insrate t / 2$, both exact to first order in
$t$.

Here $\expm(x) = e^x - 1$ and $\mbox{\tt log1mexp}(x) = \log(1 -
e^{-x})$ for $x > 0$; both are stable library primitives.

\paragraph{Joint pair HMM transition matrix.}  The TKF92 joint pair
HMM transition matrix \jointpairmatrix{} (\secref{tkfjointmatrix})
must be built in log space \emph{directly}, not by computing the
real form and then taking $\log$.  At small $\branchlen$ the M$\to$D
entry of the underlying TKF91 joint pair HMM has factor $(1 -
\alpha) \approx \mu \branchlen$, which is subnormal in real-form
floating-point but representable in log.  The
boundary-preserving $r$-correction
(\secref{tkftriad}) is likewise applied in log space using the
$\logsumexp$ identity:

\begin{align*}
  \log t^{\text{TKF92}}_{ii}
  &= \logsumexp\bigl(\log r,\; \log(1 - r) + \log t^{\text{TKF91}}_{ii}\bigr)
  \quad \text{for non-terminal $i$} \\
  \log t^{\text{TKF92}}_{ij}
  &= \log(1 - r) + \log t^{\text{TKF91}}_{ij}
  \quad \text{for $i \neq j$ or $i \in \{\triadstart, \triadend\}$}
\end{align*}

\paragraph{Null-state elimination.}  The algorithm
\eliminatestates{} (\secref{nullstate}) operates on the triad
transition matrix in log space.  The geometric self-loop sum at the
eliminated state $\mathtt{ID}$ is

\begin{align*}
  \log Q_{\text{sum}}
  = -\mbox{\tt log1mexp}\bigl(-\log t^{\text{TKF92}}_{\mathtt{ID},\mathtt{ID}}\bigr)
\end{align*}

(the log of $1 / (1 - q)$, where $q = t^{\text{TKF92}}_{\mathtt{ID},\mathtt{ID}}$),
and the updated off-diagonal entries are

\begin{align*}
  \log t^{\prime}_{ij} = \logsumexp\bigl(\log t_{ij},\; \log t_{i, \mathtt{ID}} + \log Q_{\text{sum}} + \log t_{\mathtt{ID}, j}\bigr).
\end{align*}

When $q = 0$ (i.e.\ $\log t_{\mathtt{ID},\mathtt{ID}} = -\infty$), the
self-loop sum collapses to $\log Q_{\text{sum}} = 0$; when $q \geq 1$
the chain has no exit from the null state and the elimination is
ill-defined.

\paragraph{Path probabilities.}  Given a state path \statepath{}
through a Pair HMM, the log path-transition probability is

\begin{align*}
  \log \pathtransprob(\statepath)
  = \sum_{k=0}^{|\statepath|-2} \log t_{\statepath_k, \statepath_{k+1}}
\end{align*}

read directly from the log-space transition matrix.  Any single
$-\infty$ entry along the path makes the entire path
log-probability $-\infty$, signalling that the proposal is
unreachable under this model.
````

## Notes on the proposed content

1. The Taylor regime threshold $\mu t < 10^{-8}$ is the
   implementation-tested boundary, but it is exposed in the LaTeX as
   an algorithmic threshold (the value at which the closed-form
   becomes less accurate than the Taylor expansion).  Per the
   "LaTeX is reference not implementation" rule it is acceptable to
   mention threshold values since they are algorithmically
   meaningful, but no test-file or fixture names appear.

2. The $\log Q_{\text{sum}}$ formula uses `log1mexp` directly,
   matching the math.  The conditional handling at the $q = 0$ and
   $q \geq 1$ extremes is mentioned because it is needed to make the
   elimination algorithm fully specified.

3. The macro `\expm(x) = e^x - 1` and primitive `log1mexp(x)` should
   be added once at the top of the document or in the macros
   section if not already present.

## TypeScript that this would canonicalise

This proposal is documentation-only and implies no code changes.
The implementation already follows these identities; the proposal
makes them part of the spec.
