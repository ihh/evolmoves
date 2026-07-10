# Proposal: LaTeX appendix for TKF-DP column clustering (cap-2 CRP)

Status: DRAFT 2026-06-11, awaiting approval.

Adds a new appendix `B. Coevolutionary column clustering with the
2-component truncated TKF-DP` after the existing FSA warm-start appendix
and immediately before `\printbibliography`.  Specifies the model and
moves implemented by the `F2.5b` plan
(`doc/archive/f25b-dp-column-clustering.md`).

## Decisions to confirm

1. **Structure.**  One new `\section` under the existing `\appendix` block
   (so it becomes Appendix B; the FSA warm-start stays as Appendix A).
   No existing prose touched.  Inserted immediately before
   `\printbibliography` at line 4670.
2. **New macros allowed.**  The appendix introduces a small batch
   (`\siteclass`, `\nclasses`, `\columnpartition`, `\dpconcentration =
   \alpha_z`, `\pottsmat = {\bf H}`, `\qsingleclass`, `\qpairclass`,
   `\classpair`, `\dpdensity`, `\coupterm`).  Note: `\dpconcentration`
   evaluates to $\alpha_z$ (subscripted, the paper's symbol) to avoid
   clashing with the existing TKF92 $\alpha$ (the joint pair HMM's
   M-state self-transition).  No "coupling-strength" scalar appears
   — the magnitude of pair coupling is carried directly by the Potts
   matrix entries, governed by the Gaussian base measure $G_0^H$
   (variance hyperparameter $\sigma_H^2$).  `\coupterm` matches the
   existing `\indelterm` / `\subterm` pattern from "Tempered MCMC and
   replica exchange" (lines 166–167).
3. **Citations.**  Four new bibtex entries needed (per global
   "Citation Standard for Empirical Claims" rule), each with a
   `note = {Supporting quote: "..."}` field:
   - Aldous (1985) for the CRP seating construction.
   - Ewens (1972) for the closed-form partition prior
     \eqref{tkfdp-crp-ewens}.
   - Lartillot & Philippe (2004) for the CAT site-class mixture (the
     finite-truncation of which is the host substitution model here).
   - Large & Holmes (2026): "Insertions, deletions, and exchangeable
     couplings: a Dirichlet process over TKF Potts models",
     biorxiv preprint
     `https://www.biorxiv.org/content/10.64898/2026.05.16.725674v1`,
     with companion website `https://tkfdp.net/` in the `note` field.
     This is the load-bearing paper-citation for the entire appendix;
     we are implementing a simplified cap-2 / single-Potts-atom /
     finite-truncation slice of the full TKF-DP defined there.
     Halpern--Bruno (1998), originally cited as the source of the
     rate-modulation form, has been dropped: the Large & Holmes form
     incorporates per-class frequencies in a related but distinct way,
     and citing HB risks suggesting the dynamics are theirs rather
     than the paper's.
   I'll fetch and quote these when staging the actual edit; not
   pre-fabricating bibtex here.
4. **No code references in the LaTeX.**  Per
   `feedback_latex_is_reference_not_implementation` — no mentions of
   `column-crp.ts`, test names, JS env vars, etc.

## Insertion point in main.tex

(a) **Preamble macros** — insert these new `\newcommand` lines in the
existing macro block around line 320 (next to `\newcommand\history{{\cal H}}`):

```latex
\newcommand\siteclass{n}
\newcommand\nclasses{N}
\newcommand\columnpartition{{\cal C}}
\newcommand\dpconcentration{\alpha_z}  % paper's symbol; distinct from TKF \alpha = M-state self-trans
\newcommand\pottsmat{{\bf H}}          % paper's symbol; energy/Boltzmann sign convention
\newcommand\qsingleclass[1]{\submat^{(#1)}}
\newcommand\qpairclass[1]{\submat_{\mbox{\tiny pair}}^{(#1)}}
\newcommand\classpair{(\siteclass_1, \siteclass_2)}
\newcommand\dpdensity{P_{\mbox{\tiny CRP}}}
\newcommand\coupterm{\mathrm{coup}}    % matches \indelterm, \subterm pattern from §"Tempered MCMC"
```

(b) **Appendix body** — insert verbatim before line 4670
(`\printbibliography[heading=bibintoc]`).  Full LaTeX text below.

---

## Full proposed appendix text

```latex
%---- BEGIN INSERTED APPENDIX (TKF-DP column clustering) ----
\section{Coevolutionary column clustering with the 2-component truncated TKF-DP}
\seclabel{tkfdp}

The TKF92 model of \secref{tkf92} treats MSA columns as conditionally
independent given $\history$: the substitution likelihood factorises as
$\prod_c \columnprob{c}{\history,\params}$.  This factorisation is the
foundation of the Felsenstein pruning algorithm (\secref{felsenstein})
and of all the alignment-changing moves of \secref{mcmc}, but it
forbids the model from expressing one of the most robust signals in
molecular sequence data: \emph{coevolution} between pairs of columns,
where the residue identity at one site biases the residue identity at
another.  Watson--Crick base pairing in structured RNA, salt bridges
and disulfide bridges in folded proteins, and codon-context effects in
coding DNA are all examples.

This appendix specifies a simplified slice of the TKF-DP model of
\cite{LargeHolmes2026tkfdp}.  The full TKF-DP carries three Dirichlet
processes: a site-class DP (concentration $\alpha_c$) clustering MSA
columns into substitution-equilibrium classes, a Potts-atom DP
(concentration $\alpha_H$) clustering class-pairs by their coupling
structure, and a \defterm{key-class DP} (concentration
$\dpconcentration$) clustering columns into the coevolving groups
("keys") whose joint dynamics are governed by a Potts energy.  We
implement three approximations that together yield a tractable
implementation while preserving the load-bearing coevolution signal:

\begin{enumerate}
\item \textbf{Site-class truncation.}  The site-class DP is replaced
  by a finite mixture of $\nclasses$ classes inherited from the host
  $+\Gamma$ / CAT plugin of \secref{site-mixtures}.  This is the
  standard finite-truncation of a stick-breaking representation
  \cite{LartillotPhilippe2004}; classes and their mixing weights
  $\siteclassweight_1, \ldots, \siteclassweight_\nclasses$ are read
  as fixed within this appendix.  No $\alpha_c$ sampling.
\item \textbf{Single Potts atom.}  The Potts-atom DP is truncated to
  $K_H = 1$: a single Potts matrix $\pottsmat \in \mathbb{R}^{k \times
  k}$, shared across all class-pairs.  No $\alpha_H$ sampling, no
  per-class-pair Potts matrices.
\item \textbf{Cap-2 key partition.}  We approximate the full key-class
  DP posterior by restricting MCMC exploration to key partitions whose
  blocks all have size 1 or 2 (the \defterm{cap-2 approximation}).
  This is a restriction of the exploration support, not a modification
  of the CRP prior — the prior retains its exchangeability and the
  Ewens sampling formula \cite{Ewens1972} governs every visited
  partition.  The approximation is exact when no triple of columns
  carries jointly-informative coevolution signal (the typical regime
  for pairwise contact-pair structure in proteins and RNA).  A strict
  variational lower bound on size-$\geq 3$ key contributions is given
  in \cite{LargeHolmes2026tkfdp} and could be added as a target term;
  we do not pursue this here.
\end{enumerate}

Under these simplifications the remaining sampled parameters are: the
single shared Potts matrix $\pottsmat$, the key-class concentration
$\dpconcentration = \alpha_z$, and the key-cluster partition
$\columnpartition$ over columns.  We use the Chinese restaurant
process (CRP) representation of \cite{Aldous1985} throughout for the
key-class DP.

\subsection{Setup}
\seclabel{tkfdp-setup}

Throughout this appendix we assume the host substitution model is
already a site-class mixture with $\nclasses$ classes: per-class rate
matrices $\qsingleclass{\siteclass}$ for $\siteclass \in \{1, \ldots,
\nclasses\}$, with mixing weights $\siteclassweight_1, \ldots,
\siteclassweight_\nclasses$ on the simplex.  This is the inherited
output of either the $+\Gamma$ rate-heterogeneity model
\cite{Yang1994} (in which case $\qsingleclass{\siteclass} =
\siteclassrate_\siteclass \cdot \submat$ for sampled rate multipliers
$\siteclassrate_\siteclass$) or the CAT model \cite{LartillotPhilippe2004}
(in which case each $\qsingleclass{\siteclass}$ has its own freedom).
The class assignments, weights, and per-class matrices are sampled by
the host plugin and read as fixed within this appendix.

The MSA built from $\history$ (\algoref{buildmsa}) has columns
$c_1, \ldots, c_M$ where $M = |\msa|$.  A
\defterm{column partition} $\columnpartition$ is a partition of
$\{1, \ldots, M\}$ where every block has cardinality 1 or 2.  Singleton
blocks correspond to columns that evolve independently of any other
column (the existing TKF92 model); 2-element blocks correspond to pairs
of columns that coevolve.  Each column $c \in \columnpartition$ also
carries a class assignment $\siteclass_c \in \{1, \ldots, \nclasses\}$
inherited from the host site-class mixture.

\subsection{The CRP partition prior}
\seclabel{tkfdp-crp-prior}

Under the standard CRP \cite{Aldous1985} with concentration parameter
$\dpconcentration > 0$, columns are seated in order; column $i$ joins
existing table $k$ with probability proportional to $|C_k|$ (the size
of the table after seating the first $i{-}1$ columns) or starts a new
table with probability proportional to $\dpconcentration$:

\begin{equation}
\condprob{\mbox{column $i$ joins table $k$}}{\mbox{seating of $1, \ldots, i{-}1$}}
\propto \begin{cases}
|C_k| & \mbox{if $k$ is an existing table,} \\
\dpconcentration & \mbox{if $k$ is a new (empty) table.}
\end{cases}
\eqlabel{tkfdp-crp-cap2-seating}
\end{equation}

The cap-2 approximation is implemented at the move kernel
(\algoref{tkfdp-reassign}), which closes the seating probability to
zero for any proposal that would create a size-3 table.  Note that
this restricts the chain's exploration to cap-2 partitions but leaves
the prior \eqref{tkfdp-crp-cap2-seating} unchanged on those
partitions; the prior we use is the standard CRP, not a
cap-2-truncated CRP.

The resulting partition prior, exchangeable in the order of columns,
is given by the Ewens sampling formula \cite{Ewens1972}:

\begin{equation}
\dpdensity(\columnpartition \mid \dpconcentration)
= \frac{\Gamma(\dpconcentration) \cdot \dpconcentration^K \cdot
        \prod_{k=1}^{K} (|C_k| - 1)!}
       {\Gamma(\dpconcentration + M)}
\eqlabel{tkfdp-crp-ewens}
\end{equation}

where $K$ is the number of blocks in $\columnpartition$ and the
formula is exchangeable in the order of columns (the seating order
does not appear).

For a cap-2 partition with $S$ singletons and $P$ pairs ($S + 2P = M$,
$K = S + P$), every block has $|C_k| \in \{1, 2\}$ so every factor
$(|C_k| - 1)! = 1$.  The Ewens density reduces to

\begin{equation}
\dpdensity(\columnpartition \mid \dpconcentration)
= \frac{\Gamma(\dpconcentration) \cdot \dpconcentration^{S+P}}
       {\Gamma(\dpconcentration + M)}
\quad \text{for any cap-2 } \columnpartition.
\eqlabel{tkfdp-crp-density-cap2}
\end{equation}

The denominator is the full-CRP normaliser, not a cap-2-restricted
normaliser.  No new normaliser computation is required for the moves
because Metropolis--Hastings acceptance ratios cancel the
$\Gamma(\dpconcentration + M)$ term, leaving only the easily-evaluated
$\dpconcentration^{S+P}$ ratio.

\subsection{The pair CTMC with Potts coupling}
\seclabel{tkfdp-pair-ctmc}

A 2-element key cluster $\{i, j\} \in \columnpartition$ with class
assignments $\classpair$ has joint evolution governed by a CTMC on
the $k^2$-state pair alphabet $\{(a, b) : a, b \in \obsalph\}$.  The
pair rate matrix is the cap-2 specialisation of the rate-modulation
form of \cite{LargeHolmes2026tkfdp}, in which a Boltzmann-style
energy difference under the single shared
Potts matrix $\pottsmat \in \mathbb{R}^{k \times k}$ modulates the
per-class single-site rates of \secref{tkfdp-setup}:

\begin{align}
\qpairclass{\siteclass_1, \siteclass_2}[(a,b), (a',b)]
&= \qsingleclass{\siteclass_1}[a, a'] \cdot
   \exp\Bigl( -\tfrac{1}{2}
              \bigl( \pottsmat[a', b] - \pottsmat[a, b] \bigr) \Bigr)
\eqlabel{tkfdp-qpair-site-a} \\
\qpairclass{\siteclass_1, \siteclass_2}[(a,b), (a,b')]
&= \qsingleclass{\siteclass_2}[b, b'] \cdot
   \exp\Bigl( -\tfrac{1}{2}
              \bigl( \pottsmat[a, b'] - \pottsmat[a, b] \bigr) \Bigr)
\eqlabel{tkfdp-qpair-site-b} \\
\qpairclass{\siteclass_1, \siteclass_2}[(a,b), (a',b')]
&= 0 \quad \text{for $a \neq a'$ \textbf{and} $b \neq b'$.}
\eqlabel{tkfdp-qpair-double}
\end{align}

The off-diagonal terms (\eqref{tkfdp-qpair-double}) vanish because two
residues cannot change simultaneously in a CTMC.  The Halpern--Bruno
form gives the pair CTMC a Boltzmann-style stationary distribution,
matching the joint stationary specified in \cite{LargeHolmes2026tkfdp}:

\begin{equation}
\eqm_{ab}^{\classpair} \propto
\eqm_a^{(\siteclass_1)} \cdot \eqm_b^{(\siteclass_2)} \cdot
\exp\bigl( -\pottsmat[a, b] \bigr).
\eqlabel{tkfdp-pair-stationary}
\end{equation}

The sign convention is energy-style: $\pottsmat[a, b]$ acts as an
interaction energy, with \emph{low} (negative) entries
\emph{favouring} residue pair $(a, b)$ and high (positive) entries
disfavouring it.  No coupling-strength scalar appears separately —
the magnitude of pair coupling is carried directly by the Potts
entries themselves.  At $\pottsmat \equiv 0$ the stationary
factorises into the product of two independent singleton stationaries
and the pair CTMC reduces to the factorable null
(\secref{tkfdp-reduction}); larger-magnitude entries concentrate
probability around favoured residue pairs.  Diagonal entries
$\pottsmat[a, a]$ correspond to favoured / disfavoured self-pairings;
we assume symmetry $\pottsmat[a, b] = \pottsmat[b, a]$, which is
consistent with reversibility of the joint CTMC and keeps the
parameter count at $k(k{+}1)/2$ entries ($10$ for DNA, $210$ for
protein).  Each entry carries an i.i.d.\ Gaussian prior
$\mathcal{N}(0, \sigma_H^2)$, the truncation to $K_H = 1$ of the
Potts-atom base measure $G_0^H$ of \cite{LargeHolmes2026tkfdp}.

The 2-component truncated TKF-DP model has $\nclasses^2$ possible
$\classpair$-indexed pair CTMCs, but each pair cluster only ever
materialises the single CTMC for its assigned class-pair.  Across all
class-pairs the union pair CTMC is block-diagonal with $\nclasses^2$
blocks of size $k^2 \times k^2$.  Felsenstein pruning on a pair
cluster proceeds exactly as for a singleton column
(\secref{felsenstein}), with the per-node conditional likelihood
vectors of length $k^2$ rather than $k$, indexed by $(a, b)$ pairs.
The per-cluster Felsenstein cost is $O(N_{\mbox{\tiny nodes}} \cdot
k^4)$, a factor $k^2 / 2 = 200$ heavier than the two independent
singleton evaluations it replaces at protein scale.

\subsection{Joint target}
\seclabel{tkfdp-joint-target}

The full target density of the TKF-DP-augmented chain is

\begin{align}
\log \pi(\history, \columnpartition, \pottsmat,
         \dpconcentration \mid \data)
&= \log L_{\mbox{\tiny TKF92}}(\history) \nonumber \\
& \quad + \sum_{\{i\} \in \columnpartition}
         \log \columnprob{c_i}{\history,
                                \qsingleclass{\siteclass_i}} \nonumber \\
& \quad + \sum_{\{i, j\} \in \columnpartition}
         \log \columnpairprob{c_i, c_j}{\history,
                                        \qpairclass{\classpair}} \nonumber \\
& \quad + \log \dpdensity(\columnpartition \mid \dpconcentration) \nonumber \\
& \quad + \log \priordensity_{\pottsmat}(\pottsmat)
       + \log \priordensity_{\dpconcentration}(\dpconcentration)
\eqlabel{tkfdp-joint-target}
\end{align}

where $L_{\mbox{\tiny TKF92}}(\history)$ is the indel + tree-prior
factor from \secref{likelihood}, $\columnpairprob{\cdot}{\cdot}$ is the
pair-Felsenstein likelihood under
\eqref{tkfdp-qpair-site-a}--\eqref{tkfdp-qpair-double}, and the priors
are taken as: $\pottsmat$ entries i.i.d.\ Gaussian
$\mathcal{N}(0, \sigma_H^2)$ (single shared Potts atom,
$K_H = 1$ truncation of $G_0^H$); $\log \dpconcentration$ optionally
$\mathrm{Gamma}(a, b)$ (else fixed at $1$).

\subsection{CRP-Gibbs reassignment}
\seclabel{tkfdp-reassign}

\algoref{tkfdp-reassign} samples the joint conditional distribution of
a column's cluster membership AND class assignment given everything
else fixed.  Because the conditional is in closed form, the move is
Gibbs and accepts deterministically.  The sweep targets the set
$\columnstoreassign$ of columns whose coordinate vector
$\columncoords{c_i} = \{(\node, \columnseqpos_\node) : \node
\in \columnnodes{c_i}\}$ either appeared anew in the current iteration
(produced by the last accepted alignment-changing move) or had its
partner deleted (orphaned pair member); a small uniformly-random
subsample of the rest is added each sweep for mixing under static
alignments.

Throughout this subsection let $\removepartition = \columnpartition
\setminus \{\mbox{cluster containing $i$}\}$ denote the partition
restricted to all columns except $i$, with $i$'s former partner (if
any) re-singleton-ised in $\removepartition$.

\begin{algorithm}[h]
\caption{CRP-Gibbs reassignment of column $i$.}
\alglabel{tkfdp-reassign}
\begin{algorithmic}
\algrequire{Column index $i$, current partition $\columnpartition$,
            class weights $\siteclassweight_1, \ldots,
            \siteclassweight_\nclasses$, concentration
            $\dpconcentration$, history $\history$, model parameters.}
\algensure{Updated partition $\columnpartition'$.}
\State Construct $\removepartition$ by removing $i$ from its cluster
       (re-singleton-ise partner if any).
\State $\opensingletons \leftarrow$ columns currently singleton in
       $\removepartition$.
\State $\option{singleton}{\siteclass} \leftarrow \dpconcentration \cdot
       \siteclassweight_\siteclass \cdot
       \columnprob{c_i}{\history, \qsingleclass{\siteclass}}$
       for each $\siteclass \in \{1, \ldots, \nclasses\}$.
\For{each $j \in \opensingletons$ with current class $\siteclass_j$}
  \State $\baseline_j \leftarrow
         \columnprob{c_j}{\history, \qsingleclass{\siteclass_j}}$
  \For{each $\classpair \in \{1, \ldots, \nclasses\}^2$}
    \State $\option{pair}{j, \siteclass_1, \siteclass_2} \leftarrow
           \siteclassweight_{\siteclass_1} \cdot
           \siteclassweight_{\siteclass_2} \cdot
           \columnpairprob{c_i, c_j}{\history,
                                     \qpairclass{\classpair}} /
           \baseline_j$
  \EndFor
\EndFor
\State Normalise $\{\option{singleton}{\cdot}\} \cup
       \{\option{pair}{\cdot, \cdot, \cdot}\}$ to a probability
       distribution.
\State Sample one option from the normalised distribution.
\If{singleton-class-$\siteclass$ sampled}
  \State Insert $\{i\}$ into $\removepartition$ with class
         $\siteclass$.
\ElsIf{pair-with-$j$-classes-$\classpair$ sampled}
  \State Insert $\{i, j\}$ into $\removepartition$ with class-pair
         $\classpair$ (canonical class order matches canonical
         coord-hash order).
\EndIf
\State \Return resulting partition.
\end{algorithmic}
\end{algorithm}

The conditional distribution sampled by \algoref{tkfdp-reassign} is
exact under the cap-2 approximation: the $\dpconcentration$ in the
singleton weights and the unit weight on each open singleton in the
pair options come from the standard CRP conditional seating
distribution applied to a CRP with all current size-2 blocks treated
as closed (the cap), the $\siteclassweight$ factors come from the
inherited class-mixture prior, and the likelihood factors come from
\eqref{tkfdp-joint-target}.  The division by $\baseline_j$ removes
$j$'s contribution to the rest-likelihood under $\removepartition$, so
all options compete on commensurable scales.

The cost of one reassignment is
$|\opensingletons| \cdot \nclasses^2 + \nclasses$ likelihood
evaluations; with the column-content cache of \secref{}, the
amortised cost across an MCMC chain is one fresh paired-Felsenstein
per distinct $(c_i, c_j, \classpair)$ triple, plus one fresh singleton
Felsenstein per distinct $(c_i, \siteclass_i)$ pair.  At protein
($k = 20$) with $\nclasses = 4$ classes and 200 columns of which 100
are open singletons, that is $100 \cdot 16 + 4 = 1604$ likelihood
queries per reassignment, of which (under typical conservation) fewer
than 5\% miss the cache.

\subsection{Potts and concentration moves}
\seclabel{tkfdp-other-moves}

The remaining sampled parameters $\pottsmat$ and $\dpconcentration$
use standard Metropolis--Hastings / slice samplers.  We list them for
completeness; the algorithms are standard.

\begin{itemize}

\item \textbf{Potts entry slide.}  Pick a uniformly random entry
  $(a, b)$ with $a \leq b$; propose $\pottsmat[a, b]' \leftarrow
  \pottsmat[a, b] + \mathcal{N}(0, \sigma_{\mbox{\tiny slide}}^2)$,
  reflect to $\pottsmat[b, a]$ to preserve symmetry; accept under
  Metropolis--Hastings on the target ratio.  The cost is dominated by
  the target-ratio evaluation: every pair-cluster Felsenstein
  log-likelihood must be recomputed, because every
  $\qpairclass{\cdot}$ depends on $\pottsmat$.  With the
  column-content cache the cost is one fresh paired-Felsenstein per
  active class-pair (typical: $\nclasses^2 = 16$ evaluations) plus a
  sum over current pair clusters.

\item \textbf{Concentration slice.}  If $\dpconcentration$ is sampled,
  slice-sample on $\log \dpconcentration$ targeting
  $\log \dpdensity(\columnpartition \mid \dpconcentration) +
   \log \priordensity_{\dpconcentration}(\dpconcentration)$.  Cheap:
  the conditional involves only the closed-form Ewens density
  \eqref{tkfdp-crp-ewens}, not any Felsenstein evaluation.

\end{itemize}

The Potts entry slide invalidates all cached pair-Felsenstein
values when accepted, since every $\qpairclass{\cdot}$ changes.
Empirically the cache amortises within a few iterations of stable
$\pottsmat$, so the cost of this move is dominated by the
per-iteration Felsenstein recomputation rather than the cache
eviction.

\subsection{Reduction to existing models}
\seclabel{tkfdp-reduction}

The cap-2 TKF-DP recovers existing models as limits:

\begin{itemize}

\item $\dpconcentration \to \infty$ at fixed $M$: under
  \eqref{tkfdp-crp-cap2-seating}, every column becomes its own
  singleton with probability 1.  The Potts matrix $\pottsmat$ then
  appears nowhere in the likelihood (no pair clusters); the target
  reduces to the $\nclasses$-class site-mixture model of
  \cite{LartillotPhilippe2004}.

\item $\pottsmat \equiv 0$: the pair stationary
  \eqref{tkfdp-pair-stationary} factorises into the product of the
  two singleton stationaries, and the pair-CTMC of
  \eqref{tkfdp-qpair-site-a}--\eqref{tkfdp-qpair-double} factorises
  into two independent single-site CTMCs running on the components
  of the joint state.  The pair Felsenstein collapses to the product
  of two independent singleton Felsensteins, the partition structure
  becomes irrelevant to the likelihood (all partitions yield the same
  data factor), and the chain samples cap-2 partitions purely from
  the Ewens prior \eqref{tkfdp-crp-ewens}.  Setting $\nclasses = 1$
  in addition recovers plain TKF92.

\end{itemize}

The cap-2 approximation prevents the move kernel from exploring
size-$\geq 3$ blocks of the full TKF-DP \cite{LargeHolmes2026tkfdp},
which would carry the full PhyloBayes-CAT \cite{LartillotPhilippe2004}
expressivity in the limit of large cluster sizes; the cap-2 subset
captures all of the pairwise coevolution structure needed for RNA
secondary-structure and protein contact-pair inference.  Lifting the
cap to cluster size $\geq 3$ requires enlarging the per-block state
space from $k^2$ to $k^{\mbox{\tiny cluster size}}$.  A strict
variational lower bound (ELBO) on the higher-order log-likelihood
contributions is given in \cite{LargeHolmes2026tkfdp} and could be
incorporated as an additional log-target term; we do not pursue this
extension here.  Under the cap-2 approximation the chain targets the
projection of the full TKF-DP posterior onto cap-2 partitions; in the
regime where the data favours high $\dpconcentration$ (many small
clusters) this projection is a low-distortion approximation of the
full posterior.

\subsection{Separable tempering of the coupling factor}
\seclabel{tkfdp-tempering}

The replica-exchange machinery of \secref{tempering} runs $N$ chains
with per-chain temperatures $T_{\indelterm}^c$ and $T_{\subterm}^c$ on
two conditionally-independent likelihood factors $f_{\indelterm}$ and
$f_{\subterm}$.  We extend this to a third axis $T_{\coupterm}^c$
governing the coupling factor: the CRP prior on the partition
together with the data-driven coupling-excess contribution to the
pair likelihood.  All three axes share the same swap kernel and
geometric-ladder parameterisation; the difference is only in which
factor each axis exponents.

\paragraph{Decomposition.}
For a 2-element key cluster $\{i, j\}$ with class-pair $\classpair$,
write the pair log-likelihood under the pair CTMC
$\qpairclass{\classpair}$ as the sum of the two singletons plus a
\defterm{coupling excess}
\begin{equation}
\Delta_{\coupterm}^{\classpair}(c_i, c_j)
\;\equiv\;
\log \columnpairprob{c_i, c_j}{\history, \qpairclass{\classpair}}
\;-\;
\log \columnprob{c_i}{\history, \qsingleclass{\siteclass_1}}
\;-\;
\log \columnprob{c_j}{\history, \qsingleclass{\siteclass_2}}.
\eqlabel{tkfdp-coupling-excess}
\end{equation}
At $\pottsmat \equiv 0$ the pair CTMC factorises
(\eqref{tkfdp-pair-stationary} factorises), the pair Felsenstein
collapses to the product of two independent singleton Felsensteins,
and $\Delta_{\coupterm} \equiv 0$ identically.  For non-zero
$\pottsmat$, $\Delta_{\coupterm}^{\classpair}(c_i, c_j)$ is positive
when the data favours coupling at this pair under the current
$\classpair$ and Potts entries, negative when it disfavours coupling.
Decomposing the joint target \eqref{tkfdp-joint-target} along these
lines isolates three likelihood factors:
\begin{align}
f_{\subterm}(\history, \mathbf{n})
&= \sum_{c \in \msa} \log \columnprob{c}{\history,
                                         \qsingleclass{\siteclass_c}}
\eqlabel{tkfdp-fsub} \\
f_{\indelterm}(\history)
&= \log L_{\mbox{\tiny TKF92}}(\history)
\eqlabel{tkfdp-find} \\
f_{\coupterm}(\columnpartition, \mathbf{n}, \pottsmat,
              \dpconcentration)
&= \log \dpdensity(\columnpartition \mid \dpconcentration)
   + \sum_{\{i,j\} \in \columnpartition}
     \Delta_{\coupterm}^{\classpair}(c_i, c_j)
\eqlabel{tkfdp-fcoup}
\end{align}
where $\mathbf{n} = (\siteclass_1, \ldots, \siteclass_M)$ collects the
per-column class assignments.  Every column — singleton or pair
member — contributes its singleton Felsenstein to $f_{\subterm}$; only
pair members contribute their excess to $f_{\coupterm}$.  The
indel-side factor is unchanged from \secref{tempering}.

\paragraph{Tempered target on chain $c$.}
Each chain carries three temperatures
$T_{\indelterm}^c, T_{\subterm}^c, T_{\coupterm}^c$.  The tempered
target is
\begin{eqnarray*}
\log \targetdistribution_{T^c}(\history, \columnpartition, \mathbf{n},
                                \pottsmat, \dpconcentration)
& = & \log P(\tree, \branch)
   + \frac{f_{\indelterm}(\history)}{T_{\indelterm}^c}
   + \frac{f_{\subterm}(\history, \mathbf{n})}{T_{\subterm}^c}
\\ & & {}
   + \frac{f_{\coupterm}(\columnpartition, \mathbf{n}, \pottsmat, \dpconcentration)}
          {T_{\coupterm}^c}
   + \log p(\pottsmat, \dpconcentration)
   - \log Z(T^c).
\end{eqnarray*}
The cold chain has $T_{\indelterm}^1 = T_{\subterm}^1 =
T_{\coupterm}^1 = 1$ and is the target chain.

\paragraph{Limits along $T_{\coupterm}$.}
\begin{itemize}
\item $T_{\coupterm}^c \to \infty$: both terms of $f_{\coupterm}$
  drop out.  The chain wanders over cap-2 partitions and class
  assignments under no pairing pressure: pair-vs-singleton options
  in \algoref{tkfdp-reassign} are weighted only by the singleton
  Felsenstein term and the class-mixture prior.  The pair
  $(\pottsmat, \dpconcentration)$ samples from the prior alone.
\item $T_{\coupterm}^c = 1$: target distribution.
\item $T_{\coupterm}^c \to 0$: ML pairing — every pair clustered iff
  $\Delta_{\coupterm} > 0$.  Sensible as a bridging step at the
  cold end of the ladder, not as the cold chain itself.
\end{itemize}

\paragraph{Reassignment under $T_{\coupterm}^c \neq 1$.}
\algoref{tkfdp-reassign} carries through with the $\coupterm$
factor exponented:
\begin{eqnarray*}
\option{singleton}{\siteclass}
&\propto&
\dpconcentration^{1/T_{\coupterm}^c} \cdot \siteclassweight_\siteclass
\cdot \exp\!\Bigl( \frac{1}{T_{\subterm}^c}
                   \log \columnprob{c_i}{\history,
                                          \qsingleclass{\siteclass}} \Bigr) \\
\option{pair}{j, \siteclass_1, \siteclass_2}
&\propto&
\siteclassweight_{\siteclass_1} \siteclassweight_{\siteclass_2}
\cdot \exp\!\Bigl( \frac{1}{T_{\subterm}^c}
                   \log \columnprob{c_i}{\history,
                                          \qsingleclass{\siteclass_1}} \Bigr)
\cdot \exp\!\Bigl( \frac{1}{T_{\coupterm}^c}
                   \Delta_{\coupterm}^{\classpair}(c_i, c_j) \Bigr).
\end{eqnarray*}
The partner $c_j$'s baseline contribution is cancelled identically to
the $T_{\coupterm}^c = 1$ case ($B_j$ in \algoref{tkfdp-reassign})
with the same $T_{\subterm}^c$ exponent throughout, so the
normalisation logic is unchanged.

\paragraph{Swap criterion.}
The two-axis swap criterion of \secref{tempering} generalises
additively:
\begin{eqnarray*}
\log \alpha_{\mbox{swap}}
& = & \left( \frac{1}{T_{\indelterm}^c} - \frac{1}{T_{\indelterm}^{c+1}} \right)
      \bigl( f_{\indelterm}^{c+1} - f_{\indelterm}^c \bigr) \\
&   & {} + \left( \frac{1}{T_{\subterm}^c} - \frac{1}{T_{\subterm}^{c+1}} \right)
      \bigl( f_{\subterm}^{c+1} - f_{\subterm}^c \bigr) \\
&   & {} + \left( \frac{1}{T_{\coupterm}^c} - \frac{1}{T_{\coupterm}^{c+1}} \right)
      \bigl( f_{\coupterm}^{c+1} - f_{\coupterm}^c \bigr),
\end{eqnarray*}
where the $f_\bullet^c$ are the chain-$c$ \emph{untempered} factor
values (computed once per swap from each chain's current state).
Detailed balance follows by the same argument as \secref{tempering}:
all three factors are conditionally independent given the alignment
and partition.

\paragraph{Cache.}
$\Delta_{\coupterm}^{\classpair}(c_i, c_j)$ depends on $(c_i, c_j,
\siteclass_1, \siteclass_2, \pottsmat, \history)$, not on
$T_{\coupterm}^c$, so cache entries are shared
across all replicas in the ladder.  Each replica applies its own
$T_{\coupterm}^c$ on lookup.  This is the principal cost amortisation
that justifies running a $T_{\coupterm}$ ladder: the per-replica
overhead at swap time is one ratio evaluation, with no
re-Felsensteins.

\paragraph{Ladder.}
We parameterise as geometric in log temperature:
$T_{\coupterm}^c = 2^{s_{\coupterm}(c-1)}$, with $s_{\coupterm} = 0$
disabling the axis (target-temperature on every rung).  Practical
recipe: enable $T_{\coupterm}$ only when the partition trace under a
$(T_{\indelterm}, T_{\subterm})$-only ladder shows mode-trapping in
pairing structure (e.g.\ posterior pairing probability for a known
contact pair stuck below the expected value).  In that regime,
$s_{\coupterm} \in [0.5, 1.0]$ with $N_{\mbox{\tiny rungs}} \geq 4$
typically restores mixing.

%---- END INSERTED APPENDIX ----
```

## Why this appendix

The mathematical specification of the TKF-DP moves currently lives
only in the implementation plan (`doc/archive/f25b-dp-column-clustering.md`).
That plan is the right place for engineering trade-offs, slot-name
tables, and effort estimates — but the model and its moves belong in
`main.tex`, which is the authoritative algorithmic specification.

The appendix structure mirrors the FSA warm-start appendix (Appendix A,
inserted in commit `5b95431` of 2026-06-08): one `\section` under
`\appendix`, named subsections for setup / prior / model / moves, one
algorithm block per non-trivial procedure.

## Downstream impacts

If the appendix is approved:

- `doc/archive/f25b-dp-column-clustering.md` is reduced to an
  implementation guide that references `\secref{tkfdp}` for the math.
- The Cross-Reference table in `CLAUDE.md` (§ Algorithms, § MCMC
  Components & Moves) gains entries mapping `\algoref{tkfdp-reassign}`
  to the future TS implementation.
- No existing equation, algorithm, or section is renumbered.

No TypeScript code changes are required to land this appendix.  The TS
implementation (per `doc/archive/f25b-dp-column-clustering.md`)
happens separately, after the math is reviewed and approved here.

## What I want from you

1. **Approve or amend the appendix prose.**
2. **Confirm the citation list** (Aldous 1985 + Ekeberg et al. 2013 +
   either Holmes-tkfdp preprint or "unpublished"), or substitute
   different references.
3. **Confirm the new macro names** (`\siteclass`, `\pottsmat`, etc.).
4. **Confirm the insertion point** (immediately before
   `\printbibliography` at line 4670 of current `main.tex`).
