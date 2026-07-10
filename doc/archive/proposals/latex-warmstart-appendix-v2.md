# Proposal v2: LaTeX appendix for the FSA warm-start algorithm

Supersedes `latex-warmstart-appendix.md`.  Reflects the citation work
of 2026-06-08 (the Hirschberg / Tarnas-Hughey / Miklós-Meyer discussion
that the user and I worked through together).

## Decisions confirmed

1. **Structure:** add a single new `\appendix` block immediately before
   `\printbibliography` (currently line 4060 of `main.tex`).  No existing
   prose touched.
2. **Citations:** Hirschberg 1975 (existing), Tarnas-Hughey 1998 (NEW),
   Miklós-Meyer 2005 (existing), Bradley et al. 2009 (NEW),
   Schwartz-Pachter 2007 (NEW), Gascuel 1997 (NEW), Fitch 1971 (NEW).
   Felsenstein 1981 dropped (not directly used by warm-start).
3. **Algorithm-block density:** one `\begin{algorithm}` per named
   function, matching the simulator-section style.
4. **New macros allowed.**
5. **No JAX/Rust/WGSL implementation notes.**

## Insertion point in main.tex

Insert immediately before line 4060 (`\printbibliography...`):

```latex
%---- BEGIN INSERTED APPENDIX (warm-start) ----
\appendix
\section{Initial alignment and tree from unaligned sequences (FSA warm-start)}
\seclabel{warmstart}

... (full text below) ...

%---- END INSERTED APPENDIX ----
\printbibliography[heading=bibintoc]
\printindex
```

No line currently in main.tex is modified or removed.

---

## Part A — New bibtex entries

To be added to `refs.bib` after the existing `MiklosMeyer2005` entry.

```bibtex
@article{TarnasHughey1998,
  author    = "Tarnas, C. and Hughey, R.",
  title     = "Reduced space hidden {M}arkov model training",
  journal   = "Bioinformatics",
  volume    =  14,
  number    =  5,
  pages     = "401--406",
  year      =  1998,
  doi       = "10.1093/bioinformatics/14.5.401",
  note      = {Supporting quote (abstract): ``Complete forward-backward
               (Baum-Welch) hidden Markov model training cannot take
               advantage of the linear space, divide-and-conquer
               sequence alignment algorithms because of the
               examination of all possible paths rather than the single
               best path. \,[\ldots]\, [Our] checkpoint-based approach
               that reduced memory from $O(mn)$ to $O(m\sqrt{n})$ with
               only a 10\% slowdown for small $m$ and $n$.''  The
               recursive embedded-checkpoint variant achieves
               $O(M\log L)$ memory and $O((\log L+1) L M T_{\max})$
               time, the same complexity envelope as our row-split
               D\&C of \secref{warmstart-meyer-miklos}.  Tarnas \&
               Hughey's "cannot take advantage" refers specifically to
               Hirschberg's split-at-the-optimal-cell trick (which has
               no analogue in sum-product FB).  Cited as the canonical
               prior result for linear-space FB; we adopt their
               complexity bound and credit them with the achievement,
               and adopt a structurally distinct D\&C presentation
               whose recursive-tree dispatch exposes more parallelism
               than TH's sequentially-chained right-to-left segment
               processing.}
}

@article{BradleyEtAl2009,
  author    = "Bradley, Robert K. and Roberts, Adam and Smoot, Michael
               and Juvekar, Sudeep and Do, Jaeyoung and Dewey, Colin
               and Holmes, Ian and Pachter, Lior",
  title     = "{F}ast {S}tatistical {A}lignment",
  journal   = "PLOS Computational Biology",
  volume    =  5,
  number    =  5,
  pages     = "e1000392",
  year      =  2009,
  doi       = "10.1371/journal.pcbi.1000392",
  note      = {Supporting quote (abstract): ``We describe a new
               program for the alignment of multiple biological
               sequences that is both statistically motivated and
               fast enough for problem sizes that arise in practice.
               \,[\ldots]\, [FSA produces] alignments accompanied by
               estimates of the alignment accuracy and uncertainty
               for every column and character of the alignment.''
               Cited in \secref{warmstart} as the source of the
               per-column reliability convention (FSA's accuracy /
               sensitivity / specificity / certainty / consistency
               quality measures) and the framing of MSA construction
               as a posterior-decoding problem driven by per-pair
               match probabilities, which underpins the FSA warm-start
               we use.}
}

@article{SchwartzPachter2007,
  author    = "Schwartz, Ariel S. and Pachter, Lior",
  title     = "Multiple alignment by sequence annealing",
  journal   = "Bioinformatics",
  volume    =  23,
  number    =  2,
  pages     = "e24--e29",
  year      =  2007,
  doi       = "10.1093/bioinformatics/btl311",
  note      = {Supporting quote (abstract): ``We introduce a novel
               approach to multiple alignment that is based on an
               algorithm for rapidly checking whether single matches
               are consistent with a partial multiple alignment.
               This leads to a sequence annealing algorithm, which is
               an incremental method for building multiple sequence
               alignments one match at a time.''  Cited in
               \secref{warmstart-amap} as the source of the
               sequence-annealing AMAP algorithm: greedily merge the
               highest-posterior pair-match column candidates,
               maintaining a partial multiple alignment via
               union-find on (sequence, residue) leaves and rejecting
               merges that would cycle the column DAG.}
}

@article{Gascuel1997,
  author    = "Gascuel, O.",
  title     = "{BIONJ}: an improved version of the {NJ} algorithm
               based on a simple model of sequence data",
  journal   = "Molecular Biology and Evolution",
  volume    =  14,
  number    =  7,
  pages     = "685--695",
  year      =  1997,
  doi       = "10.1093/oxfordjournals.molbev.a025808",
  note      = {Supporting quote (abstract): ``We propose an improved
               version of the neighbor-joining (NJ) algorithm of
               Saitou and Nei.  This new algorithm, BIONJ, follows
               the same agglomerative scheme as NJ.''  Distinguishing
               feature: BIONJ tracks a simple first-order model of
               the variances and covariances of the pairwise distance
               estimates, which improves topological accuracy when
               substitution rates vary across lineages.  Cited in
               \secref{warmstart-bionj} as the tree-build step of the
               warm-start pipeline.}
}

@article{Fitch1971,
  author    = "Fitch, W. M.",
  title     = "Toward defining the course of evolution: minimum
               change for a specified tree topology",
  journal   = "Systematic Zoology",
  volume    =  20,
  number    =  4,
  pages     = "406--416",
  year      =  1971,
  doi       = "10.2307/2412116",
  note      = {Supporting quote (introducing minimum-change scoring):
               ``Trees are scored (evaluated) by using a simple
               algorithm to determine how many `steps' (evolutionary
               transitions) are required to explain the distribution
               of each character.''  Cited in \secref{warmstart-fitch}
               for the canonical postorder--preorder small-parsimony
               algorithm, here applied to the boolean
               presence-vs-absence character at each MSA column to
               impute internal-node sequence membership.}
}
```

---

## Part B — Sample subsection (fully drafted)

Below is the proposed text for `\subsection{Linear-space Forward-Backward via divide and conquer}`.  This is the most subtle of the nine subsections — if the style works here, it will work for the simpler ones.

```latex
\subsection{Linear-space Forward-Backward via divide and conquer}
\seclabel{warmstart-meyer-miklos}
\index{\fbcheckpoint}

For long sequence pairs $(\seq_x, \seq_y)$ the dense Forward-Backward
matrix of $\jointpairhmm$ has $O(\len_x \cdot \len_y \cdot
|\states|)$ cells, which exceeds practical memory budgets when
$\len_x, \len_y$ run into the thousands.  We compute the same outputs
($\fbq$, $N$, $W$, sparse match posteriors above threshold
$\eps$) in $O(\len_y \cdot |\states| \cdot \log \len_x)$ memory
by a Hirschberg-style divide-and-conquer (\citet{Hirschberg1975})
applied to the FB recursion.

\subsubsection*{Algorithm: \fbcheckpoint}

Let $\fbstrip$ denote a one-strip Forward pass over rows
$[i_0, i_1]$ that takes the boundary row $F[i_0]$ as input and
returns only the final row $F[i_1]$ in $O(\len_y \cdot |\states|)$
memory.  Let $\fbstripback$ be the symmetric Backward strip.  The
recursive procedure is:

\begin{algorithm}
\caption{$\fbcheckpoint(i_0, i_1, F[i_0], B[i_1])$}
\alglabel{fbcheckpoint}
\index{\fbcheckpoint}
\algrequire{Row range $[i_0, i_1]$, boundary rows $F[i_0]$ and $B[i_1]$,
parameters $\params$, posterior threshold $\eps$, base-case cell budget $C$}
\algensure{Accumulates contributions to global state ($\fbq$ via $F[i_1]$,
counts $N$ and $W$, sparse match posteriors above $\eps$) for the strip
$[i_0, i_1]$.  Returns nothing.}
\begin{algorithmic}[1]
\If{$(i_1 - i_0)(\len_y + 1) \le C$}
  \State Materialise full FB on $[i_0, i_1]$ using $F[i_0]$ as Forward
         boundary and $B[i_1]$ as Backward boundary
  \State Aggregate per-cell posteriors into $N$, $W$, and sparse
         matchPost (entries above $\eps$ only)
  \State \Return
\EndIf
\State $i_{\text{cut}} \gets \lfloor (i_0 + i_1) / 2 \rfloor$
\State $F[i_{\text{cut}}] \gets \fbstrip(F[i_0], i_0, i_{\text{cut}})$
       \Comment{covers rows $[i_0, i_{\text{cut}}]$}
\State $B[i_{\text{cut}}] \gets \fbstripback(B[i_1], i_{\text{cut}}, i_1)$
       \Comment{covers rows $[i_{\text{cut}}, i_1]$}
\State $\fbcheckpoint(i_0, i_{\text{cut}}, F[i_0], B[i_{\text{cut}}])$
\State $\fbcheckpoint(i_{\text{cut}}, i_1, F[i_{\text{cut}}], B[i_1])$
\end{algorithmic}
\end{algorithm}

The top-level call is $\fbcheckpoint(0, \len_x, F_{\text{init}},
B_{\text{init}})$ where $F_{\text{init}}$ has only the start-state
entry set to $1$ and $B_{\text{init}}$ has only the end-state entry
set to $1$ (both in log space, with $\log 1 = 0$ and other entries
at $-\infty$).  $\fbq = \log F[\len_x][\fin]$ falls out of the very
first strip pass and is materialised before any recursion.

\subsubsection*{Complexity (memory and time)}

The recurrence for total work in the strip computation is
$T(L) = L + 2T(L/2)$, which solves to $T(L) = O(L \log L)$.  Each
unit of work costs $O(\len_y \cdot |\states| \cdot T_{\max})$ cell
operations (the per-row DP cost), so
$$
T_{\fbcheckpoint} = O(\len_x \cdot \len_y \cdot |\states| \cdot T_{\max} \cdot \log \len_x).
$$
The recursion depth is $\log_2 \len_x$, and each stack frame holds
two boundary rows of size $O(\len_y \cdot |\states|)$.  Boundary
rows passed in from a parent are referenced rather than copied, so
the maximum number of simultaneously-live unique rows is bounded
by $2 \log_2 \len_x$, giving memory
$$
M_{\fbcheckpoint} = O(\len_y \cdot |\states| \cdot \log \len_x).
$$

\subsubsection*{Constant-factor argument (responsibility split)}

The leading constant of the time bound is $1$, not $2$.  At each
recursive call, $\fbstrip$ covers rows $[i_0, i_{\text{cut}}]$ and
$\fbstripback$ covers rows $[i_{\text{cut}}, i_1]$; the two row
ranges are disjoint and together cover $[i_0, i_1]$ exactly once.
The recurrence $T(L) = L + 2T(L/2)$ counts the union (size $L$),
not the sum (which would be $2L$).  A reader who substitutes
$T(L) = 2L + 2T(L/2)$ obtains $T(L) = 2L\log L$, off by a factor
of $2$ from the true bound.

\subsubsection*{Relation to prior work}

\textbf{Hirschberg's original D\&C} (\citealp{Hirschberg1975}) finds
the cell on the midpoint row through which the OPTIMAL alignment
passes (argmax of $F[i_{\text{cut}}, j] + B[i_{\text{cut}}, j]$) and
recurses on two strictly smaller subproblems.  This trick fails for
sum-product FB because there is no single optimal path: every cell's
posterior matters, so the bottom half cannot be restricted to columns
beyond the midpoint column.  $\fbcheckpoint$ does NOT use Hirschberg's
optimal-cell trick; it splits at the midpoint ROW and pays a
$\log \len_x$ time penalty in exchange for the memory saving.

\textbf{Tarnas \& Hughey 1998}
(\citealp{TarnasHughey1998})
achieve the same $O(M \log L)$ memory and the same
$O(L \log L)$ time as $\fbcheckpoint$ via a structurally different
approach: \emph{embedded checkpointing}.  Forward stores
$O(L^{1/k})$ checkpoint rows up front; Backward streams right to left
through $L^{(k-1)/k}$-long fields; when Backward enters a field, the
Forward values within it are recomputed from the left checkpoint, with
the recomputation itself using embedded checkpointing at the next
level (recursion depth $k = \log L$).  Tarnas \& Hughey explicitly
note that \emph{``Complete forward-backward (Baum-Welch) hidden
Markov model training cannot take advantage of the linear space,
divide-and-conquer sequence alignment algorithms because of the
examination of all possible paths rather than the single best
path''}; this should be read as a statement about Hirschberg's
optimal-cell trick (which truly does not apply) rather than D\&C
in the looser sense of $\fbcheckpoint$ above, which works fine but
pays the $\log L$ time penalty that Hirschberg's original avoids.

The two algorithms have equal sequential work $W = O(L \log L)$ and
equal memory but differ in their parallel structure.  Treating each
Forward or Backward strip as a unit-cost operation:
$\fbcheckpoint$'s within-frame strips and post-recursion subproblems
are pairwise independent, giving span (critical-path depth) $S = O(L)$
and parallel speedup $W/S = O(\log L)$.  Tarnas-Hughey's embedded
checkpointing sequentialises both the Forward checkpoint pass and the
right-to-left chain of recursive segment calls, giving span
$S = O(L \log L)$ and parallel speedup $W/S = O(1)$.  On a sequential
machine the two are indistinguishable; on a many-core / GPU device,
$\fbcheckpoint$'s tree-shaped dependency graph extracts the $\log L$
factor that TH's chain-shaped graph leaves on the table.

\textbf{Miklós \& Meyer 2005} (\citealp{MiklosMeyer2005}) achieve a
strictly tighter bound of $O(M)$ memory for the
summary-statistics-only regime by augmenting the Forward recursion
with one extra value per transition-pair $(i, j)$ being counted, in
such a way that the expected count of $(i, j)$ transitions is read
off at the end as a single scalar.  Their algorithm is not applicable
to the matchPost output of $\fbcheckpoint$ because matchPost is a
sparse $\eps$-thresholded per-cell quantity rather than a scalar
summary: extracting individual cell posteriors from the Miklós-Meyer
augmentation would require one augmented Forward per cell of
interest, which is $\Omega(\len_x \len_y)$ augmentations.  Both
Miklós \& Meyer's and Tarnas \& Hughey's results are stated for plain
HMMs; the extension to pair HMMs is straightforward and (in both
cases) preserves the relative complexity gap.

\subsubsection*{Practical defaults}

Setting the base-case budget $C = 8 (\len_y + 1)$ keeps the FB
table inside L1/L2 cache on most contemporary CPUs and keeps the
per-strip GPU kernel launch overhead amortised over enough cell
work to be negligible.  Setting $\eps = 10^{-2}$ on the match
posterior typically keeps the sparse output at $O(\len_x + \len_y)$
entries (the diagonal-ish band) for $\tau \in [10^{-1}, 10^{1}]$
DNA pairs at typical PFAM-scale indel rates.  Reversibility of
$\submat$ permits a free transposition: when $\len_y > \len_x$ we
swap roles of $x$ and $y$ before invoking $\fbcheckpoint$ so the
recursion always runs over the longer axis and the per-strip
working set stays minimal.
```

---

## Part C — Outline of remaining 8 subsections (to expand after style approval)

Following the same shape as Part B (algorithm block, complexity, prior-work pointer where relevant):

### `\subsection{Overview and scope}` — `\seclabel{warmstart}`
- Inputs / outputs (unaligned sequences in, History out; optional MSA / tree inputs).
- Pipeline diagram (text-only, no graphics): A (pair posteriors + AMAP) → B (distances + Newton on τ) → C (BioNJ) → D (Fitch).
- Reference to FSA (Bradley et al. 2009) as the conceptual origin.
- Computational regime: O(N²) pair posteriors with optional Erdős–Rényi pair subsampling for large N.
- Algorithm block: `\initialalignmentpipeline(\seq_1, \ldots, \seq_N, \params)` orchestrator.

### `\subsection{Pair-HMM Forward-Backward with sparse posterior decoding}` — `\seclabel{warmstart-fb}`
- TKF92 pair HMM specialised to fixed $(X, Y, \tau)$.
- Standard probability convention ($M$ emits $\pi_a P_{ab}(\tau)$, $I$ emits $\pi_b$, $D$ emits $\pi_a$) vs the existing odds-ratio convention used by the MCMC kernel; brief note on why the warm-start uses standard convention (compatibility with the literature on FSA's per-column reliability).
- Forward and Backward recursions in log space.
- Posterior decoding $P(\text{state } s \text{ at } (i,j) \mid X, Y, \tau) = \alpha_s(i,j) \beta_s(i,j) / Z$.
- Sparse match posterior: keep only $(i, j)$ with $P(M_{ij}) > \eps$.
- Aggregated count matrices $N$ and $W$.
- Algorithm block: `\forwardbackwarddense`.

### `\subsection{Posterior-expected log-likelihood and the τ-optimiser}` — `\seclabel{warmstart-nr}`
- Definition: $Q(\tau) = \sum_{s,t} N_{s,t} \log T_{s,t}(\tau) + \sum_{a,b} W_{a,b} \log E_{a,b}(\tau)$.
- Analytic $dQ/d\tau$: closed-form derivatives of TKF92 transition probabilities $(\alpha, \beta, \gamma)$; emission derivative $dE_{a,b}/d\tau = \pi_a [Q \exp(Q\tau)]_{a,b}$ via the standard matrix calculus identity.
- Analytic $d^2Q/d\tau^2$ for the Newton step (second derivatives of $(\alpha, \beta, \gamma)$ and $d^2 E_{a,b}/d\tau^2 = \pi_a [Q^2 \exp(Q\tau)]_{a,b}$).
- Reparametrise $\tau = e^u$ so Newton runs on $u$ (keeps $\tau > 0$).
- Fixed-iteration Newton (default 5 iters) — no convergence check; surrounding pipeline tolerates slight τ imperfection.
- Algorithm block: `\newtonontau`.

### `\subsection{Sequence annealing for the multiple alignment}` — `\seclabel{warmstart-amap}`
- Citation: Schwartz & Pachter 2007 (AMAP) as the source algorithm; Bradley et al. 2009 (FSA) for the multi-pair generalisation.
- Sum-of-pairs MEA objective; per-pair contribution = $\sum_{(i,j) \in \text{matchPost}} P(M_{i,j} \mid X, Y, \tau^*) - g \cdot (\text{induced gap columns})$.
- Greedy merging via Union-Find on (sequence, residue) leaves; per-sequence ordering invariant; column-ordering DAG acyclicity check.
- Output: column assignments per sequence + total column count.
- Erdős–Rényi pair subsampling for large $N$: sample $O(N \log N)$ pairs uniformly.
- Algorithm block: `\sequenceannealing`.

### `\subsection{Distance matrix from the MSA}` — `\seclabel{warmstart-distance}`
- Re-runs the τ-optimiser on each leaf pair $(i, j)$, but with $N$ and $W$ counted from the MSA-induced deterministic pairwise alignment (rather than the posterior).
- Returns the $\tau^*_{ij}$ matrix; diagonals zero, symmetric by reversibility of $\submat$.
- Algorithm block: `\distancesfrommsa`.

### `\subsection{BioNJ topology + branch-length build}` — `\seclabel{warmstart-bionj}`
- Citation: Gascuel 1997.
- Standard NJ Q-criterion plus the BioNJ variance-update formulas (Eqns 1–3 of the paper).
- Variance initialisation $V_{ij} = D_{ij}$; per-iteration update via the Gascuel reduction.
- Termination: last 3-leaf join (standard NJ terminator).
- Output: rooted binary tree (rooted by max-node-id convention) with branch lengths.
- Algorithm block: `\bionj`.

### `\subsection{Fitch parsimony for internal-node presence/absence}` — `\seclabel{warmstart-fitch}`
- Citation: Fitch 1971.
- For each MSA column, compute the minimum-cost binary character state $\in \{\text{present}, \text{absent}\}$ at each internal node.
- Standard Fitch postorder (intersection / union of leaf state sets) + preorder resolution.
- Resolves only presence/absence; internal-node residue values are left for the MCMC kernel to sample.
- Algorithm block: `\fitchpresence`.

### `\subsection{Assembling the History}` — `\seclabel{warmstart-assemble}`
- From colAssignments + Fitch presence → MSA columns with both leaf and internal-node entries.
- From the tree + branch-length map → `History.tree`, `History.branchLength`.
- From the MSA + tree → `History.pairwise` via `\getpair` on every branch.
- Output is a structurally valid `\history` ready for the MCMC kernel.
- Algorithm block: `\initialalignmentpipeline` (already promised in Overview; this is where its full pseudocode lives).

## Effort estimate

Once the style of Part B is approved:
- ~4 hours to expand the 8 outlines into full LaTeX following Part B's shape
- ~1 hour to add the macros (`\fbcheckpoint`, `\initialalignmentpipeline`, `\newtonontau`, `\sequenceannealing`, `\distancesfrommsa`, `\bionj`, `\fitchpresence`, `\fbq`, `\fbstrip`, `\fbstripback`) to the preamble
- ~30 min to test `make` builds cleanly
- ~30 min to update the index entries

Total ≈ 6 hours from approval.

## Code-side amendments after appendix lands

* `ts/fsa/pair_fb.ts:269` already updated to remove the Miklós-Meyer
  misattribution (done in working tree; not yet committed).
* Once the appendix is in, the TS comment should be tightened to
  reference `\secref{warmstart-meyer-miklos}` for the full discussion.
* No other code or test changes required.

## Awaiting decision

If Part B's style works, I'll expand the other 8 subsections into the same shape and present a single final draft for line-by-line review before any `main.tex` / `refs.bib` edit.  If the style needs adjusting (denser / sparser / different algorithm-block conventions / different prior-work framing), please call out the specific dimension to change and I'll reshape before expanding.
