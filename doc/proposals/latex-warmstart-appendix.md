# Proposal: LaTeX appendix for the FSA warm-start algorithm

## Motivation

The TypeScript codebase contains a full warm-start pipeline
(`ts/fsa/{pair_fb, pair_posteriors, distance, amap, bionj, fitch,
pipeline}.ts`, plus the linear-space Meyer–Miklós FB in
`ts/fsa/pair_fb.ts: forwardBackwardLinearSpace`).  It is invoked from
the CLI as `evolmoves init` and produces a complete `History` from
unaligned FASTA, ready for MCMC initialisation.

There is currently NO LaTeX specification for any of this material.
The main document covers the TKF92 pair HMM, alignment envelopes,
the Felsenstein algorithm, MCMC moves, and forward simulation from
the prior — but stops short of the per-pair / per-MSA inference
machinery the warm-start uses.  This proposal adds a single new
top-level **appendix** to `doc/tex/main.tex` covering the seven
modules in mathematical-spec form, in the same level of detail and
style as the existing `\subsection{Forward simulation from the prior}`.

Per the project rule "LaTeX is the definitive specification — DO NOT
EDIT WITHOUT EXPLICIT PERMISSION", I am submitting this proposal
ahead of touching the file.  The change is additive (no existing
prose is modified or removed).

## Where to insert

The current document ends with:

```latex
3951:\subsection{Forward simulation from the prior}
…
4048:\end{algorithm}
4049:
4050:An implementation may follow $\simulatehistory$ and $\simulatebranch$ directly,
…
4057:internal-node residues do not affect the likelihood and are not exposed).
4058:
4059:
4060:\printbibliography[heading=bibintoc]
4061:
4062:\printindex
```

I propose inserting a single new top-level `\appendix` block between
line 4058 and `\printbibliography` on line 4060.  The bibliography
and index remain at the end.  No existing line is modified or
removed.

## Proposed appendix outline (scope review before drafting full text)

The appendix would have one parent and seven child subsections (one
per module).  I'd like to confirm the scope, depth, and ordering
before I draft the actual LaTeX text — full prose is on the order of
8–12 LaTeX pages and I'd rather iterate on the outline first.

```
\appendix
\section{Initial alignment and tree from unaligned sequences (FSA warm-start)}
\seclabel{warmstart}

  \subsection{Overview and scope}
    – Inputs: unaligned sequences (optionally with a pre-built MSA or tree).
    – Output: a History ready for the MCMC kernel.
    – Pipeline diagram: A (pair posteriors + AMAP) → B (distances + Newton on τ) → C (BioNJ) → D (Fitch parsimony).
    – Computational regime: O(N²) pair posteriors with optional Erdős–Rényi pair subsampling for large N.

  \subsection{Pair-HMM Forward–Backward with sparse posterior decoding}
  \seclabel{warmstart-fb}
    – The TKF92 pair HMM specialised to fixed (X, Y, τ).
    – Standard probability convention (M emits π_a P_ab, I emits π_b, D emits π_a)
      vs the existing odds-ratio convention used by the MCMC kernel.
    – Forward + Backward recursions in log space.
    – Posterior decoding: P(state s at (i, j) | X, Y, τ) = α_s(i,j) β_s(i,j) / Z.
    – Sparse match posterior: ignore any (i, j) where P(M_ij | X, Y, τ) < ε.
    – Aggregated count matrices N (5×5 state-transition counts) and W (A×A match counts) for use by the τ-optimiser.

  \subsection{Linear-space Forward–Backward via divide-and-conquer (Meyer–Miklós 2005)}
  \seclabel{warmstart-meyer-miklos}
    – Memory bound: O((L_y + 1) · 5 · log L_x) instead of O(L_x · L_y · 5).
    – Strip-Forward (row i_0 → row i_1, materialise only the cut row).
    – Strip-Backward (row i_1 → row i_0, materialise only the cut row).
    – Recursive split at the midpoint row, base case at budget_cells.
    – Aggregating per-base-case N, W, and sparse matchPost into globals.
    – Transposition optimisation: if L_y > L_x, transpose the pair (reversible Q assumption).

  \subsection{Posterior-expected log-likelihood and the τ-optimiser}
  \seclabel{warmstart-nr}
    – Definition: \\
       Q(τ) = Σ_{s,t} N_{st} log T_{st}(τ) + Σ_{a,b} W_{ab} log E_{ab}(τ).
    – Analytic dQ/dτ:
       - Transition derivatives: dα/dτ, dβ/dτ, dγ/dτ in closed form for TKF92.
       - Emission derivatives: dE_{ab}/dτ = π_a [Q · exp(Qτ)]_{ab}.
    – Analytic d²Q/dτ² (needed for Newton–Raphson):
       - Second derivatives of α, β, γ.
       - d²E_{ab}/dτ² = π_a [Q² · exp(Qτ)]_{ab}.
    – Reparametrise τ = exp(u) so Newton runs on u (keeps τ > 0).
    – Fixed-iteration Newton (default 5 iters) — no convergence check; the
      surrounding pipeline tolerates a slightly imperfect τ.
    – Distance is the optimised τ*.

  \subsection{Sequence annealing for the multiple alignment (AMAP / FSA)}
  \seclabel{warmstart-amap}
    – Sum-of-pairs MEA objective.
    – Per-pair contribution to the objective:
       Σ_{(i,j) ∈ matchPost} P(M_ij | X, Y, τ*) − g · (number of induced gap columns).
    – Greedy merging: maintain a Union-Find over (sequence, residue) leaves;
      consider matched pairs in posterior-decreasing order; accept a merge if
      it (i) doesn't break a per-sequence ordering invariant and (ii) doesn't
      cycle the column-ordering DAG.
    – Output: column assignments per sequence + total column count.
    – Erdős–Rényi pair subsampling for N > some threshold:
       sample O(N log N) pairs uniformly; AMAP runs on the subsample.

  \subsection{Distance matrix from the MSA}
  \seclabel{warmstart-distance}
    – Re-runs the τ-optimiser on each leaf pair (i, j),
      but with N and W counted from the deterministic MSA-induced
      pairwise alignment (rather than the posterior).
    – Returns the τ*_{ij} matrix; diagonals zero, symmetric by construction
      (reversible Q).

  \subsection{BioNJ topology + branch-length build (Gascuel 1997)}
  \seclabel{warmstart-bionj}
    – Standard NJ Q-criterion + variance update.
    – Initialises the variance of each pairwise distance to D_{ij}
      and updates via the Gascuel reduction formula.
    – At each iteration, selects (i, j) minimising Q, joins to a new
      ancestor, updates distances + variances by the BioNJ formulas.
    – Stops at the last 3-leaf join (the classical NJ terminator).
    – Output: a rooted binary tree (rooted by max-node-id convention)
      with branch lengths.

  \subsection{Fitch parsimony for internal-node presence/absence}
  \seclabel{warmstart-fitch}
    – For each MSA column, compute the minimum-cost binary character
      state ∈ {present, absent} at each internal node.
    – Standard small-parsimony Fitch algorithm: postorder intersection /
      union of leaf state sets; preorder resolution.
    – Resolves only presence/absence — internal-node RESIDUE values
      are left for the MCMC to sample.

  \subsection{Assembling the History}
  \seclabel{warmstart-assemble}
    – From colAssignments + Fitch presence → MSA columns with both leaf
      and internal-node entries.
    – From the tree + branch-length map → History.tree, History.branchLength.
    – From the MSA + tree → History.pairwise via GetPair on every branch.
    – Output is a structurally valid History ready for the MCMC kernel.
```

## What I'd like the user to decide / confirm before I draft

1. **Appendix vs main body.**  Use a `\appendix` block (semantically: a
   preprocessing step that's optional and separate from the core MCMC
   spec), or add it as another top-level `\section{…}` between the
   simulator section and the bibliography?
2. **Citation set.**  The relevant primary sources are FSA (Bradley
   et al. 2009), AMAP (Schwartz & Pachter 2007), BioNJ (Gascuel 1997),
   Meyer–Miklós linear-space FB (Meyer & Miklós 2005), Fitch parsimony
   (Fitch 1971), and Newton–Raphson on continuous-time substitution
   models (Felsenstein 1981 for the substitution-rate part).  I'll
   verify each against the published source and add a `Supporting
   quote: "…"` field per the project citation standard.  Confirm this
   set is complete, or flag any others I should cite.
3. **Algorithm-block density.**  The existing main.tex uses
   `\begin{algorithm}…\end{algorithm}` blocks for every named function
   (e.g. `\simulatebranch`, `\samplemidpoint`).  Should the warm-start
   appendix follow the same convention (one algorithm block per
   `pair_posteriors`, `forwardBackwardLinearSpace`, `newtonOnLogTau`,
   `sequenceAnnealing`, `bionj`, `fitchPresence`, `initialAlignmentPipeline`),
   or use only the inline `\begin{algorithmic}` form?  The former is
   more verbose but matches existing style.
4. **Notation reuse vs introducing new macros.**  I'll reuse
   `\jointpairhmm`, `\submat`, `\eqm`, `\seqalph`, `\fragext` etc. where
   possible.  New concepts that need notation: posterior-expected
   log-likelihood Q(τ); the strip-FB cut row; the Union-Find anneal
   state; the BioNJ variance matrix.  I'll mint macros analogous to
   the existing style (e.g. `\fbq{}`, `\stripfwd`, `\bionjvar`) but
   defer to your preferences.
5. **Scope cut: do you want JAX/Rust/WGSL implementation notes in
   the appendix?**  The main body's "Implementation notes" section is
   discreet; I'd default to NO impl notes in the appendix (the
   citations are enough), but flag it as a knob.

## Downstream code/test changes

None on the TS side.  The appendix would document already-shipping
code; the code itself already passes its tests.  After the appendix
lands I'd also add a `doc/tex/refs.bib` entry per the proposal-level
citation standard for each cited paper.

## Effort estimate

Once the outline above is approved:
- ~1 hour to draft the new LaTeX text inline (8–12 pages)
- ~1 hour to verify each citation against the published source and
  draft the `Supporting quote: "…"` bibtex fields
- ~30 min to add the `refs.bib` entries and check `make` builds the
  PDF without errors

Total ≈ 2–3 hours from approval to landed commit (modulo iteration on
reviewer comments).
