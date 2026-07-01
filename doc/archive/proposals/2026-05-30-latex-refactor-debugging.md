# Proposed amendment: LaTeX refactor for debugging readability

Status: APPLIED 2026-05-30.  Sub-proposals A–D and E.1 / E.2 landed in
this single pass.  Sub-proposal E.3 (worked-example appendix) is
deferred and remains an open follow-up.

Motivation: the multi-week AS bimodal-bias investigation revealed
notational confusions in `doc/tex/main.tex` that materially slowed
debugging.  This document enumerates the high-impact refactors and
proposes specific new conventions.  Per `CLAUDE.md`, none of these
will be applied unilaterally.

---

## Proposal A. Distinguish a state-path SET from a state-path member

### Problem

The macro `\statepath` is defined as `\phi` and is currently used in
two distinct senses without notational distinction:

1.  **A single state path** — e.g. in §"State path probabilities":
    `$\statepath = [\statepath_1 \ldots \statepath_k]$` (a sequence of
    HMM states forming one path).

2.  **A dictionary mapping branches to state paths** — e.g. in
    `\algoref{alignsubtreerewind}` (lines 2860–2890), where the
    algorithm initialises `$\statepath \gets \emptyset$`, accumulates
    entries `$\statepath_{lm}$` (each a single state path), and
    returns `$\statepath$` consumed by `\sampledpathsprob`.

The bare `$\statepath$` reads as a SET in case (2) and as a SINGLE
PATH in case (1).  Inside (2), the subscripted `$\statepath_{lm}$`
reads as a MEMBER of that set, which is consistent with set notation
but visually identical to a single-path object from (1).

The same overloading affects `$\psi$` (used informally for the
peel-output path set in `\algoref{alignsubtree}` and
`\algoref{alignsubtreerewind}`, but also occasionally for a single
sampled path).

This was the dominant cause of confusion during the 2026-05-30
debugging: prior agents (and the document author) repeatedly mistook
"the accumulating set entry `$\statepath_{ln}$`" for "a path
`$\statepath_{ln}$` whose value is fixed by some composition
identity".

### Proposal

Introduce a new macro `\pathset`, rendered as `\mathcal{P}`, denoting
a dictionary that maps branch keys $(l, m) \in \tree$ to state paths.

- `\pathset` (bare) — the dictionary as a whole.
- `\pathset_{lm}` — the entry of `\pathset` at key $(l, m)$, which is
  a single state path.
- Operations on `\pathset`: `$\pathset \gets \emptyset$`,
  `$\pathset \gets \pathset \cup \{(lm, \statepath_{lm})\}$`, lookup
  `$\statepath_{lm} \gets \pathset_{lm}$`, etc.

Keep `\statepath` (= `\phi`) reserved for **a single state path** as
in case (1) — a sequence of HMM states.

Rename uses across the document where the SET interpretation is
intended:

| Location | Currently | Proposed |
|---|---|---|
| Input to `\sampledpathsprob` | bare `$\psi$` (set) | `$\pathset$` |
| Input to `\alignsubtreerewind` (peel-time path set) | bare `$\psi$` | `$\pathset_{\mathrm{peel}}$` or just `$\pathset$` if context is clear |
| Output of `\alignsubtreerewind` | bare `$\statepath$` (set) | `$\pathset'$` (post-rewind) |
| `\algoref{alignsubtreerewind}` algorithm body | `$\statepath \gets \emptyset$`, `$\statepath \gets \ldots$` | `$\pathset' \gets \emptyset$`, `$\pathset' \gets \ldots$` |
| Subscripted members | `$\statepath_{lm}$` etc. (member of the set) | `$\pathset_{lm}$` (entry of the dictionary), or `$\statepath_{lm}$` to denote the path value extracted from the entry |

The cross-reference table in `CLAUDE.md` would be updated so
`\pathset` maps to `BranchPaths` in TypeScript (which is exactly
the existing dictionary type).

### Affected locations (approximate)

- §"Sample paths" algorithm and its prob-version.
- §"Augmented Metropolis-Hastings" preamble around line 2698.
- `\algoref{alignsubtree}` and `\algoref{alignsubtreerecord}` and
  `\algoref{alignsubtreerewind}`.
- The discussion of `\sampledpathsprob`'s domain in §"Sample paths".

### Affected TypeScript / tests / CLAUDE.md

- `CLAUDE.md` cross-reference table gets a `\pathset → BranchPaths` row.
- No code changes (the TS already uses a dictionary type
  `BranchPaths` — only the LaTeX symbol needs to align).

### Sign-off

- [ ] Approve introducing `\pathset` and renaming bare-set uses.
- [ ] Approve specific renaming locations as listed.

---

## Proposal B. Name the involution explicitly

### Problem

The matched-reverse mapping that the augmented-MH framework relies on
is implicit in the per-rewind-iteration algorithms
(`\splitandalignprob`, `\alignnodesprob`).  No symbol names it; no
section states its involutive property.  During debugging, multiple
agents (and the human) had to re-derive its existence each time.

### Proposal

Introduce a macro `\matchedrev`, rendered as $F$, defined in a new
short subsection at the start of §"Augmented Metropolis-Hastings"
(around line 2698):

```latex
\paragraph{Matched-reverse involution.}
For any auxiliary trajectory $\pi$ that an iteration of
$\algoref{alignsubtreerewind}$ samples, the corresponding
\emph{matched-reverse trajectory} $\matchedrev(\pi)$ is the unique
trajectory that the reverse-direction analogous iteration would
sample to undo $\pi$'s effect on the history.  $\matchedrev$ is
deterministic given $\pi$ and the reverse iteration's inputs, and is
an involution: $\matchedrev(\matchedrev(\pi)) = \pi$.

The per-iteration Hastings ratio in $\algoref{alignsubtreerewind}$
uses $\matchedrev$ implicitly: the $h_1$ term is the forward density
$\prob{\pi}$ and the $h_2$ term is $\prob{\matchedrev(\pi)}$ under the
reverse iteration's input distribution.  The $\sigmainvariance$
identity is the per-iteration statement
\[
  \log \prob{\pi} + \log \prob{\matchedrev(\pi)} = 0
\]
which holds when both densities are correctly evaluated under the
corresponding direction's input distribution.
```

Cross-reference `\matchedrev` in the preamble of
`\algoref{alignsubtreerewind}` (replacing the implicit "matched
reverse" language) and in the docstrings of `\splitandalignprob` /
`\alignnodesprob`.

### Affected locations

- §"Augmented Metropolis-Hastings" preamble (lines ~2698–2720).
- `\algoref{alignsubtreerewind}` preamble (separately proposed in
  `2026-05-30-sigma-invariance-preamble-rewrite.md`, which can use
  `\matchedrev` once introduced).
- `\splitandalignprob` and `\alignnodesprob` algorithm descriptions.

### Affected TypeScript / tests / CLAUDE.md

- `CLAUDE.md` gets a `\matchedrev` row referencing the per-iter
  matched-reverse machinery in `mcmc.ts` (no single function
  implements it; the construction is embedded in the prob-version
  algorithms).

### Sign-off

- [ ] Approve introducing `\matchedrev` macro.
- [ ] Approve the proposed definition paragraph.

---

## Proposal C. Symbol glossary for MCMC moves section

### Problem

The MCMC-moves section (starting around §"MCMC moves" in `main.tex`)
uses a number of Greek letters (`$\psi$`, `$\phi$` via `\statepath`,
`$\sigma$`, `$\pi$`, `$\statepath$`) for similar concepts without a
glossary.  Concretely:

- `$\psi$` is used in `\algoref{alignsubtree}` for the path-set
  output of `\samplepaths` and as an argument to
  `\alignsubtreerewind`.
- `$\statepath$` (= `$\phi$`) is used both for single paths and (in
  the algorithm body of `\algoref{alignsubtreerewind}`) for the
  accumulating set.
- `$\sigma_i$` is introduced once in the preamble of
  `\algoref{alignsubtreerewind}` for matched-reverse iteration
  outputs.
- `$\pi_i$` is introduced once in the same preamble for forward
  iteration outputs.

A reader (human or agent) trying to reason about correctness of one
of these algorithms must reconstruct the conventions from scattered
appearances.

### Proposal

Add a glossary table at the start of §"MCMC moves" listing each
symbol used in MCMC-move algorithms, its meaning, and the macro (if
any) that produces it.  Example:

```latex
\paragraph{Symbol conventions for this section.}
The following symbols appear in the MCMC-move algorithms below.
Where a $\backslash$-macro exists, it is listed in brackets.
\begin{center}
\begin{tabular}{lll}
Symbol & Meaning & Notes \\
\hline
$\history, \history'$ & current, proposed history & \\
$\tree, \tree'$ & current, proposed tree topology & \\
$\statepath$ (\textbackslash{}statepath, $= \phi$) & a single state path through a Pair HMM & §"State path probabilities" \\
$\pathset$ (\textbackslash{}pathset, $= \mathcal{P}$) & a dictionary $\{ (l,m) \to \statepath_{lm} \}$ over branches & \\
$\pi_i$ & the auxiliary trajectory sampled by the $i$th rewind iteration (forward direction) & §"Augmented MH" \\
$\sigma_i$ & the matched-reverse counterpart $\matchedrev(\pi_i)$ & §"Augmented MH" \\
$\matchedrev$ (\textbackslash{}matchedrev, $= F$) & matched-reverse involution on auxiliary trajectories & §"Matched-reverse involution" \\
$h_1, h_2$ & per-iteration forward and matched-reverse density factors entering the Hastings ratio & \\
$\guidemsa$ & guide MSA used to build the alignment envelope & \\
\end{tabular}
\end{center}
```

(Specific table contents subject to your review.)

### Affected locations

- One new paragraph at the start of §"MCMC moves" section.

### Affected TypeScript / tests / CLAUDE.md

- None directly; the glossary just documents existing usage.

### Sign-off

- [ ] Approve glossary placement at section start.
- [ ] Approve table contents (with revisions).

---

## Proposal D. "See also" / cross-link block per major algorithm

### Problem

Each major algorithm (e.g. `\algoref{alignsubtree}`,
`\algoref{alignsubtreerewind}`, `\algoref{splitandalign}`,
`\algoref{alignnodes}`) is presented standalone.  The reader must
search the rest of the document to learn:

- Where the algorithm's inputs come from (which other algorithm
  produces them).
- Where the algorithm's outputs go (which other algorithm consumes
  them).
- Which prob-version pair corresponds to a sampling version (e.g.
  `\splitandalign` ↔ `\splitandalignprob`).

The `CLAUDE.md` cross-reference table partially captures the
LaTeX-to-TypeScript mapping but does not capture the
LaTeX-to-LaTeX flow.

### Proposal

Add a "Cross-references" block immediately after the `\algrequire`
/ `\algensure` lines of each major algorithm.  Example for
`\algoref{alignsubtreerewind}`:

```latex
\paragraph{Cross-references.}
\begin{itemize}
\item Called by: \algoref{alignsubtree} (the outer move).
\item Inputs $\splits$, $\history^\flat$, $\psi$ from
      \algoref{alignsubtreerecord} (the peel phase) and
      \algoref{samplepaths}.
\item Calls per-iteration: \algoref{splitandalign} (standard
      branch), \algoref{alignnodes} (degenerate branch).
\item Returns $(\history', \pathset', h)$;
      $\pathset'$ is consumed by $\sampledpathsprob$ in
      \algoref{alignsubtree}'s Hastings ratio.
\end{itemize}
```

Apply to the ~10 major algorithms (subtree alignment, midpoint
sampling, prune-and-regraft variants, etc.).

### Affected locations

- One paragraph per major algorithm, ~5 lines each.
- Total: maybe 50–80 new lines spread across `main.tex`.

### Affected TypeScript / tests / CLAUDE.md

- None.  Pure documentation.

### Sign-off

- [ ] Approve adding "Cross-references" blocks.
- [ ] Approve which algorithms get them (default: all in §"MCMC moves").

---

## Proposal E. Smaller items

These would benefit debugging readability with minimal text changes.

### E.1 Orphan `\alglabel` cleanup

Labels `\alglabel{alignsubtreerecord}`, `\alglabel{alignsubtreerewind}`,
`\alglabel{anchorwalklm}`, `\alglabel{anchorwalkln}` exist but have no
`\algoref` references.  Either add references (the natural place is
within `\algoref{alignsubtree}`'s body, which currently inlines the
peel/rewind by reference rather than by label) or remove the labels.

### E.2 Number each algorithm's pseudocode lines

Currently `algorithmic` lines are not numbered.  Numbering them
enables future cross-references like
"`$\statepath_{ln}$` on line 7 of `\algoref{alignsubtreerewind}`".

LaTeX implementation: add `[1]` to `\begin{algorithmic}` to enable
line numbering at every line.

### E.3 Worked example appendix

A single small worked example showing one full $\alignsubtree$
proposal on a 2-leaf tree, with every auxiliary, every density, every
matched-reverse trajectory written out concretely.  ~1 page in an
appendix.  The current spec is purely formal; a worked example would
make first reads dramatically easier.

### Sign-off

- [ ] Approve E.1 (orphan label cleanup; specify which: add ref or remove label).
- [ ] Approve E.2 (line numbering in algorithms).
- [ ] Approve E.3 (worked example appendix).

---

## Sequencing if all approved

These refactors interact.  Suggested order:

1.  **B then A**: introduce `\matchedrev` first (B), then rename to
    `\pathset` (A).  Order matters because A's new preamble for
    `\algoref{alignsubtreerewind}` (which is itself separately
    proposed in `2026-05-30-sigma-invariance-preamble-rewrite.md`)
    uses `\matchedrev`.
2.  **C**: glossary, once the symbols are settled.
3.  **D**: cross-reference blocks per algorithm.
4.  **E**: housekeeping.

Each step is a single pass through `main.tex` with a focused diff;
the TypeScript / tests stay untouched.

---

## Master sign-off

- [ ] Approve overall plan and sequencing.
- [ ] Identify any sub-proposal to defer or reject.
