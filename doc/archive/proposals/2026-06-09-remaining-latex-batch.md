# Proposed LaTeX batch — remaining `main.tex` edits (for overnight execution)

_2026-06-09 · Lambda · awaiting author "approved" before editing `doc/tex/main.tex`._
_Three independent items (A, B, C). A and B are part of the already-approved PG
amendment; C is the AlignSubtree comment/precondition restoration. All quote exact
passages. Build verified mentally against the current tree (HEAD `24eb6f9`)._

DB-validation context (just completed): PG path-form `_stat_db_prunegraft` Max |log
DB-ratio| = 0.000; PGA `_stat_db_prunegraftalign` = 0.041 — both pass (<0.5), 4/4
suites, on the `01v10v1` fixture.

---

## Item A — PG Pass 1 signature conformance fix (1 line)

`\samplemidpointpathprob` is **defined** (line 2927) and **used by `\splitandalignprob`**
(line 3179) in the 6-arg bundled form `\samplemidpointpathprob(l,m,n,\history,\pathset,\params)`
— it recomposes `\pathset_{lm}\compose\pathset_{mn}` internally (line 2938). My PG Pass 1
call uses a non-canonical 8-arg form, so the call doesn't match its own definition.

**CURRENT** (line 3578):
```latex
\State $h_2 \gets \samplemidpointpathprob(i,j,k,\history,\statepath^{(ik)},\pathset_{ij},\pathset_{jk},\params)$ \Comment{$h_2 = \prob{\pathset_{ij},\pathset_{jk}\mid\statepath^{(ik)}}$}
```
**PROPOSED**:
```latex
\State $h_2 \gets \samplemidpointpathprob(i,j,k,\history,\pathset,\params)$ \Comment{$h_2 = \prob{\pathset_{ij},\pathset_{jk}\mid\statepath^{(ik)}}$; \algoref{samplemidpointpathprob} recomposes $\statepath^{(ik)}=\pathset_{ij}\compose\pathset_{jk}$ internally}
```
`\pathset` is the forward source path set (sampled on `\tree'=\{(i,j),(j,k),(l,n)\}`),
so it carries `\pathset_{ij},\pathset_{jk}`; the 6-arg call reads those two as the
`(lm,mn)` slots. `\statepath^{(ik)}` stays defined (line 3576) for `\pathset'`.
No semantic change, no TS change (TS keeps its precomputed-`phi_ln` optimisation, the
same acceptable divergence `\splitandalignprob`/TS already have).

---

## Item B — PG Pass 2: delete the dead triad-gap machinery

Cross-ref audit (complete): every use of `\triadgaphmm`, `\triadgapblockprob`,
`\anchorwalklm`, `\anchorwalkln`, `\samplemidpointalignprob` (and helpers `\anchorset`,
`\dummyalph`, `\dummyemission`, `\anchorgapblock`) lives **inside** the deletion
targets below. No surviving algorithm references them (PG/PGA are now path-form;
`logSampledMidpointAlignProb` has zero core callers). `\anchorgapblock` is already
unused.

**B1. Macro defs — delete lines 213–220 and line 226:**
```latex
213 \newcommand\triadgaphmm{{\tt TriadGapHMM}}
214 \newcommand\triadgapblockprob{{\tt TriadGapBlockProb}}
215 \newcommand\anchorwalklm{{\tt AnchorWalkLM}}
216 \newcommand\anchorwalkln{{\tt AnchorWalkLN}}
217 \newcommand\anchorset{\mathcal{A}}
218 \newcommand\dummyalph{{\tt dummy}}
219 \newcommand\dummyemission{e^{\circ}}
220 \newcommand\anchorgapblock{(X,Y,d,s)}
...
226 \newcommand\samplemidpointalignprob{{\tt SampledMidpointAlignProb}}
```
(Lines 221 blank and 222–225/227+ are other macros — keep. Delete 213–220 as a block,
and 226 alone.)

**B2. Triad-gap subsubsection — delete lines 2150–2237** (the whole
`\subsubsection{Triad gap subgraph as a Pair HMM}` through the blank line before
`\subsection{Implementation notes}` at 2238). This is the `\triadgaphmm` definition,
the `\triadgapblockprob` 2D-forward DP, and the `\anchorset`/dummy-alphabet apparatus.

**B3. §Proposals preamble — delete the index line** (~2835):
```latex
\index{\samplemidpointalignprob}
```

**B4. §Proposals prose — delete the two sentences that introduce the doomed algorithms:**
- line 2850: `Relatedly, \algoref{samplemidpointalignprob} gives the probability that sampling state paths conditional on pairwise alignments (\algoref{samplepaths}) then sampling the split of those paths (\algoref{samplemidpoint}) will yield a particular pair of pairwise alignments.` (+ its surrounding blank lines 2849/2851)
- line 2949: `\algoref{anchorwalklm} and \algoref{anchorwalkln} are helper algorithms used by \algoref{samplemidpointalignprob} (below) to enumerate the triad anchors implied by alignment splits.` (+ surrounding blanks 2948/2950)

**B5. §Proposals algorithms — delete the three floats, lines 2951–3033:**
`\begin{algorithm}…\caption{$\anchorwalklm(...)$}…\end{algorithm}` (2951–2973),
`\anchorwalkln` (2976–2999), `\samplemidpointalignprob` (3002–3033). The surviving
`\samplemidpoint`/`\samplemidpointpathprob` floats (2903–2945) and the "By construction…"
note (2947) are kept.

Net: the §"TKF91 and TKF92 models" loses one subsubsection; §"Proposals and
probabilities" loses two prose sentences + three algorithm floats. No dangling
`\algoref`/`\index`.

**Downstream (no approval needed; I do these in the same pass):** TS deletions
(`logSampledMidpointAlignProb`, `sumGapBlockProbs`, `anchorWalkLM/LN`, `AnchorBlock`,
`ANCHOR_SET_NUM/DEN` in `mcmc.ts`; `buildTriadGapHMM`, `TriadGapHMM`,
`TriadGapBlockMatrix`, `logTriadGapBlockProb`, `classifyTriadGapState` in `tkf.ts`);
`ts/wasm/triad-gap-wasm.ts`, the Rust `triad-gap` kernel, the WGSL gap-block kernel +
`run-gap-block-parity.ts` (+ remove it from the `test:webgpu` script); `tkf.test.ts`
TriadGap cases; and the CLAUDE.md cross-ref + DP-shapes rows. Build + full suite after.

---

## Item C — AlignSubtree: restore probability-annotation comments + state preconditions

No algorithm change (the move is DB-exact; the worked derivation prose at 3219–3309 is
already in place). Two additions:

**C1. `\alignsubtree` float (3320–3334) — restore the `\Comment` annotations.** Keeping
`\pathset` (peel/source = the forward auxiliaries `ψ`) and `\pathset'` (rebuild/dest = `φ`)
distinct, matching the `\prunegraft` float style:
```latex
\State $\pathset, p_2 \gets \samplepaths(\tree',\rootnode,\history,\params)$  \Comment{$p_2 \gets \prob{\pathset\mid\history}$; peel-time source paths $\pathset$ (forward auxiliaries $\psi$)}
\State $\guidemsa \gets \buildmsa(\history)$
\State $\envcoords \gets \epsilon$  \Comment{Empty $\envcoords$ selects a global envelope}
\State \If{$\proposal_\envcoords$ was supplied}
\State $\envcoords \gets \envcoords' \sim \proposal_\envcoords(\envcoords'|\guidemsa,\nodeset')$
\EndIf
\State $\splits, \pathset, \history^\flat \gets \alignsubtreerecord(\nodeset',\leafset',\rootnode,\history,\pathset)$  \Comment{Peel: record per-leaf splits; extend $\pathset$ with composed merged-branch paths}
\State $\history', \pathset', h \gets \alignsubtreerewind(\splits,\history^\flat,\pathset,\guidemsa,K,\envcoords,\params)$  \Comment{Rebuild: $\pathset'$ = destination paths ($\phi$); $h=\prod_i h_2^{(i)}/h_1^{(i)} = \proposal(\pathset\mid\history')/\proposal(\pathset'\mid\history)$}
\State \If{$\proposal_\envcoords$ was supplied}
\State $h \gets h \times \proposal_\envcoords(\envcoords|\buildmsa(\history'),\nodeset')\ /\  \proposal_\envcoords(\envcoords|\guidemsa,\nodeset')$  \Comment{Local-envelope coordinate-proposal correction}
\EndIf
\State $p_1 \gets \sampledpathsprob(\tree',\rootnode,\history',\pathset',\params)$  \Comment{$p_1 \gets \prob{\pathset'\mid\history'}$; destination paths $\pathset'$}
\State $p_1 \gets p_1 \times \targetdistribution(\history')$  \Comment{$\prob{\history',\pathset'}$}
\State $p_2 \gets p_2 \times \targetdistribution(\history)$  \Comment{$\prob{\history,\pathset}$}
\State $h \gets h \times p_1\ /\ p_2$  \Comment{augmented-MH ratio $\proposal(\pathset|\history')\,\prob{\history',\pathset'}\,/\,(\proposal(\pathset'|\history)\,\prob{\history,\pathset})$}
```

**C2. `\alignsubtreerewind` float (3403–3411) — light per-iteration annotations:**
```latex
\State $\statepath^{(lm)}, \statepath^{(mn)}, \statepath^{(mx)}, \history'', h_1 \gets \splitandalign(...)$  \Comment{$h_1$: forward density of $\pi_i=(\statepath^{(lm)},\statepath^{(mn)},\statepath^{(mx)})$}
\State $h_2 \gets \splitandalignprob(...)$  \Comment{$h_2$: density of $\matchedrev(\pi_i)$ under the reverse iteration}
...
\State $\statepath^{(mx)}, \history'', h_1 \gets \alignnodes(...)$  \Comment{degenerate branch ($n=\bot$): $h_1$ forward density of $\pi_i=\statepath^{(mx)}$}
\State $h_2 \gets \alignnodesprob(...)$  \Comment{$h_2$: reverse density}
...
\State $h \gets h \times h_2 / h_1$  \Comment{accumulate per-iteration $h_2/h_1$}
```
(`...` = the existing argument lists, unchanged.)

**C3. New `\paragraph{Structural preconditions.}` — insert after line 3299** (after the
"Augmented detailed balance — per-iteration view" block, before "Empirical correctness
signature"). States the two conditions the per-iteration argument relies on, with the
corrected (non-binary) DEG-first lemma:
```latex
\paragraph{Structural preconditions.}
The per-iteration argument relies on two structural facts about
\algoref{alignsubtreerecord}/\algoref{alignsubtreerewind}, both of which hold for the
vertex-induced subtree $(\nodeset',\tree')$ that \algoref{samplesubtree} produces
(\algoref{samplesubtree} uses $\subtreeBranches$: both endpoints in $\nodeset'$, so
$\tree'$ routinely contains \emph{degree-2} internal nodes, e.g. an induced path).
\emph{(i) DEG-first.} $\leafset'$ lists only genuine degree-1 leaves of $\tree'$, so a
degree-2 internal node is never popped; a popped leaf's sibling must itself lie in
$\nodeset'$ (line~\ref{...}: $\sibs=\children(m)\cap\nodeset'$), and by the final pop
every such sibling has already been deleted or merged out, so the last-peeled leaf is
always degenerate ($|\sibs|=0$). This is \emph{not} a ``proper binary subtree''
assumption (which is false here); it is the weaker statement that degree-2 nodes are
never peeled. \emph{(ii) Once-over cover.} Because the rewind replays $\splits$ in
reverse — the exact inverse of the peel — each peeled branch's target is restored
before the step that splits it, so $\pathset'_{ln}$ on every standard-branch step is
populated by a strictly-earlier replay step (the DEG step seeds the chain). The replay
therefore visits each \emph{peeled} branch exactly once and builds all of $\pathset'$;
un-peeled root-spine branches are covered zero times and their path densities cancel
between $p_1$ and $p_2$.
```
(The `\ref{...}` line-ref I'll wire to the actual `\sibs` line label, or drop to a prose
"the sibling test in \algoref{alignsubtreerecord}" if that line has no label.)

**Downstream:** none — C is comment/prose only, no TS or test impact.

---

## Execution order (overnight, after approval)

1. **A** (1-line fix) + **C** (comments/prose) — low-risk, `main.tex` only → `make` →
   commit. (No TS/test churn.)
2. **B** LaTeX deletions → `make` → commit; then **B** downstream TS/Rust/WGSL/wasm
   deletions + CLAUDE.md → build + full suite → commit.
3. Then (no approval needed): PGA adjacent-ins/del targeted test; the queued
   stat/tool BranchKey sweep; then 12-leaf topology mixing.
