# Proposed LaTeX amendment — revert `\prunegraft` to the augmented path-form; delete the triad-gap-block machinery

_2026-06-09 · Lambda · awaiting author approval before any `doc/tex/main.tex` edit._

## 1. Why (evidence)

`\samplemidpointalignprob` (the collapsed/marginal midpoint density) **under-counts
phantom-`\insdel` splits by ~0.40 nats** — proven empirically (`SampleMidpoint`
frequency vs the function, z=15.9 at N=300k, sign/magnitude consistent across
`Lm=3..8`) and mechanistically (the deterministic `(d,s)`-attribution in
`\anchorwalklm` counts only one interleaving of an `l`/`n`-only deletion around a
phantom anchor; summing both attributions recovers exactly the missing +0.368
nats). See `doc/findings/anchorwalk-id-anchor-localization.md`.

Computing the marginal *correctly* costs `O(p)` (sum over phantom interleavings) —
unacceptable. But the marginal was never required: the history is **alignment-level**
(`PairwiseAlignment` stores matched pairs only), and branch-splitting proposals are
**augmented** — they sample auxiliary state-paths to pin the ins/del interleaving,
and those auxiliary densities belong **in** the Hastings ratio. `\prunegraftalign`
already does exactly this (path-form, `\samplemidpointpathprob` + `\sampledpathsprob`,
DB-tested). `\prunegraft` is the only kernel still on the marginal form. Reverting it
to the augmented path-form is exact, `O(1)`, and DB-equivalent (proven kernel-equal
in `math-review-auxpath-elimination.md` §3). See
`doc/findings/prunegraft-augmented-mh-derivation.md` for the full derivation.

Provenance: the align-form in `\prunegraft` and its `q_1`/`q_2` "returned but not
needed" comments are agent-authored (the latter `3e6e3d4`, 2026-06-01, ~4 weeks
after the align refactor); they are not author design. `\samplepaths` is stochastic
(`\aligntraceback`; deterministic only when no ins/del are adjacent), so the path
densities are not 1 and do belong in the ratio.

## 2. Passage to change — `\algoref{prunegraft}` (`doc/tex/main.tex` ~3527–3553)

**Current** (the proposal-density and H-R lines):
```latex
\State $\statepath, q_1 \gets \samplepaths(\{(l,n)\},l,\history^{(ik)},\params)$ \Comment{$q_1$ returned but not needed}
\State $\statepath^{(lm)}, \statepath^{(mn)}, \history^{(m)}, q_2 \gets \samplemidpoint(l,m,n,\history^{(ik)},\statepath^{(ln)},\ell_{lm},\params)$ \Comment{$q_2$ returned but not needed}
...
\State $h_1 \gets \samplemidpointalignprob(l,m,n,\history',\params)$ \Comment{$\proposal(\history'|\history)$}
\State $h_2 \gets \samplemidpointalignprob(i,j,k,\history,\params)$ \Comment{$\proposal(\history|\history')$}
\State $p_1 \gets \targetdistribution(\history')$
\State $p_2 \gets \targetdistribution(\history)$
\State $h \gets (h_2 / h_1) \times (p_1 / p_2)$
```

**Proposed** (augmented path-form; structure mirrors `\algoref{prunegraftalign}`'s
`\sampledpathsprob` + split-density pattern, with the alignment-free midpoint
density `\samplemidpointpathprob` in place of `\splitandalignprob`):
```latex
\State $\statepath^{(ln)}, q_1 \gets \samplepaths(\{(l,n)\},l,\history^{(ik)},\params)$ \Comment{fwd auxiliary: target-branch path lift}
\State $\statepath^{(lm)}, \statepath^{(mn)}, \history^{(m)}, q_2 \gets \samplemidpoint(l,m,n,\history^{(ik)},\statepath^{(ln)},\ell_{lm},\params)$ \Comment{fwd auxiliary: midpoint split density}
...                                                              % (construct \history' exactly as now)
\State \Comment{Reverse auxiliaries on the old branches $(i,j),(j,k)$ (the move's matched reverse):}
\State $\statepath^{(ij)}, \_ \gets \aligntraceback(M_{ij},\len_i,\len_j,\pairwise_{ij})$
\State $\statepath^{(jk)}, \_ \gets \aligntraceback(M_{jk},\len_j,\len_k,\pairwise_{jk})$
\State $\statepath^{(ik)} \gets \statepath^{(ij)} \compose \statepath^{(jk)}$ \Comment{$\sigma$-invariance: reverse target path}
\State $q_1' \gets \sampledpathsprob(\{(i,k)\},i,\history,\{\statepath^{(ik)}\},\params)$ \Comment{rev auxiliary: target-branch path density}
\State $q_2' \gets \samplemidpointpathprob(i,j,k,\history,\statepath^{(ik)},\statepath^{(ij)},\statepath^{(jk)},\params)$ \Comment{rev auxiliary: midpoint split density}
\State $p_1 \gets \targetdistribution(\history')$
\State $p_2 \gets \targetdistribution(\history)$
\State $h \gets \dfrac{q_1' \, q_2'}{q_1 \, q_2} \times \dfrac{p_1}{p_2}$ \Comment{$\dfrac{\proposal(\history|\history')\,\prob{\history'}}{\proposal(\history'|\history)\,\prob{\history}}$ at the augmented level}
```
i.e. the proposal ratio is the **ratio of augmented-auxiliary densities**
(`samplepaths` lift × `samplemidpoint` split, each direction), not the marginal
`\samplemidpointalignprob`. Forward `q_1, q_2` are already computed (today they are
discarded). σ-invariance (`\statepath^{(lm)}\compose\statepath^{(mn)}=\statepath^{(ln)}`)
is what makes the reverse target path `\statepath^{(ik)}` the composition of the
old-branch paths, so the forward/reverse auxiliaries pair consistently.

**Prose to update:** §"Subtree prune and regraft without alignment" (~3487–3508)
currently motivates the marginal `\samplemidpointalignprob`; rewrite to state the
augmented path-form (auxiliary state-paths resolve the ins/del ordering; their
densities enter the ratio), cross-referencing `\prunegraftalign`.

## 3. Deletions (all dead once §2 lands)

LaTeX (`doc/tex/main.tex`):
- The entire subsubsection **"Triad gap subgraph as a Pair HMM"** (~2150–2240),
  incl. `\algoref{triadgaphmm}` and the `\triadgapblockprob` definition.
- `\algoref{samplemidpointalignprob}` (~3003–3033) and its preamble (~2835–2870).
- `\algoref{anchorwalklm}`, `\algoref{anchorwalkln}` (~2949–2999) and the line
  (~2949) introducing them.
- `\newcommand` macros (~213–226): `\triadgaphmm`, `\triadgapblockprob`,
  `\samplemidpointalignprob`, `\anchorwalklm`, `\anchorwalkln` — and any
  `\index{}`/cross-refs to them.

TypeScript (`ts/`):
- `mcmc.ts`: `logSampledMidpointAlignProb`, `sumGapBlockProbs`, `anchorWalkLM`,
  `anchorWalkLN`, `AnchorBlock`, `ANCHOR_SET_NUM`, `ANCHOR_SET_DEN`.
- `tkf.ts`: `buildTriadGapHMM`, `TriadGapHMM`, `TriadGapBlockMatrix`,
  `logTriadGapBlockProb`, `classifyTriadGapState`.
- Ports: `ts/wasm/triad-gap-wasm.ts`, the Rust `triad-gap` kernel, the WGSL
  gap-block kernel + its parity script (`run-gap-block-parity.ts`).
- Tests: the `tkf.test.ts` TriadGapHMM/TriadGapBlockMatrix cases; any
  `logSampledMidpointAlignProb` references.

## 4. TS implementation of §2 (after approval)

`PruneGraft` already computes `logProbSampledPaths` (=`q_1`) and `logProbMid`
(=`q_2`). Add the reverse auxiliaries exactly as `PruneGraftAlign` does:
`φ_ij,φ_jk ← AlignTraceback(a_ij), AlignTraceback(a_jk)`;
`φ_ik = ComposeSmideStatePaths(φ_ij,φ_jk)`;
`q_1' = logSampledPathsProb({(i,k)}, i, history, {φ_ik}, params)`;
`q_2' = logSampledMidpointPathProb(i,j,k, history, φ_ik, φ_ij, φ_jk, params)`;
`logHR = (q_1'+q_2') − (q_1+q_2) + (logπ' − logπ)`. Replaces lines 96–97 (the
`logSampledMidpointAlignProb` calls).

## 5. Sequencing / validation gate

1. Land §2 (H-R change) **first**; keep the gap-block machinery temporarily.
2. **DB-validate**: run the `_stat_*db_prunegraft*` per-state flux test on the
   path-form H-R. Symmetric accepted-flux (`N(i→j)≈N(j→i)`) confirms DB-exactness
   and empirically settles the `q_1` inclusion (the open point in
   `prunegraft-augmented-mh-derivation.md` §3). The phantom-`ID` arbiter buckets
   should also stop showing the +0.40-nat bias (that function is gone from the path).
3. Only **after** the flux test passes, execute §3 deletions.

This avoids the `O(p)` fix entirely and removes ~5 LaTeX algorithms + ~10 TS
symbols + 3 port kernels as dead code.
