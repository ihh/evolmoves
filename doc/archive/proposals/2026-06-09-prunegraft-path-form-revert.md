# Proposed LaTeX amendment — `\prunegraft` (SPR): align-form → augmented path-form; delete the triad-gap machinery

_2026-06-09 · Lambda · awaiting author "approved" before editing `doc/tex/main.tex`.
SUPERSEDES the earlier draft of this file (which omitted the branch lifts — the
`math-verifier` ERROR-FOUND). The corrected path-form here mirrors the
approved/landed `\prunegraftalign` fix, minus the x-realignment terms._

## 1. The bug

`\algoref{prunegraft}` (alignment-free SPR) uses `\samplemidpointalignprob` for its
proposal densities `h_1,h_2`. That function (the collapsed alignment marginal, via
the `\triadgaphmm`/anchor-walk machinery) **under-counts phantom-`\insdel` splits by
~0.40 nats** — proven empirically (z=15.9, N=300k) and mechanistically (the
deterministic `(d,s)`-attribution in `\anchorwalklm` counts only one interleaving of
an `l`/`n`-only deletion around a phantom anchor). The exact marginal costs `O(p)`.

It is not needed: like the other moves, SPR is an **augmented** proposal. The
history is alignment-level (matched pairs only), so we sample state paths that pin
the ins/del interleaving, and the path densities enter the Hastings ratio. Using the
path form is exact, `O(1)`, and removes the buggy machinery entirely.

## 2. Worked derivation — to FOLD INTO `main.tex` prose (after \algoref{prunegraft})

> **Hastings ratio (derivation).** As for `\prunegraftalign`, this is an
> {\em involution on (history, auxiliary paths)}:
> ```
>   \history --(sample aux. paths)--> (\pathset, \pathset') --(deterministic)--> \history'
> ```
> Here `\pathset` are the source paths on `\tree'=\{(i,j),(j,k),(l,n)\}` and
> `\pathset'` the destination paths on `\tree''=\{(l,m),(m,n),(i,k)\}`. The move is
> **alignment-free** — `x`'s alignment is *preserved* (`a_{mx}=a_{mj}\compose a_{jx}`,
> deterministic), so no `(j,x)`/`(m,x)` path is resampled: its lift density is identical
> on both sides and cancels, and there is no `\alignnodes` factor (this is the only
> difference from `\prunegraftalign`). Each history is read off its paths deterministically,
> so the reverse move is the order-2 swap `\matchedrev(\history,\pathset,\pathset')=(\history',\pathset',\pathset)`,
> `\matchedrev\circ\matchedrev=\mathrm{id}`, and (discrete, unit Jacobian)
> `h = \proposal(\pathset,\pathset'\mid\history')\targetdistribution(\history') / [\proposal(\pathset,\pathset'\mid\history)\targetdistribution(\history)]`.
>
> Forward (using `\statepath^{(ln)}=\statepath^{(lm)}\compose\statepath^{(mn)}`):
> ```
> P(\pathset,\pathset'|\history) = [P(\pathset_{ij}|a_{ij})P(\pathset_{jk}|a_{jk})P(\pathset_{ln}|a_{ln})]_{p_2} × [P(\statepath^{(lm)},\statepath^{(mn)}|\pathset_{ln})]_{h_1}
> ```
> Reverse (using `\statepath^{(ik)}=\pathset_{ij}\compose\pathset_{jk}`):
> ```
> P(\pathset,\pathset'|\history') = [P(\statepath^{(lm)}|a_{lm})P(\statepath^{(mn)}|a_{mn})P(\statepath^{(ik)}|a_{ik})]_{p_1} × [P(\pathset_{ij},\pathset_{jk}|\statepath^{(ik)})]_{h_2}
> ```
> `P(\cdot|a)` are `\pathtransprob/\pairaligngapprob` terms from `\samplepaths`/`\sampledpathsprob`;
> `h_1`,`h_2` are `\samplemidpoint`/`\samplemidpointpathprob`. The two easily-missed lifts are
> `P(\pathset_{ln}|a_{ln})` (in `p_2`) and `P(\statepath^{(ik)}|a_{ik})` (in `p_1`), hence
> `(l,n)\in\tree'` and `(i,k)\in\tree''`.

## 3. Algorithm change — `\algoref{prunegraft}` body (current 3557–3579)

Replace the body from `\{k\}` through `h \gets (h_2/h_1)(p_1/p_2)` with:
```latex
\State $\{k\} \gets \childrenvia{i}(j,\tree) \setminus \{x\}$  \Comment{Sibling of $x$}
\State $m \gets j$ \Comment{Re-use index of deleted node for new midpoint}
\State $\msa \gets \buildmsa(\history)$
\State $a_{jl} \gets \getpair_{jl}(\msa)$
\State $\tree' \gets \{(i,j), (j,k), (l,n)\}$
\State $\pathset, p_2 \gets \samplepaths(\tree',i,\history,\params)$  \Comment{$p_2 \gets \prob{\pathset|\history}$ (source paths, incl.\ $\pathset_{ln}$)}
\State $\history^{(j)}, \history^{(x)}, \ell_{jx}, a_{jx} \gets \deletebranch(j,x,\history)$
\State \If{$|a_{jl}| = |a_{jx}|$}
\State $\history^{(ik)} \gets \mergebranches(i,j,k,\history^{(j)})$
\State $\statepath^{(lm)}, \statepath^{(mn)}, \history^{(m)}, h_1 \gets \samplemidpoint(l,m,n,\history^{(ik)},\pathset_{ln},\ell_{lm},\params)$ \Comment{$h_1 = \prob{\statepath^{(lm)},\statepath^{(mn)}\mid\pathset_{ln}}$}
\State $a_{lm} \gets \statepathtopairalign(\statepath^{(lm)})$
\State $a_{mj} \gets \left( a_{jl} \compose a_{lm} \right)^T$
\State \If{$|a_{mj}| = |a_{jx}|$}
\State $a_{mx} \gets a_{mj} \compose a_{jx}$
\State $\history' \gets \addbranch(m,x,\history^{(m)},\history^{(x)},\ell_{mx},a_{mx})$
\State $\statepath^{(ik)} \gets \pathset_{ij} \compose \pathset_{jk}$  \Comment{$\statepathtopairalign(\statepath^{(ik)})=a_{ik}$}
\State $\pathset' \gets \{\statepath^{(lm)}, \statepath^{(mn)}, \statepath^{(ik)}\}$
\State $h_2 \gets \samplemidpointpathprob(i,j,k,\history,\statepath^{(ik)},\pathset_{ij},\pathset_{jk},\params)$ \Comment{$h_2 = \prob{\pathset_{ij},\pathset_{jk}\mid\statepath^{(ik)}}$}
\State $\tree'' \gets \{(l,m), (m,n), (i,k)\}$
\State $p_1 \gets \sampledpathsprob(\tree'',l,\history',\pathset',\params)$  \Comment{$p_1 \gets \prob{\pathset'|\history'}$ (dest paths, incl.\ $\statepath^{(ik)}$)}
\State $p_1 \gets p_1 \times \targetdistribution(\history')$  \Comment{$\prob{\history',\pathset'}$}
\State $p_2 \gets p_2 \times \targetdistribution(\history)$  \Comment{$\prob{\history,\pathset}$}
\State $h \gets (h_2 / h_1) \times (p_1 / p_2)$  \Comment{$\proposal(\history,\pathset|\history')\,\prob{\history',\pathset'}\,/\,(\proposal(\history',\pathset'|\history)\,\prob{\history,\pathset})$}
```
This also fixes the `\statepath`/`\statepath^{(ln)}` naming slip (now `\pathset_{ln}`
consistently) the reviewer flagged. `\samplemidpointpathprob` here is the 7-arg
path-density form `\samplemidpointpathprob(l,m,n,\history,\statepath^{(ln)},\statepath^{(lm)},\statepath^{(mn)},\params)`
already used by `\splitandalignprob` — applied to `(i,j,k)` with input `\statepath^{(ik)}`.

## 4. Deletions (now dead — `\samplemidpointalignprob` had only this one caller)

LaTeX: subsubsection **"Triad gap subgraph as a Pair HMM"** (incl. `\algoref{triadgaphmm}`,
`\triadgapblockprob`); `\algoref{samplemidpointalignprob}` + preamble; `\algoref{anchorwalklm}`,
`\algoref{anchorwalkln}`; `\newcommand`s `\triadgaphmm`,`\triadgapblockprob`,`\samplemidpointalignprob`,
`\anchorwalklm`,`\anchorwalkln` (and `\index`/cross-refs).

TS: `logSampledMidpointAlignProb`, `sumGapBlockProbs`, `anchorWalkLM`, `anchorWalkLN`,
`AnchorBlock`, `ANCHOR_SET_NUM`, `ANCHOR_SET_DEN` (`mcmc.ts`); `buildTriadGapHMM`,
`TriadGapHMM`, `TriadGapBlockMatrix`, `logTriadGapBlockProb`, `classifyTriadGapState`
(`tkf.ts`); `ts/wasm/triad-gap-wasm.ts`, the Rust `triad-gap` kernel, the WGSL gap-block
kernel + `run-gap-block-parity.ts`; the `tkf.test.ts` TriadGapHMM/Matrix cases.

## 5. Downstream TS for §3 (after approval)

`PruneGraft`: `tempTree = {(i,j),(j,k),(l,n)}` for the forward `SamplePaths` (its
density becomes the forward H-R term, not discarded); `phi_lm,phi_mn,_,h1 =
SampleMidpoint(l,m,n, history_ik, sampledPaths.get(l,n), l_lm)`; after the guards,
`phi_ik = ComposeSmideStatePaths(sampledPaths.get(i,j), sampledPaths.get(j,k))`;
`h2 = logSampledMidpointPathProb(i,j,k, history, phi_ik, sampledPaths.get(i,j), sampledPaths.get(j,k))`;
`tempTreePrime = {(l,m),(m,n),(i,k)}` with `proposedPaths = {lm,mn,(i,k)=phi_ik}`;
`logHR = (h2 - h1) + (logSampledPathsProb(tempTreePrime,...) - p2) + (logπ' - logπ)`.
The two `logSampledMidpointAlignProb` calls (and the function) go away. Then the
§4 deletions; then DB-validate alongside the PGA adjacent-ins/del test.
