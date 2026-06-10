# Proposed LaTeX amendment (FAST-TRACK) — `\prunegraftalign` two-term Hastings-ratio fix

_2026-06-09 · Lambda · awaiting author "approved" before editing `doc/tex/main.tex`.
Math signed off by the author and by an independent `math-verifier` pass
(`doc/findings/math-review-spra-augmented-mh-verification-target.md`)._

## 1. The bug

`\algoref{prunegraftalign}` (SPRA) computes `h=(h_2/h_1)(p_1/p_2)(\pi'/\pi)` but the
augmented proposal densities are missing two single-branch path-lift factors:
- forward `p_2` omits `P(\statepath^{(ln)}\mid\pairwise_{ln})` — line 3470 computes
  it as `p^{(ln)}` and discards it ("returned but not needed");
- reverse `p_1` omits `P(\statepath^{(ik)}\mid\pairwise_{ik})` — never computed.

The true ratio is `(h_2/h_1)(p_1/p_2)\,[P(\statepath^{(ik)}|\pairwise_{ik})/P(\statepath^{(ln)}|\pairwise_{ln})]\,(\pi'/\pi)`.
These factors equal 1 only when the relevant branch has no adjacent ins/del, so the
per-state DB fixtures (which rarely place adjacent ins/del on `(l,n)`/`(i,k)`) never
exercised it. The TS `PruneGraftAlign` has the identical omission (it computes
`φ_ik = φ_ij∘φ_jk` but never adds `(l,n)`/`(i,k)` to its `SamplePaths` trees).

## 2. Worked derivation — to FOLD INTO `main.tex` prose (new paragraph before \algoref{prunegraftalign})

> **Hastings ratio (derivation).** *The move is an involution on
> (history, auxiliary paths).* Because the history is alignment-level (a pairwise
> alignment fixes matched pairs but not the ins/del interleaving), we cannot move
> directly between histories reversibly; instead we sample a set of auxiliary state
> paths that pin the interleaving, and arrange the move as
> ```
>   \history  --(sample auxiliary paths)-->  (\pathset, \pathset')  --(deterministic)-->  \history'
> ```
> where `\pathset` are the paths on the **source** branches `\tree'=\{(i,j),(j,k),(j,x),(l,n)\}`
> and `\pathset'` the paths on the **destination** branches `\tree''=\{(l,m),(m,n),(m,x),(i,k)\}`.
> Each history is read off its paths deterministically (`a_b=\statepathtopairalign(\cdot)`),
> so **both** maps `(\pathset,\pathset')\to\history` and `(\pathset,\pathset')\to\history'`
> are deterministic. The reverse move samples the *same* auxiliary set and reads the
> roles the other way: it is the **order-2 permutation that swaps `\pathset \leftrightarrow \pathset'`**.
> Concretely the involution is `\Phi(\history,\pathset,\pathset') = (\history',\pathset',\pathset)`,
> `\Phi\circ\Phi=\mathrm{id}`. For a discrete state (unit Jacobian) the augmented
> Metropolis-Hastings acceptance is therefore
> `h = \dfrac{\proposal(\pathset,\pathset'\mid\history')\,\targetdistribution(\history')}
>            {\proposal(\pathset,\pathset'\mid\history)\,\targetdistribution(\history)}`,
> and the whole derivation below is just evaluating the two augmented proposal densities.
>
> The forward proposal factorises (using `\statepath^{(ln)}=\statepath^{(lm)}\compose\statepath^{(mn)}`,
> so the lone consistent `\statepath^{(ln)}` collapses the sum over it):
> ```
> P(\pathset,\pathset'\mid\history)
>  = P(\pathset_{ij}|a_{ij}) P(\pathset_{jk}|a_{jk}) P(\pathset_{jx}|a_{jx}) P(\statepath^{(ln)}|a_{ln})   [= p_2]
>    × P(\statepath^{(lm)},\statepath^{(mn)}|\statepath^{(ln)}) P(\statepath^{(mx)}|S_m,S_x)               [= h_1]
> ```
> and the reverse, symmetrically (`\statepath^{(ik)}=\pathset_{ij}\compose\pathset_{jk}`):
> ```
> P(\pathset,\pathset'\mid\history')
>  = P(\statepath^{(lm)}|a_{lm}) P(\statepath^{(mn)}|a_{mn}) P(\statepath^{(mx)}|a_{mx}) P(\statepath^{(ik)}|a_{ik})  [= p_1]
>    × P(\pathset_{ij},\pathset_{jk}|\statepath^{(ik)}) P(\pathset_{jx}|\pathset_{ij},\pathset_{jk})                [= h_2]
> ```
> Every `P(\cdot|a_\cdot)` is a `PathTransProb/PairAlignGapProb` term returned by
> `\samplepaths`/`\sampledpathsprob`; `h_1`/`h_2` are the `\splitandalign`/`\splitandalignprob`
> densities. Thus `h=(h_2/h_1)(p_1/p_2)(\pi'/\pi)` is exact **provided** `p_2` includes the
> `(l,n)` lift `P(\statepath^{(ln)}|a_{ln})` and `p_1` the `(i,k)` lift
> `P(\statepath^{(ik)}|a_{ik})` — which is why `(l,n)` and `(i,k)` are placed in `\tree'`,
> `\tree''` respectively below.

## 3. Algorithm change — quote + replacement

**CURRENT** (`doc/tex/main.tex` 3460–3483) — abbreviated to the changed lines:
```latex
\State $\tree' \gets \{(i,j), (j,k), (j,x)\}$
\State $\pathset, p_2 \gets \samplepaths(\tree',i,\history,\params)$  \Comment{$p_2 \gets \prob{\pathset|\history}$}
...
\State $M_{ln} \gets \jointpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\branch_{ln})$
\State $\statepath^{(ln)}, p^{(ln)} \gets \aligntraceback(M_{ln},\len_l,\len_n,\pairwise_{ln})$ \Comment{$p^{(ln)}$ returned but not needed}
\State $\envcoords \gets \epsilon$ \Comment{Empty $\envcoords$ selects a global envelope}
\State $\statepath^{(lm)}, \statepath^{(mn)}, \statepath^{(mx)}, \history', h_1 \gets \splitandalign(l,m,n,x,\history^{(ik)},\history^{(x)},\statepath^{(ln)},\ell_{lm},\ell_{mx},\guidemsa,K,\envcoords,\params)$
\State $\pathset' \gets \{\statepath^{(lm)}, \statepath^{(mn)}, \statepath^{(mx)}\}$
\State $\msa' \gets \buildmsa(\history')$
\State $h_2 \gets \splitandalignprob(i,j,k,x,\history,\pathset,\msa',K,\envcoords,\params)$
\State $\tree'' \gets \{(l,m), (m,n), (m,x)\}$
\State $p_1 \gets \sampledpathsprob(\tree'',l,\history',\pathset',\params)$
\State $p_1 \gets p_1 \times \targetdistribution(\history')$
\State $p_2 \gets p_2 \times \targetdistribution(\history)$
\State $h \gets (h_2 / h_1) \times (p_1 / p_2)$
```

**PROPOSED** (changes: `(l,n)` into `\tree'`; delete the now-redundant `M_{ln}`+`\aligntraceback`
lines since `\samplepaths` returns `\pathset_{ln}` and its density; feed `\pathset_{ln}`;
compose `\statepath^{(ik)}`; add it to `\pathset'`; `(i,k)` into `\tree''`; restore the
probability-annotation comments):
```latex
\State $\tree' \gets \{(i,j), (j,k), (j,x), (l,n)\}$
\State $\pathset, p_2 \gets \samplepaths(\tree',i,\history,\params)$  \Comment{$p_2 \gets \prob{\pathset|\history}$ (source paths, incl.\ $\pathset_{ln}$)}
...
\State $\envcoords \gets \epsilon$ \Comment{Empty $\envcoords$ selects a global envelope}
\State $\statepath^{(lm)}, \statepath^{(mn)}, \statepath^{(mx)}, \history', h_1 \gets \splitandalign(l,m,n,x,\history^{(ik)},\history^{(x)},\pathset_{ln},\ell_{lm},\ell_{mx},\guidemsa,K,\envcoords,\params)$
\State $\statepath^{(ik)} \gets \pathset_{ij} \compose \pathset_{jk}$  \Comment{reverse-direction target path; $\statepathtopairalign(\statepath^{(ik)})=a_{ik}$}
\State $\pathset' \gets \{\statepath^{(lm)}, \statepath^{(mn)}, \statepath^{(mx)}, \statepath^{(ik)}\}$
\State $\msa' \gets \buildmsa(\history')$
\State $h_2 \gets \splitandalignprob(i,j,k,x,\history,\pathset,\msa',K,\envcoords,\params)$
\State $\tree'' \gets \{(l,m), (m,n), (m,x), (i,k)\}$
\State $p_1 \gets \sampledpathsprob(\tree'',l,\history',\pathset',\params)$  \Comment{$p_1 \gets \prob{\pathset'|\history'}$ (dest paths, incl.\ $\statepath^{(ik)}$)}
\State $p_1 \gets p_1 \times \targetdistribution(\history')$  \Comment{$\prob{\history',\pathset'}$}
\State $p_2 \gets p_2 \times \targetdistribution(\history)$  \Comment{$\prob{\history,\pathset}$}
\State $h \gets (h_2 / h_1) \times (p_1 / p_2)$  \Comment{$\proposal(\history,\pathset|\history')\prob{\history',\pathset'}\,/\,(\proposal(\history',\pathset'|\history)\prob{\history,\pathset})$}
```
(`\statepath^{(ik)}` enters `\pathset'` so that `\sampledpathsprob(\tree'',\ldots)` evaluates
`P(\statepath^{(ik)}|a_{ik})`; `\samplepaths(\tree',\ldots)` with `(l,n)\in\tree'` evaluates
`P(\pathset_{ln}|a_{ln})` into `p_2`.)

## 4. Downstream (apply after LaTeX approval)

TS `mcmc.ts` `PruneGraftAlign`: add `makeBranchKey(l,n)` to the forward `tempTree`
(SamplePaths) and `makeBranchKey(i,k)` to the reverse `tempTreePrime` (SampledPathsProb);
`phi_ik = ComposeSmideStatePaths(...)` already exists — add it to `proposedPaths`. No
other call sites use these trees. Then DB-validate on a fixture built so `(l,n)` and
`(i,k)` carry adjacent ins/del (so the two restored factors are ≠ 1 and the test can see
them); accepted-flux symmetry `N(i→j)≈N(j→i)` is the gate.

## 5. Notation note for the author

The algorithm uses `\pathset` (source) / `\pathset'` (destination) — unambiguous, and what
I've annotated. The §2 prose can additionally name `\psi=\pathset` (source) and
`\phi=\pathset'` (destination) if you want the Greek back; I left it in container form to
avoid re-introducing the `\psi`/`\phi` direction muddle. Tell me which you prefer and I'll
match it in the folded prose.
