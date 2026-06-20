# LaTeX amendment (propose-first): unified reattachment moves — PASS 1 (core algorithms)

**Status:** propose-first text for IH approval.  Nothing in `doc/tex/main.tex` is edited until approved.  This is
**Pass 1** = the two core algorithms (`\pgamtm`, `\pgmtm`), the `w_z` augmented-target weight, and the detailed-balance
derivation.  **Pass 2** (after this is approved) = the `\undated`/`\dated` length-proposal wrapper sections, the
`attach ∈ {uniform,reachD,nn}` prose, the NNI/NNIA folding, and the removals (`\pgag`, `\stayweight`, sliced SlideNode).
Architecture + naming approved in `doc/proposals/unified-reattach-mtm.md`.

---

## A. What Pass 1 replaces

Replace the bodies of `\secref{prunegraftalign}` (3296–3389) and `\secref{prunegraft}` (3391–3491) with the two core
algorithms below, and **remove** `\secref{pgag}` (3498–3576) entirely (its MTM scaffolding is subsumed; its multi-branch
candidate set is the design IH removed).  PGA / PG remain as the `K=1, attach=uniform, undated` reductions, kept as the
worked base cases.  The undated/dated wrappers and attach policies (Pass 2) plug into the `\Call` sites flagged below.

## B. New macros (add to the preamble macro block near 232)

```latex
\newcommand\pgamtm{{\tt PGAMTM}}        % realigning multiple-try reattach (core)
\newcommand\pgmtm{{\tt PGMTM}}          % non-realigning multiple-try reattach (core)
\newcommand\undatedpgamtm{{\tt undatedPGAMTM}}
\newcommand\datedpgamtm{{\tt datedPGAMTM}}
\newcommand\undatedpgmtm{{\tt undatedPGMTM}}
\newcommand\datedpgmtm{{\tt datedPGMTM}}
\newcommand\reattachweight{{\tt ReattachWeight}}
% \targetdistribution^{\rm marg} already in use (\slidenode, 3678): the pendant-marginal
%   \targetdistribution^{\rm marg}(\history') = \targetdistribution(\history') / \prob{\statepath^{(mx)}\mid\ancseq_m,\ancseq_x}
%   (keystone: the \alignnodes conditional density of the sampled pendant path cancels the sampled a_mx).
```

## C. New `\subsubsection{Multiple-try reattachment (\pgmtm\ and \pgamtm)}`

> Prose intro:

`\pgmtm` and `\pgamtm` are the multiple-try \cite{LiuLiangWong2000} generalisations of `\prunegraft` and
`\prunegraftalign`.  Unlike a single-try SPR they propose, on **one** target branch chosen by an attachment sub-proposal
`\proposal_{\rm att}` (\secref{TODO-pass2-attach}: uniform, reach-`d`, or nearest-neighbour `i\!=\!l`), a set of `K`
candidate **length tuples**, score each by its posterior weight, and sample one in proportion — the multiple-try is over
the continuous reattachment lengths, never over branches.  The branch-length sub-proposal is supplied by an
`\undated`/`\dated` timing wrapper (\secref{TODO-pass2-timing}): `\undated` draws a free offset and (optionally) a fresh
pendant length; `\dated` draws a time-valid node age and clock rates.  `\pgamtm` realigns the moved subtree at each
candidate via `\splitandalign` and scores it by the alignment-marginal weight; `\pgmtm` carries the pendant alignment
through unchanged (`a_{mx}=a_{mj}\compose a_{jx}$, the guards of `\prunegraft`) and does no Forward.

### C.1 The per-candidate weight (augmented-target form)

The candidate weight is the importance weight `W=\targetdistribution_{\rm aug}/\proposal` of the multiple-try Metropolis
(\cite{LiuLiangWong2000}, Theorem 1, with `\lambda(x,y)=1/[\proposal(x,y)\proposal(y,x)]`).  The augmented target lifts
each adjacent-branch alignment to its state path, `\targetdistribution_{\rm aug}=\targetdistribution\cdot\prod_b
\prob{\statepath_b\mid\pairwise_b}`, and marginalises the pendant; for the realigning move,

```latex
W_k \;=\; \underbrace{\targetdistribution^{\rm marg}(\history'_k)}_{\text{pendant-marginal target}}
        \;\cdot\;
        \underbrace{\prob{\statepath^{(lm)}\!\mid a_{lm}}\,\prob{\statepath^{(mn)}\!\mid a_{mn}}\,\prob{\statepath^{(ik)}\!\mid a_{ik}}}_{\text{destination path-lifts (augmented target)}}
        \;\cdot\;
        \frac{\ell_{ln}}{\,h^{\rm mid}_k\;q(\ell_{mx}^{k})\,},
```

where `h^{\rm mid}_k=\prob{\statepath^{(lm)},\statepath^{(mn)}\mid\statepath^{(ln)}}` is the `\samplemidpoint` density
(the forward proposal of the split paths), `\ell_{ln}` the offset Jacobian `d\ell_{lm}/du`, and `q` the pendant-length
proposal (`q\equiv` degenerate at `\ell_{jx}` when the timing wrapper inherits the pendant).  The pendant alignment is
**not** in `W_k`: `\targetdistribution^{\rm marg}` integrates it out exactly (the keystone identity), and the chosen
candidate's `a_{mx}` is instantiated only after selection.  The non-realigning `\pgmtm` weight is identical with
`\targetdistribution^{\rm marg}\to\targetdistribution` (no pendant marginal — the carried `a_{mx}` makes the pendant lift
cancel) and `h^{\rm mid}_k$ the bare `\samplemidpoint` density.

> The destination path-lifts in the **numerator** (augmented target), with the `\samplemidpoint` density in the
> **denominator** (forward proposal), is the load-bearing structure: the lifts and `h^{\rm mid}` sit on opposite sides of
> the ratio, so the product-vs-fibre quantity `\prob{\statepath^{(lm)}\mid a_{lm}}\prob{\statepath^{(mn)}\mid a_{mn}}-
> \prob{\statepath^{(ln)}\mid a_{ln}}h^{\rm mid}` is a legitimate acceptance factor, not a base-measure defect — verified
> detailed-balance-exact by per-state flux (`_stat_db_pga_mtm_wz.test.ts`, $\max|\log\text{flux-ratio}|=0.079$).

### C.2 `\reattachweight` (pseudocode)

```latex
\begin{algorithm}
\caption{$\reattachweight(j,x,l,n,\history,(\ell_{lm},\ell_{mx},\ell_{mn}),q,\params;\ \mathtt{realign})$}
\alglabel{reattachweight}
\algrequire{Prune node $j$, pendant $x$; target $(l,n)$; one length tuple; pendant proposal $q$;
  flag \texttt{realign}.  Node convention as \prunegraftalign.}
\algensure{Forward weight $W$, the realigned history $\history'$, and the reverse-density pieces $(p_1,h_2)$ for the home stratum.}
\begin{algorithmic}[1]
\State $\guidemsa\gets\buildmsa(\history)$;\ \ $\{k\}\gets\childrenvia{i}(j,\tree)\setminus\{x\}$
\State $\tree'\gets\{(i,j),(j,k),(j,x),(l,n)\}$;\ \ $\pathset,p_2\gets\samplepaths(\tree',i,\history,\params)$
\State $\history^{(j)},\history^{(x)},\ell_{jx},a\gets\deletebranch(j,x,\history)$;\ \ $\history^{(ik)},\_\,,\_\gets\mergebranches(i,j,k,\history^{(j)})$;\ \ $m\gets j$
\If{\texttt{realign}}
  \State $\statepath^{(lm)},\statepath^{(mn)},\statepath^{(mx)},\history',h_1,h^{\rm mid},h^{\rm aln}\gets\splitandalign(l,m,n,x,\history^{(ik)},\history^{(x)},\pathset_{ln},\ell_{lm},\ell_{mx},\guidemsa,\infty,\epsilon,\params)$
  \State $\targetdistribution^{\rm marg}(\history')\gets\targetdistribution(\history')\,/\,h^{\rm aln}$ \Comment{keystone: $a_{mx}$ cancels}
\Else
  \State $\statepath^{(lm)},\statepath^{(mn)},\history^{(m)},h^{\rm mid}\gets\samplemidpoint(l,m,n,\history^{(ik)},\pathset_{ln},\ell_{lm},\params)$;\ carry $a_{mx}=a_{mj}\compose a_{jx}$ (guards); $\history'\gets\addbranch(\dots)$
  \State $\targetdistribution^{\rm marg}(\history')\gets\targetdistribution(\history')$ \Comment{no pendant marginal}
\EndIf
\State $\statepath^{(ik)}\gets\pathset_{ij}\compose\pathset_{jk}$
\State $L_{\rm fwd}\gets\sampledpathsprob(\{(l,m)\},l,\history',\{\statepath^{(lm)}\},\params)+\sampledpathsprob(\{(m,n)\},m,\history',\{\statepath^{(mn)}\},\params)+\sampledpathsprob(\{(i,k)\},i,\history',\{\statepath^{(ik)}\},\params)$
\State $W\gets\targetdistribution^{\rm marg}(\history')\cdot e^{L_{\rm fwd}}\cdot\ell_{ln}\,/\,(h^{\rm mid}\cdot q(\ell_{mx}))$
\Statex \Comment{Reverse (home) weight, SAME augmented-target form returning to $\history$ — NOT raw $p_1h_2$ (the \pgag/$(\star)$ shape); this is what \texttt{\_stat\_db\_pga\_mtm\_wz} scored.}
\State $h^{\rm mid}_{\rm rev},h^{\rm aln}_{\rm rev}\gets\splitandalignprobdecomposed(i,j,k,x,\history,\pathset,\dots)$ \Comment{reverse split $+$ pendant-align densities}
\State $L_{\rm rev}\gets\sampledpathsprob(\{(i,j)\},i,\history,\{\pathset_{ij}\})+\sampledpathsprob(\{(j,k)\},j,\history,\{\pathset_{jk}\})+\sampledpathsprob(\{(l,n)\},l,\history,\{\pathset_{ln}\})$
\State $\targetdistribution^{\rm marg}(\history)\gets\targetdistribution(\history)/h^{\rm aln}_{\rm rev}$ (realign) or $\targetdistribution(\history)$ (non-realign)
\State $\widetilde W\gets\targetdistribution^{\rm marg}(\history)\cdot e^{L_{\rm rev}}\cdot\ell_{ik}\,/\,(h^{\rm mid}_{\rm rev}\cdot q(\ell_{jx}))$ \Comment{home-stratum weight at $K=1$}
\\
\Return $W,\history',\widetilde W$
\end{algorithmic}
\end{algorithm}
```

### C.3 `\pgamtm` / `\pgmtm` (the MTM loop)

```latex
\begin{algorithm}
\caption{$\pgamtm/\pgmtm(j,x,\history,\proposal_{\rm att},K,q,\params;\ \mathtt{realign})$}
\alglabel{pgamtm}
\algrequire{Prune $(j,x)$; attachment sub-proposal $\proposal_{\rm att}$ (one target branch + $K$ length tuples on it);
  pendant proposal $q$; \texttt{realign}.}
\algensure{The (re-grafted, possibly re-aligned) history and the MTM acceptance.}
\begin{algorithmic}[1]
\State $(l,n)\sim\proposal_{\rm att}$ \Comment{ONE target branch (uniform / reach-$d$ / nearest-neighbour $i\!=\!l$)}
\For{$k=1\ldots K$}
  \State $(\ell_{lm}^k,\ell_{mx}^k,\ell_{mn}^k)\sim\proposal_{\rm att}$ \Comment{undated: $u^k,\ q$; dated: node age $+$ clock rates}
  \State $W_k,\history'_k,p_1^k,h_2^k\gets\reattachweight(j,x,l,n,\history,(\ell_{lm}^k,\ell_{mx}^k,\ell_{mn}^k),q,\params;\mathtt{realign})$
\EndFor
\State select $k^\star$ with probability $W_{k^\star}/\sum_k W_k$
\State build the reference set at $\history'_{k^\star}$: $K-1$ fresh reverse trials (call \reattachweight\ from $\history'_{k^\star}$,
       grafting $x$ on $\canonical{ik}$), plus the home stratum $\widetilde W_{k^\star}$ (the present $\history$ at its
       augmented-target reverse weight from \reattachweight, carrying its own $u_r=\ell_{ij}/(\ell_{ij}+\ell_{jk})$,
       $\ell_{jx}$, pendant factor $1/q(\ell_{jx})$)
\State accept with $A=\min\!\bigl(1,\ \sum_k W_k/\sum_k\widetilde W_k\bigr)$; on acceptance instantiate $a_{mx}$ at $k^\star$ (realign) or as carried (non-realign)
\\
\Return $\history'_{k^\star}$ (or $\history$), accept/reject
\end{algorithmic}
\end{algorithm}
```

## D. Detailed-balance derivation (`\paragraph{Hastings ratio.}`)

> New prose, replacing PGA's 3360–3389 (which it subsumes — PGA = `K=1` single-try):

`\pgamtm` is the importance-weight multiple-try Metropolis of \cite{LiuLiangWong2000} on the **augmented** state
`(\history,\pathset)`, with the four adjacent-branch paths `\{\statepath^{(ij)},\statepath^{(jk)},\statepath^{(ln)}\}`
(and their destinations `\{\statepath^{(lm)},\statepath^{(mn)},\statepath^{(ik)}\}`) lifted by
`\targetdistribution_{\rm aug}=\targetdistribution\cdot\prod_b\prob{\statepath_b\mid\pairwise_b}`, which marginalises to
`\targetdistribution` because `\sum_{\statepath_b}\prob{\statepath_b\mid\pairwise_b}=1` on each branch (\secref{alignsubtree}).
The destination path-lifts enter `W_k` as augmented-target factors (numerator); the `\samplemidpoint` density
`h^{\rm mid}` is the forward proposal of those paths (denominator).  At `K=1` the selection is trivial and the move is a
Metropolis–Hastings update with `A=\min(1,W_1/\widetilde W_1)`; expanding,
```latex
\log\frac{W_1}{\widetilde W_1}
 = \bigl[\log\targetdistribution^{\rm marg}(\history')-\log\targetdistribution^{\rm marg}(\history)\bigr]
 + \bigl[(L_{lm}{+}L_{mn}{+}L_{ik})-(L_{ij}{+}L_{jk}{+}L_{ln})\bigr]
 + (h^{\rm mid}_{\rm rev}-h^{\rm mid}_{\rm fwd}) + \log\tfrac{\ell_{ln}}{\ell_{ik}} ,
```
the augmented-MH refreshment ratio with the split-auxiliary densities landing as `P(u')/P(u)=h^{\rm mid}_{\rm rev}/
h^{\rm mid}_{\rm fwd}`.  Pruning is deterministic, so `\Bprime` and the reference strata coincide forward and reverse; the
present state occupies the home stratum, and the continuous `(u_r,\ell_{jx})` it carries is what makes the resampled
offset/pendant reversible (\cite{Neal2003}).  `\pgmtm` is identical with the pendant marginal removed (carried `a_{mx}`,
its lift cancelling), recovering the alignment-free `\prunegraft` ratio at `K=1`.

> Numerical confirmation (footnote/remark): per-state detailed balance holds to Monte-Carlo precision —
> `\max|\log\text{flux-ratio}|=0.079` over an 80k-iteration chain on a non-degenerate adjacent-ins/del fixture, matching
> the validated `\prunegraftalign` control (0.089); `_stat_db_pga_mtm_wz.test.ts`.  This is the criterion-free arbiter (no
> reference kernel): the move is a different augmentation of `\targetdistribution` than `\prunegraftalign`, with the same
> stationary distribution.

---

---

# PASS 2 (core framing approved 2026-06-19): timing wrappers, attach policy, removals

## E. Clean separation: the two factors a wrapper/policy contributes

The full move acceptance factorises into the core MTM ratio (Pass 1) times an **attachment-selection** ratio:
```latex
A=\min\!\Big(1,\ \frac{\sum_k W_k}{\sum_k\widetilde W_k}\cdot
   \underbrace{\frac{\proposal_{\rm att}(\text{reverse target}\mid\history')}{\proposal_{\rm att}(\text{forward target}\mid\history)}}_{\text{attach-selection ratio}}\Big).
```
- The **timing wrapper** (`\undated`/`\dated`) supplies the per-candidate **length tuple and its proposal density**,
  living **inside** `W_k` (the `\ell_{ln}/(h^{\rm mid}_k q)` factor of C.1, or its dated replacement).
- The **`\attach` policy** supplies the **target-branch sub-proposal** `\proposal_{\rm att}` (which one branch, drawn
  how), contributing only the move-level selection ratio above.

This makes every legacy move a `(\text{timing})\times(\text{attach})\times K` setting with no duplicated machinery.

## F. The `\undated` and `\dated` timing wrappers

### F.1 `\undated` (Mode 1 — free lengths)
For each trial `k`, draw the offset `u^k\sim\uniform(0,1)`, set `\ell_{lm}^k=u^k\ell_{ln}`,
`\ell_{mn}^k=(1-u^k)\ell_{ln}` (preserving the `l`--`n` total), and the pendant length either **inherited**
(`\ell_{mx}^k=\ell_{jx}`, `q` degenerate) or **resampled** (`\ell_{mx}^k\sim q`, default the branch-length prior of
`\secref{treeprior}` so the `\ell_{mx}` prior cancels and selection is likelihood-driven).  The per-candidate factor in
`W_k` is the offset Jacobian over the proposal density, `\ell_{ln}/(h^{\rm mid}_k\,q(\ell_{mx}^k))$, exactly as written in
C.1.  Reductions: `K=1`, inherited `\Rightarrow\prunegraftalign`/`\prunegraft` (the offset-Jacobian
`\ell_{ln}/\ell_{ik}` is the only surviving length factor, matching 3925); `K>1`, resampled `\Rightarrow` the former
`spraPendantMTM` (3877), whose `W_k`, home stratum, and continuous-reversibility argument move here verbatim — now in
the `w_z` augmented-target form (re-validated, gate 2).

### F.2 `\dated` (Mode 2 — time-valid lengths)
The `l`--`n` total is **not** preserved; lengths are derived from node ages and clock rates.  Draw the new node age
`\nodeage_m^k\sim\uniform(\max(\nodeage_x,\nodeage_n),\ \nodeage_l)` and the three created edges' clock rates from the
clock prior; the pendant carries its **rate** `\clockrate_{mx}=\clockrate_{jx}` (not its length); derived lengths
`\ell_{lm}^k=\clockrate_{lm}^k(\nodeage_l-\nodeage_m^k)` etc.\ feed `\splitandalign` exactly as Mode 1.  The C.1 factor
`\ell_{ln}/(h^{\rm mid}_k\,q)` is **replaced** by the time-valid block: the per-candidate factor becomes the reverse/forward
height density `\bigl[\nodeage_l-\max(\nodeage_x,\nodeage_n)\bigr]/h^{\rm mid}_k` with the tree-prior ratio
`\prob{\tree',\{\nodeage\}'}/\prob{\tree,\{\nodeage\}}` folded into `\targetdistribution^{\rm marg}`, the clock prior
cancelling (created-rate prior = proposal density; carried rate identical both sides — the cancellation principle of
`\secref{timevalidspr}`).  Drawing ages/rates directly in the chain's continuous coordinates keeps the map a unit-Jacobian
coordinate permutation (preserving the rate, not the length, of `(m,x)`).  The `\dated` attach (`\bvalid`) supplies the
non-cancelling count ratio in the §E selection factor.  Reductions: `K=1\Rightarrow` the former `\timevalidspr` (4604);
`K>1, resampled\Rightarrow` the former `\timevalidreattach` (4694).  **All `\dated` cases re-validated under `w_z`, gate 5**
(the prior validations used the `(\star)` weight, a different kernel).  Mode-2 candidates must re-key the per-branch
`\clockrate` slot consistently (memory `mode2-mode1-topology-move-corruption`).

## G. The `\attach` sub-proposal `\proposal_{\rm att}` (one branch, single draw)

- **`uniform`:** the target `(l,n)\sim\uniform` over the contracted-tree branches; symmetric (count equal forward and
  reverse), selection ratio `=1`.  The `\prunegraftalign`/`\prunegraft` default.
- **`reachD`:** the distance-weighted `\proposal_d` of `\secref{slidenode}` (concentrated within reach `d` of the pruned
  node), drawn as **one** target — *not* a scored set.  Asymmetric (graph distance differs after the slide), so the
  selection ratio `\proposal_d(\text{rev})/\proposal_d(\text{fwd})\neq1` is restored (the former `\slidenode`/
  `\slidenodealign`, single-MH row only).
- **`nn` (`i=l`):** the target is a nearest-neighbour branch of `j` — the identity *"NNI is just an SPR with `i=l$"*
  (3495).  `\pgmtm` with `\attach=nn` is NNI; `\pgamtm` with `\attach=nn` is NNIA; the selection ratio is the
  nearest-neighbour count (symmetric for an internal edge, `=1`).

The NNI/NNIA prose (3493–3496) is replaced by the single sentence above plus a pointer to `\pgmtm`/`\pgamtm`.

## H. Removals (multiple-branch scoring — IH decision 4)

Delete outright:
- `\secref{pgag}` (3498–3576): section body, `\alglabel{pgag}` (3522), `\alglabel{stayweight}` (3559).  Its MTM
  importance-weight derivation is preserved (moved into Pass 1's D); its **multi-branch candidate set** is the removed
  design.
- The **sliced** SlideNode kernels in `\secref{slidenode}` (3672–3781): the `\slicedslidenode`/`\slicedslidenodealign`
  rows of the four-kernel table and their algorithm lines (they score multiple sheets/branches).  Keep the single-MH
  `\slidenode`/`\slidenodealign` as the `\attach=reachD` policy (§G); keep the `\sliceSampleMulti` engine
  (3578–3652) — it is still used by `SliceBranch` (branch-length slice sampling), a different family.
- Macros (preamble ~232–233): `\pgag`, `\stayweight`, and `\slicedslidenode`/`\slicedslidenodealign` if unreferenced
  after the rewrite.

Cross-reference sweep (point at `\pgamtm`/`\pgmtm` or the new section): `\pgag` references in `spraPendantMTM`
(3890, 3903), `\slidenode` (3678, 3703), `\timevalidreattach` (4696); the CLAUDE.md LaTeX↔TS table rows for
PG/PGA/PGAG/SlideNode; the macro glossary.

## I. Final §3.10 layout after the amendment
1. `\prunegraftalign`→ **`\subsubsection{Multiple-try reattachment (\pgmtm, \pgamtm)}`** — core (Pass 1 C/D), with PGA/PG
   as the `K=1, uniform, undated` base cases.
2. **`\undated`/`\dated` timing wrappers** (Pass 2 F) — folds `spraPendantMTM`, `timevalidspr`, `timevalidreattach`.
3. **`\attach` policies** (Pass 2 G) — folds `slidenode` (single kernels), NNI/NNIA.
4. *(removed: `\secref{pgag}`, sliced SlideNode)*.
5. `\sliceSampleMulti`/`SliceBranch` (3578–3652) — unchanged.
