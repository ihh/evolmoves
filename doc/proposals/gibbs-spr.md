# Proposal: `gibbsSPR` — multiple-try (Gibbs-like) subtree prune-and-regraft

**Status:** proposed, awaiting approval (LaTeX-spec change + new move).
**Author:** drafted for IH review, 2026-06-16.
**Motivation source:** the topology-mixing investigation
(`doc/findings/replica-exchange-mixing-2026-06-15.md`) eliminated run-strategy
levers (tempering, multi-start) and pointed at the **move kernel** as the 12-leaf
mixing ceiling. `gibbsSPR` is the move that directly attacks it.

## 1. Idea

Instead of one reattachment per move, propose a reattachment of the pruned
subtree at **every** branch of the reduced tree (a random position on each),
weight each by its posterior, and **sample the destination proportional to
weight** — including the current attachment. Far jumps, but to *good* branches.

It fixes the two diagnosed failure modes at once:
- **NNIA**: one SPR-step/move → diffusive O(n²) creep (the same diffusion that
  throttled the replica relay).
- **SPRA**: jumps anywhere but to a *random* branch → ~0% accept (Hail Mary).

Lineage: Gibbs/multi-branch SPR — BAli-Phy `SPR_all`, Mau–Newton–Larget Gibbs
tree moves, MrBayes parsimony-biased SPR. Known-good class.

## 2. Why deterministic-position (variant "a") is wrong, and sampled-position
##    (variant "b") is right

If the reattachment position on each branch were **deterministic** (e.g. branch
midpoint), the move could never reproduce the current state's *non-midpoint*
split: `P(x→y) > 0` but `P(y→x) = 0`, so detailed balance fails. The continuous
attachment position is a genuine degree of freedom and must be **sampled**, with
the actual current state kept in the candidate pool. This is exactly a
**Multiple-Try Metropolis (MTM)** move (Liu, Liang & Wong 2000; stratified
variant Craiu & Lemieux 2007), and "including itself" is the MTM reference-set
term that makes the reverse reachable.

## 3. The move (in EvolMoves / `\prunegraftalign` terms)

Reuse the existing SPRA decomposition (`mcmc.ts: PruneGraftAlign`,
`mcmc-runner.ts: proposeAttachmentPoint`). Pruning node `j`'s child subtree `x`
removes `j` and merges its other two incident edges `(i,j),(j,k)` into one
branch `(i,k)` of the reduced tree `T'`; the pendant edge `(j,x)` of length
`l_jx` rides with the subtree `S`. Let `B' = branches(T')`, `K = |B'|`, and let
the **home branch** `b_h = (i,k)` be the one created by the merge (reattaching
`S` there reproduces the current topology — this is "itself").

**Forward.**
1. Choose the pruned subtree `S` (uniform over the same prunable set used by
   SPRA; the count `N_S` is a tree invariant, so it cancels — see §4).
2. For each `b = (l,n) ∈ B'`: draw `u_b ~ U(0,1)`, set `l_lm = u_b · l_ln`,
   `l_mx = l_jx`, and realign via the existing `\prunegraftalign` machinery to
   obtain candidate state `y_b`. Compute its log-weight `W_b` (§4).
3. Select `b* ~ softmax(W)`; the proposed state is `Y = y_{b*}`.

**Reverse / acceptance.** From `Y`, prune the same `S` → the *same* `T'`, `B'`
(this symmetry is the crux: pruning is deterministic, so the candidate set is
identical forward and reverse). Form a reference set `{x_b}`: for `b ≠ b_h` draw
`u'_b ~ U(0,1)` and realign → `x_b`; for the home stratum set `x_{b_h} =` the
**actual current state** `H` (with its current split fraction `u_h^{(0)} =
l_ij/(l_ij+l_jk)`). Accept `Y` with

```
A = min(1,  exp( logsumexp_b W_b  −  logsumexp_b W*_b ) )
```

where `W*_b` are the reference weights computed the same way as `W_b` but at the
`x_b`.

## 4. Weights (the design decision to settle in review)

Each candidate is a **full** grafted+realigned state (topology + alignment +
branch lengths). The MTM importance weight is

```
W_b = log π(y_b)  −  log q(H → y_b)
    = [ logL_TKF(y_b) + log p_prior(y_b) ]            # target (makeTKFLogLikelihood)
      − [ log q_realign(H→y_b) ]                       # PGA path-sampling density (already computed by PGA)
      + log l_ln                                        # position Jacobian d(l_lm)/d(u) = l_ln  (= SPRA's length correction)
```

Notes / choices for review:
- **`log q_realign`** is exactly the forward path-sampling density `\prunegraftalign`
  already returns inside its Hastings ratio (`logProbSampledPaths`); we reuse it
  rather than recomputing. (λ = 1/q importance-weight choice; the symmetric
  λ-alternatives are equivalent up to which terms cancel — flagging as a choice.)
- **`log l_ln`** is the position Jacobian and is identical to the existing SPRA
  length correction `log l_ln − log(l_ij+l_jk)` evaluated per-candidate; the
  `log(l_ij+l_jk)` piece is constant across candidates (same pruned tree) and
  cancels in the softmax/ratio.
- **Marginalize vs. sample the alignment — RESOLVED (keystone diagnostic, 2026-06-15).**
  The distinction collapses: the sampled importance weight `W_b = π(H'_b)/q^F_b`
  is **already the exact alignment-marginal**, with *zero* alignment variance. Because
  `q^F_b` carries the exact conditional alignment density `logProbAlign` (AlignNodes
  samples `φ_mx` from precisely that conditional), and
  `logTarget(H'_b) − logProbAlign = log π_marg(H'_b)` is **independent of the sampled
  `φ_mx`** (`ts/__tests__/_diag_gibbsspr_marginal_keystone.test.ts`: 3 distinct
  alignments, `logTarget`/`logProbAlign` each varying ~2 nats, `marg` constant to
  1.8e-15), we get
  `log W_b = log π_marg(H'_b) − logProbSampledPaths − logProbMid`, with the alignment
  collapsed out per-sample. So there is **no separate "marginal variant" to chase** —
  the committed `π/q^F` weight (§3.10.5) IS the alignment-marginal.
  - The cheaper `getLogForward()` (Forward total, no traceback) is **not** a drop-in
    substitute: it is the joint pair-HMM total carrying its own root-length
    normalisation and omits the rest-of-tree term (the same probe: `getLogForward`
    `= −9.71` vs marginal `= −10.91`, a ~1.2-nat attachment-point-dependent offset).
    Recovering the true marginal from it needs the rest-of-tree Felsenstein peel —
    i.e. essentially `logTarget` — so it is not a free lunch. A `getLogForward`-tilted
    *proposal* over `b` (cheap), MH-corrected by the exact `W_b`, remains a valid
    future cost optimisation, but is not needed for correctness or for marginalisation.

`N_S` (prune-subtree count) and `(l_ij+l_jk)` are candidate-independent and
cancel; only per-candidate terms enter the softmax and the accept ratio.

## 5. Cost

`K ≈ 2n−3` realignments for the forward weights + `K−1` for the reference set ≈
**~2K `\prunegraftalign` Forward evaluations per move** (n=12 → ~42; n=50 →
~190). Mitigations: candidates are independent → batch across cores
(`Promise.all` / worker pool); the reduced tree's Felsenstein profiles compute
once and amortize across candidates; for large `n`, sample a random branch
subset `B'' ⊂ B'` (degrades to a valid MTM over a candidate subset). One
expensive far-reaching high-acceptance move should beat `K` cheap rejected SPRAs
on topology-ESS/second — to be measured (§8).

## 6. Detailed balance

MTM satisfies detailed balance by construction for any nonneg weights and any
proposal, provided the reference set is drawn from the reverse proposal with the
current state included (Liu–Liang–Wong 2000, Thm 1; stratified case
Craiu–Lemieux 2007). The candidate-set symmetry (`prune(S)` deterministic ⇒ same
`B'`) means the reference draws hit the same strata; the home-stratum reference
is the current state `H`. The prune-selection probability and the
`(l_ij+l_jk)` term cancel. **Validation:** a per-state DB / MTM-exactness test on
a small enumerable fixture (as for AS/PG/PGA in `_stat_db_*`), plus the
mixed-move DB suite.

## 7. Proposed LaTeX change (await approval before editing `main.tex`)

- **Location:** new subsection after `\seclabel{prunegraftalign}` (line ~3276),
  e.g. `\seclabel{gibbsspr}`, with `\algoref{gibbsspr}` and a companion
  `\algoref{gibbssprprob}` (the per-candidate weight subroutine), mirroring the
  `splitalign` / `splitalignprob` pairing.
- **New macros:** `\newcommand\gibbsspr{{\tt GibbsSPR}}` near the
  `\prunegraftalign` macro (line 230).
- **Cross-reference table:** add a `gibbsSPR` row to the LaTeX↔TS table in
  `CLAUDE.md`.
- The full drafted algorithm + DB derivation will be supplied as the actual
  LaTeX insert once the math in §4 is signed off (the open choices: importance
  weight vs symmetric-λ; sampled vs marginal alignment).

## 8. TS implementation plan (no new DP) — concretised 2026-06-15

The keystone finding (§4) means **no new scorer**: the committed
`pruneGraftAlignForward` (`PGAForwardBreakdown`) already returns every term of
`W_b`, and — crucially — also returns the *reverse* densities needed for the
home-branch reference weight, so the home reference needs **no extra pgaFwd call**.

Per-candidate forward weight (log):
```
log W_b = bd.logLHPrime − bd.logProbSampledPaths − bd.logProbSplit + logJac_b
logJac_b = log(l_b) − log(l_ij + l_jk)        # position Jacobian; l_ij+l_jk is
                                              # candidate-independent (cancels), kept
                                              # for parity with the reference set
```
where `bd = await pruneGraftAlignForward(rng, i, j, x, l, n, H, u_b·l_b, l_jx, K, params, cap)`.

**Candidate set `B'`** = branches of the reduced tree `T'` (formed once via
`DeleteBranch(j,x)` + `MergeBranches(i,j,k)`), INCLUDING the contracted home branch
`(i,k)` (which only exists in `T'`; pgaFwd forms `T'` internally so `(l,n)=(i,k)` is
a valid call, with `i` the root-side endpoint). Non-home candidates orient `(i,k,l,n)`
exactly as `proposeAttachmentPoint` does per target branch (`i` = j-neighbour toward
`b`; `l` = endpoint of `b` reachable from `j`).

**Selection:** `b* ~ softmax(logW)`.

**Reference set at `h'_{b*}`** (`A = min(1, exp(logsumexp(logW) − logsumexp(logW̃)))`):
- **home branch** `(i,k)`: `log W̃_home = bd*.logLHistory − bd*.logProbSampledPathsPrime
  − bd*.logProbSplitPrime + logJac_{b*}` — ALL from the selected candidate's breakdown
  `bd*`; this is `π(H)/q^R_{b*}`, no new realignment.
- **each non-home `b`**: identify the prune in `h'_{b*}` (node `m`=the inserted node
  plays `j`'s role; `x`=same pruned subtree), draw fresh `u'_b`, and
  `pruneGraftAlignForward(... from h'_{b*} ...)` → `log W̃_b = bd'.logLHPrime
  − bd'.logProbSampledPaths − bd'.logProbSplit + logJac'_b`.

Cost: `|B'|` forward pgaFwd + `(|B'|−1)` reference pgaFwd ≈ `2|B'|` realign+score
per move (independent → `Promise.all`-able).

- `mcmc.ts`: `GibbsSPR(rng, i, j, x, history, bandWidth, params, cap)` returning
  `[h_prime, logA]` (full MTM accept-ratio, runner convention like AS/PGA).
- `mcmc-runner.ts`: dispatch `gibbsSPR`; thread `maxProposalSeqLen` (the #76 cap)
  into each candidate realign.
- `cli/evolmoves.ts`: `--weight-gibbs-spr <w>` (default 0 until validated;
  include in `--adapt-weights`).
- **Tests:** (1) MTM/DB exactness on a small fixture vs enumerated posterior;
  (2) mixing on the **recombinant two-tree target** (does a single chain with
  `gibbsSPR` hop the two conflicting modes where NNIA creeps / SPRA Hail-Marys?)
  + the 12-leaf F-holdout recovery (target: pTopoDisp ≫ the 0.34 single-chain
  ceiling at equal wall-clock).

## 9. Open questions for review

1. Weight choice: importance weight `π/q` (above) vs a symmetric-λ MTM form?
2. Sampled-alignment (cheap, start here) vs alignment-marginal (`getLogForward`,
   better mixing) per candidate?
3. Position proposal `q(u)`: uniform on the branch (above) vs a
   length-proportional or likelihood-tilted `q(u)` to raise per-branch
   acceptance?
4. Full `B'` every move vs a random branch subset for large `n`?

**Defaults approved by IH 2026-06-16:** (1) sampled-alignment per candidate;
(2) importance weight `π/q`; (3) uniform `q(u)`; (4) full `B'`.

## 10. Drafted `main.tex` insert (for approval — NOT yet applied)

Placement: new `\subsubsection` immediately after `\seclabel{prunegraft}`
(SPR-without-align, ends ~line 3470), i.e. as the third member of the
prune-and-regraft family. New macro `\newcommand\gibbsspr{{\tt GibbsSPR}}` beside
`\prunegraftalign` (line ~230). Reuses the SPRA augmented-path framework verbatim;
adds only the multiple-try selection wrapper.

Per-candidate notation: for target branch `b=(l,n)∈\Bprime`, the SPRA forward
(\algoref{prunegraftalign} lines 1–13) produces a regrafted history
`\history'_b` together with the forward augmented proposal density
`\proposal(\pathset_b,\pathset'_b\mid\history)` (the product of the `\samplepaths`
and `\splitandalign` densities — SPRA's `p_2/\targetdistribution(\history)` times
`h_1`). The **importance weight** is

```
W_b  =  \targetdistribution(\history'_b)  /  \proposal(\pathset_b,\pathset'_b \mid \history).
```

```latex
\subsubsection{Gibbs-like multi-branch prune and regraft (GibbsSPR)}
\seclabel{gibbsspr}
\index{\gibbsspr}

\prunegraftalign\ (\secref{prunegraftalign}) proposes a {\em single} reattachment
of the pruned subtree to one randomly chosen branch; at protein/tree scale this
is almost always rejected (the destination is rarely close to the posterior
mode), while \nnialign\ moves only to a nearest-neighbour topology and so creeps
diffusively. \gibbsspr\ instead scores reattachment to {\em every} branch of the
pruned tree and samples the destination in proportion to its posterior weight ---
a multiple-try (\citealp{LiuLiangWong2000}), Gibbs-like topology move.

Fix the pruned subtree: as in \prunegraftalign, deleting $(j,x)$ and contracting
$i\!-\!j\!-\!k$ to $i\!-\!k$ yields a reduced tree $\tree'$ whose branch set
$\Bprime=\branches(\tree')$ is {\em independent of where $x$ is reattached}. Hence
the forward and reverse moves share an identical candidate set, and the current
state is itself a candidate: reattaching $x$ on the contracted branch
$\canonical{ik}\in\Bprime$ reproduces the present topology. The reattachment
{\em position} along a branch must be sampled, not fixed: a deterministic
position (e.g.\ the midpoint) could never reproduce the present non-midpoint
split, giving $\proposal(\history\mid\history')=0<\proposal(\history'\mid\history)$
and breaking detailed balance.

For each $b=(l,n)\in\Bprime$ draw a split fraction $u_b\sim\Uniform(0,1)$, set
$\ell_{lm}=u_b\,\ell_{ln}$, and run the \prunegraftalign\ forward construction
(\algoref{prunegraftalign} lines 1--13) to obtain a regrafted history
$\history'_b$ and its forward augmented proposal density
$q^{F}_b\equiv\proposal(\pathset_b,\pathset'_b\mid\history)$. Define the
importance weight
\[
W_b \;=\; \frac{\targetdistribution(\history'_b)}{q^{F}_b}.
\]
Select $b^\star$ with probability $W_{b^\star}/\sum_{b\in\Bprime}W_b$.
To accept, draw a reference set at $\history'_{b^\star}$: for each
$b\in\Bprime\setminus\{\canonical{ik}\}$ draw a fresh $u'_b$ and form a reference
history $\tilde\history_b$ with reverse-conditioned density
$q^{R}_{b}\equiv\proposal(\cdot\mid\history'_{b^\star})$ and weight
$\widetilde W_b=\targetdistribution(\tilde\history_b)/q^{R}_b$; for the home branch
set $\tilde\history_{\canonical{ik}}=\history$ (the present state) with
$\widetilde W_{\canonical{ik}}=\targetdistribution(\history)/q^{R}_{b^\star}$,
where $q^{R}_{b^\star}=\proposal(\pathset_{b^\star},\pathset'_{b^\star}\mid\history'_{b^\star})$
is the reverse density of the {\em selected} move (the $h_2$-side of its
\prunegraftalign\ Hastings ratio). Accept $\history'_{b^\star}$ with probability
\[
A \;=\; \min\!\left(1,\;
\frac{\sum_{b\in\Bprime} W_b}{\sum_{b\in\Bprime}\widetilde W_b}\right).
\]
This is the importance-weight multiple-try Metropolis acceptance
($\lambda(x,y)=1/[q(x,y)q(y,x)]$); detailed balance follows from
\citet{LiuLiangWong2000} (Thm.~1), the candidate-set symmetry making the
reference strata coincide with the forward strata. The uniform count
$|\{\text{prunable subtrees}\}|$ and the contracted-branch length
$\ell_{ij}+\ell_{jk}$ are candidate-independent and cancel.
```

The companion algorithm block `\algoref{gibbsspr}` (the explicit loop, mirroring
`\algoref{prunegraftalign}` and exposing $q^F_b,q^R_b$ rather than the lumped
ratio) is drafted but omitted here for length; supplied on request.

**Author review points:** the `\lambda` choice and the reference-weight
expressions $\widetilde W_b$ (esp.\ the home term) are the lines to scrutinise; a
`\citet{LiuLiangWong2000}` bib entry is needed; `\nnialign`/`\branches`/`\Bprime`
macros may need definitions.
