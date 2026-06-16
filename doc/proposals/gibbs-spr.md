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
- **Marginalize vs. sample the alignment.** Above uses one *sampled* realignment
  per candidate (cheapest, reuses PGA as-is). A more powerful variant weights by
  the alignment-**marginal** likelihood (`SmideForwardMatrix.getLogForward()` —
  the Forward total, no traceback), making it Gibbs-over-topology with the
  alignment integrated out. This is strictly better mixing but costs one extra
  Forward read per candidate and changes `q` bookkeeping. **Recommend starting
  with the sampled-alignment MTM and revisiting the marginal version.**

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

## 8. TS implementation plan (no new DP)

- `mcmc.ts`: `GibbsSPR(rng, …, history, bandWidth, params)` — loop over `B'`,
  per-candidate reuse `PruneGraftAlign`'s realign+score to get `(y_b, W_b)`;
  `logsumexp`; sample `b*`; build the reference set; return `[h_prime, logA]`
  (the full MTM accept-ratio, runner-convention like AS/PGA).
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
