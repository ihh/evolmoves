# Proposal: `sliceBranch` — slice sampling for branch lengths

**Status:** proposed, awaiting approval (LaTeX-spec change + new move).
**Author:** drafted for IH review, 2026-06-16.
**Motivation:** `BranchSliding`/`TreeScaling` are random-walk MH on branch lengths
(tuned step size, autocorrelated, slow). BAli-Phy's continuous-parameter mixing
is largely slice sampling (Neal 2003): tuning-free, scale-adaptive, exact. The
topology freeze is *partly* a branch-length-mixing problem — a topology move only
sticks when the surrounding lengths are favourable, and a slow random walk can't
find that configuration — so better length mixing should partially unfreeze
topology. `sliceBranch` therefore **pairs with `gibbsSPR`** (jump to a good
branch; let the lengths settle so it sticks).

## 1. The move

Pick a branch `b` (uniform, or a full deterministic sweep over branches per
move). Let `ℓ = ℓ_b` and let
```
f(ℓ)  =  logL_TKF(history with ℓ_b = ℓ)  +  log p_prior(ℓ)
```
be the (unnormalised) log conditional posterior of that one length, all else
fixed. `logL_TKF` is the existing `makeTKFLogLikelihood` — `f(ℓ)` depends on `ℓ`
only through `exp(Q·ℓ)` on branch `b` (substitution) and the TKF92 gap
probabilities on `b` (indel), so each evaluation is one likelihood call (the
branch-exponential cache supplies the other branches' `exp(Q·ℓ)` unchanged).

Apply Neal's univariate slice sampler with stepping-out + shrinkage on
`t = logℓ` (sampling in log-space respects the positivity constraint and the
typical scale; the `dℓ/dt = ℓ` factor folds into the prior term, i.e. work with
`g(t) = f(e^t) + t`):

1. draw the slice height `y = g(t₀) − Exponential(1)` (i.e. `log u`, `u∼U(0,1)`);
2. step out an interval `[L,R]` of initial width `w` around `t₀`, doubling/linear
   stepping until `g(L) < y` and `g(R) < y` (capped at `m` steps);
3. shrink: draw `t' ∼ U(L,R)`; if `g(t') ≥ y` accept `ℓ_b ← e^{t'}`, else shrink
   the interval toward `t₀` and repeat.

## 2. Detailed balance

Slice sampling leaves the conditional posterior `∝ e^{g(t)}` invariant exactly
(Neal 2003, §4; the stepping-out + shrinkage procedure satisfies detailed balance
with **no Hastings ratio** — acceptance is implicit in the shrinkage). Sweeping
over branches is a deterministic-scan Gibbs-style update; the cold chain target
is unchanged. The only tunables (`w`, max steps `m`) affect efficiency, never
correctness, so unlike the random-walk moves there is no step size to get wrong.

## 3. Cost

~5–10 `makeTKFLogLikelihood` evaluations per branch (stepping-out + shrinkage);
each reuses the cached `exp(Q·ℓ)` for the unchanged branches, so it is roughly a
few tree-peels. Cheaper than a realignment. A full per-branch sweep is
`O(branches × ~8)` peels/move.

## 4. Proposed LaTeX change (await approval before editing `main.tex`)

- **Location:** new `\subsubsection` in the branch-length-move area (near
  `TreeScaling`/`BranchSliding`), e.g. `\seclabel{slicebranch}`,
  `\algoref{slicebranch}`.
- **New macros:** `\newcommand\slicebranch{{\tt SliceBranch}}`; a
  `Neal2003` bib entry (Neal, R.M. 2003, "Slice sampling", Ann. Statist. 31(3)).
- The drafted section + `\algoref{slicebranch}` (Neal's stepping-out/shrinkage on
  `t=logℓ`, target `g(t)=\targetdistribution` restricted to `ℓ_b`) supplied on
  approval.

## 5. TS implementation plan (no new DP)

- `mcmc.ts`: `SliceBranch(rng, history, params, opts)` — choose branch, build the
  1-D target via `makeTKFLogLikelihood` at varying `ℓ_b` (write through the
  `'tree.branchLengths'` canonical slot, #F3.2), run Neal stepping-out+shrinkage,
  return the updated history. It is a Gibbs-style update (always "accepts" the
  drawn point), so the runner takes its result directly (like the F5.5 Gibbs
  operator path) — no logHR.
- `mcmc-runner.ts`: dispatch `sliceBranch`.
- `cli/evolmoves.ts`: `--weight-slice-branch <w>` (and include in `--adapt-weights`).
- **Tests:** (1) a 1-D slice-vs-exact check — slice-sample one branch on a
  2-leaf/3-leaf fixture, compare the sampled marginal to the numerically
  integrated conditional posterior (KS/TV gate); (2) the bit-identical golden is
  unaffected (new move off by default until validated); (3) mixing: branch-length
  ESS/sec vs `BranchSliding`, and topology-ESS with `gibbsSPR + sliceBranch`
  vs `gibbsSPR` alone on the 12-leaf / recombinant targets.

## 6. Open questions — RESOLVED (IH 2026-06-16)

1. **One uniformly-random branch per move** (not a full sweep).
2. **Sample in `logℓ`** (scale-free; the `+t` Jacobian term folds into `g(t)`).
3. **Defaults `w=1`, max stepping `m=10`** (efficiency only; correctness is
   independent of both).
