# GibbsSPR acceptance ratio — derivation (verified)

**Status:** derived; checked by two independent adversarial verifications
(2026-06-16); detailed-balance confirmed empirically (`_stat_db_gibbsspr`).

**Goal:** the Metropolis–Hastings acceptance of the `GibbsSPR` multiple-try
prune-and-regraft move (`\secref{gibbsspr}`), and a proof it leaves the target `π`
invariant. This is the spec the TS `gibbsSPRMove` implements.

> **Correction note.** An earlier draft of §2 summed the forward trials only over the
> real targets `B'∖{h₀}` and treated "stay" as rejection. Verification **refuted**
> that (it drops un-cancelling stay-weights and violates DB). The correct construction
> — below — sums over the **full** candidate set `B'` on both sides, scoring the
> contracted/home branch in place as a "stay." This matches `gibbsSPRMove`.

## 1. Setup and notation

- State `H` = (topology, branch lengths, alignment). Target `π(H) ∝ L(H)·p(H)`,
  `L` = TKF92 likelihood (`makeTKFLogLikelihood`), `p` = tree+branch-length prior.
- Pick internal node `j` of degree 3 uniformly (count `N_int`), neighbour `x`
  uniformly (3 choices). `(j,x)` (length `ℓ_{jx}`) + its subtree is the moved subtree;
  `a,b` are `j`'s other two neighbours.
- **Reduced tree** `T'`: delete `(j,x)`, contract `a–j–b → (a,b)` of length
  `ℓ_{ab}=ℓ_{aj}+ℓ_{jb}`. `B'=branches(T')` depends only on `(j,x)`.
- Reattaching `x` at `d=(l,n)∈B'` (length `ℓ_d`): split `d` at a new node (label `j`)
  at fraction `u_d∼U(0,1)` — `ℓ_{lj}=u_d ℓ_d`, `ℓ_{jn}=(1−u_d)ℓ_d`, `ℓ_{lj}+ℓ_{jn}=ℓ_d`;
  pendant `ℓ_{jx}` unchanged; realign.
- The branch `x` currently sits on, in `T'`, is the contracted **home** `h₀=(a,b)`:
  re-splitting it at `j` reproduces the current topology. `(a,b)∉H` (created by the
  contraction) but IS a real branch of any history with `x` reattached elsewhere.

### Per-candidate density (one PGA move)

Reattaching `x` at a real branch `d` is one `\prunegraftalign` forward construction
(`pruneGraftAlignForward`). Its breakdown gives the forward auxiliary-path lift
`logProbSampledPaths`, forward `SplitAndAlign` `logProbSplit`, the likelihoods
`logLHPrime=log L(H'_d)`, `logLHistory=log L(H)`, and the **reverse** densities
`logProbSampledPathsPrime` (reverse lift) and `logProbSplitPrime` (`SplitAndAlignProb`
of the *home* split, scoring `H'_d→H`). Define
```
log W^F_d        = log L(H'_d) + log p(H'_d) − logProbSampledPaths     − logProbSplit      + log ℓ_d      (1)
log W^R_home(bd) = log L(H)    + log p(H)    − logProbSampledPathsPrime − logProbSplitPrime + log ℓ_{ab}   (2)
```
The DB-validated single `\prunegraftalign` acceptance (`_stat_db_prunegraftalign`) is
`min(1, e^{Λ})` with `Λ = log W^F_d − log W^R_home`; expanding (1)−(2) gives exactly
`hr + logLengthCorrection + priorDelta` of `tryPruneGraftMove` (verified term-by-term).
So `W^F_d = π(H'_d)/q(H'_d|H)·(3N_int)` and `W^R_home = π(H)/q(H|H'_d)·(3N_int)` — the
weights ARE `π/q` up to the common prune factor `q_sub=1/(3N_int)`, which cancels.

## 2. Multiple-try construction (full `B'`)

Stratified multiple-try Metropolis (Liu–Liang–Wong 2000 Thm 1; stratified variant
Craiu–Lemieux 2007), **one trial per stratum `b∈B'`, including the home**.

**Forward (from `H`).** For each `b∈B'`:
- real target `b≠h₀`: draw `H'_b∼q(·|H)` via `SplitAndAlign` (`pruneGraftAlignForward`);
  weight `W_b` by (1).
- `b=h₀`: `x` already sits here, and the contracted `(a,b)` cannot be `SplitAndAlign`'d,
  so the candidate is the **stay** `H` scored *in place* via `SplitAndAlignProb` —
  weight `W_{h₀}=gibbsHomeWeight(H)` (§2.1).

Select `d⋆∈B'` with prob `W_{d⋆}/Σ_{b∈B'}W_b`. If `d⋆=h₀` the proposal is `H` (a
self-transition, realised as a no-op). Else propose `Y:=H'_{d⋆}`.

**Reference (from `Y`).** Prune the same `(j,x)`; `B'` is identical. In `Y`, `x` sits
on `d⋆`, so `d⋆` is `Y`'s contracted home and `h₀` is now a real branch of `Y`. For
each `b∈B'`:
- `b=h₀` (the stratum holding the present state `H`): `W̃_{h₀}=W^R_home` from the
  *selected* move's reverse densities `bd⋆` — eqn (2), `=π(H)/q^R_{d⋆}·(3N_int)`. This
  is the LLW `x_k=x` insertion of the current state.
- `b=d⋆` (where `x` sits in `Y`): the **stay** of `Y`, `W̃_{d⋆}=gibbsHomeWeight(Y)`.
- other `b`: fresh `SplitAndAlign` from `Y`, `W̃_b` by (1) with base `Y`.

**Acceptance.**
```
A = min(1,  Σ_{b∈B'} W_b   /   Σ_{b∈B'} W̃_b ),     both sums over the FULL B'.        (3)
```
`|B'|` terms each side. The home stratum is asymmetric only in HOW it is scored
(forward = stay-of-`H`; reference = inserted current state `H`) — exactly the LLW
forward-draw vs. `x_k=x`-insertion distinction.

### 2.1 The home/"stay" weight `gibbsHomeWeight`

For base `Z` with `x` on the contracted branch between `i,k` (length `ℓ_{ik}`), score
the existing split in place: `SamplePaths` on `{(i,j),(j,k),(j,x)}` (density `S`),
`φ_ik=φ_ij∘φ_jk`, score the existing split via `logSplitAndAlignProb` (density `P`):
```
log gibbsHomeWeight(Z) = log L(Z) + log p(Z) − S − P + log ℓ_{ik}.                    (4)
```
This is (1) with `SplitAndAlignProb` (scoring `Z`'s existing split) replacing the
forward `SplitAndAlign`, and `log L(Z)` replacing `log L(H'_b)`; the `+log ℓ_{ik}` is
the reattachment-position Jacobian. The in-place stay scores the *current* state, not
a fresh draw at the contracted branch — that, and its `+log ℓ_{ik}` Jacobian, are
confirmed by the DB test (§7) rather than re-derived here.

## 3. Detailed balance

LLW MTM-II is `π`-reversible for weights `w(y,x)=π(y)q(x|y)λ(x,y)`, `λ` symmetric;
with `λ=1/[q(x|y)q(y|x)]` they collapse to `π(y)/q(y|x)`, giving (1),(2),(4) up to
`q_sub`, and acceptance (3). Move-specific ingredients:
1. **Candidate-set symmetry:** `prune(j,x)` is deterministic ⇒ `B'` identical
   forward/reverse; `H`∈stratum `h₀`, `Y`∈stratum `d⋆`.
2. **Prune-selection cancels:** `q_sub=1/(3N_int)` equal at `H` and `Y`.

Sketch: for the augmented chain on (state, prune, trials, references), the LLW Thm 1
telescoping `π(H)·(W_{d⋆}/Σ_{B'}W_b)·Σ_{B'}W_b = π(H)W_{d⋆} = π(H)π(Y)/q(Y|H)·(3N_int)`
and its reverse close `π(H)P(H→Y)=π(Y)P(Y→H)`, with the continuous position entering
only through the `ℓ_d`/`ℓ_{ab}` Jacobians (exactly as in single-target PGA).

**Why the earlier `B'∖{h₀}` draft fails:** with truncated sums DB needs
`den(H)=num(Y)`, which reduces to `W^R_home = W_{h₀}(Y)` — the inserted current state
`H` vs a fresh draw at `h₀`, two different states. Restoring the home stay-weight to
the numerator and the `d⋆` stay-weight to the denominator (full `B'`) is exactly the
fix; both stay-terms are non-zero and do not cancel.

## 4. What cancels / does not enter

- `1/(3N_int)` prune selection — cancels;
- `|B'|` — does not appear (normalised selection; sum-ratio acceptance, equal counts);
- `ℓ_{ab}` appears as `+log ℓ_{ab}` in `W^R_home`, balancing the `+log ℓ_d` of targets;
- auxiliary-path lifts integrate the per-branch alignment out exactly (keystone
  identity, `_diag_gibbsspr_marginal_keystone`).

## 5. Implementation mapping (`gibbsSPRMove`)

- Forward = full `B'`: targets via `gibbsCandidateWeight` (= `pruneGraftAlignForward`,
  eqn 1); home (`isContracted`) via `gibbsHomeWeight(H)` (eqn 4). Selecting the home ⇒
  no-op stay.
- Reference = full `B'` at `Y`: `homeKey=(a,b)` → eqn (2) from `bd⋆` (present state H);
  `Y`'s contracted `d⋆` → `gibbsHomeWeight(Y)`; others → `gibbsCandidateWeight(Y)`.
- `log A = logΣexp(forward) − logΣexp(reference)`.

## 6. (resolved) earlier open questions

The earlier §6 questions are answered by §2–§3: every stratum carries a forward trial
(the home's being the in-place stay, not a constructed reattachment at `(a,b)`); the
home reverse weight from `bd⋆` is the correct `π(H)/q(H|Y)` incl. the `+log ℓ_{ab}`
Jacobian; the augmented `SamplePaths` lift transfers from PGA with no extra
matched-reverse factor (the keystone cancellation).

## 7. Empirical detailed-balance validation

`ts/__tests__/_stat_db_gibbsspr.test.ts`: a `gibbsSPRMove`-only chain on a 4-leaf
binary fixture (flat prior; state = (topology, alignment)). Stationary DB requires
`N(i→j)≈N(j→i)`; gate `maxDev<0.5` (same as the validated PGA DB test).

- seeds 20260616 / 20260617, 60k iters: 35.4% / 35.3% accept, ~459 states, 26 reliable
  pairs each, **max |log DB-ratio| = 0.199 / 0.203** — consistent across seeds,
  bidirectional, shrinking with count (MC noise, not directional bias).

### 7.1 Robustness of the stay weight's `h_2` term

The default fixture (length-3, near-identical seqs) barely exercises the stay weight's
`SplitAndAlignProb` factor `h_2`. Two follow-up runs (env toggles in the test/runner):

- **Ambiguous fixture, topology-marginal DB** (`GIBBS_DB_AMBIG=1 GIBBS_DB_TOPO_ONLY=1`,
  varied leaf lengths + high indel → `h_2` material): with `h_2` → max 0.364; **without
  `h_2`** (`GIBBS_HOME_NO_SPLITPROB=1`) → max 0.288. Both pass.
- **Default fixture, full (topo,align) DB, without `h_2`** → max 0.163 (vs 0.199 with).

So DB holds **with and without** `h_2`: the stay weight's exact alignment score
modulates the self-transition (stay) rate, not the stationary distribution. We keep
`h_2` as the principled, PGA-mirroring form (`SplitAndAlignProb` is exactly the
primitive PGA uses for its reverse home term), now confirmed robust. The
`GIBBS_HOME_NO_SPLITPROB` runner toggle was removed after this check (footgun); the
test-side fixture/keying toggles remain.

> **Naming.** The move is **PGAG** in the spec (`\secref{pgag}`, `main.tex`); the stay
> subroutine is `\stayweight` (`StayWeight`). The TS still uses `gibbsSPRMove` /
> `gibbsHomeWeight` / `--weight-gibbs-spr` pending a follow-up rename.
